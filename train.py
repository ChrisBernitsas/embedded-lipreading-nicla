"""Train on train/validation attempts only; export a full-int8 temporal CNN."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from lipread.common import ROOT, write_json
from lipread.modeling import build_model, load_split, open_tflite, run_tflite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/baseline")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--architecture", choices=["pooled", "spatial"], default="spatial")
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("Epochs and batch size must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory to keep previous model runs")
    import tensorflow as tf
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    tf.keras.utils.set_random_seed(config["seed"])
    x, y, _ = load_split(args.dataset, manifest, "train")
    xv, yv, _ = load_split(args.dataset, manifest, "validation")
    model = build_model(config, len(manifest["labels"]), args.architecture)
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    args.output.mkdir(parents=True)
    # Choose weights on validation only. The test split is never loaded here.
    fit_start = time.perf_counter()
    history = model.fit(x, y, validation_data=(xv, yv), epochs=args.epochs,
                        batch_size=args.batch_size, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(args.output / "history.csv")),
    ], verbose=2)
    training_seconds = time.perf_counter() - fit_start
    model.save(args.output / "model.keras")
    float_metrics = model.evaluate(xv, yv, verbose=0, return_dict=True)
    train_metrics = model.evaluate(x, y, verbose=0, return_dict=True)
    calibration = x[np.random.default_rng(config["seed"]).permutation(len(x))[:100]]
    # The direct Keras export freezes variables correctly with Keras 3.
    # A hand-written tf.Module wrapper left READ_VARIABLE nodes during calibration.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([sample[None].astype(np.float32)] for sample in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    binary = converter.convert()
    (args.output / "model-int8.tflite").write_bytes(binary)
    interpreter, input_info, output_info = open_tflite(args.output / "model-int8.tflite")
    predictions = [int(np.argmax(run_tflite(interpreter, input_info, output_info, sample))) for sample in xv]
    write_json(args.output / "metadata.json", {
        "config": config, "config_sha256": manifest["config_sha256"],
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "labels": manifest["labels"], "architecture": "temporal_channel_cnn_" + args.architecture,
        "training": {"max_epochs": args.epochs, "batch_size": args.batch_size,
                     "patience": args.patience, "learning_rate": .001, "seed": config["seed"]},
        "parameters": model.count_params(), "int8_bytes": len(binary),
        "epochs_completed": len(history.history["loss"]),
        "training_seconds": training_seconds,
        "tensorflow_devices": [device.name for device in tf.config.list_physical_devices()],
        "float_validation": {k: float(v) for k, v in float_metrics.items()},
        "float_train": {k: float(v) for k, v in train_metrics.items()},
        "int8_validation_accuracy": float(np.mean(np.array(predictions) == yv)),
        "test_evaluated": False,
        "nicla_deployment_verified": False,
    })
    print(f"Exported {len(binary)} bytes. Nicla RAM, latency, camera pipeline and operators still need board verification.")


if __name__ == "__main__":
    main()
