import json
from pathlib import Path

import numpy as np

from .common import image_shape, stack_sequence


def load_split(dataset, manifest, split):
    rows = [r for r in manifest["records"] if r["split"] == split]
    if not rows:
        raise ValueError(f"Empty {split} split")
    labels = manifest["labels"]
    xs, ys = [], []
    for row in rows:
        with np.load(Path(dataset) / row["sequence"], allow_pickle=False) as data:
            xs.append(stack_sequence(data["frames"], manifest["config"]))
        ys.append(labels.index(row["label"]))
    return np.stack(xs), np.array(ys), rows


def build_model(config, count, architecture="pooled"):
    import tensorflow as tf
    height, width = image_shape(config)
    frames = config["sequence_frames"]
    if architecture == "cnn_lstm":
        frame_encoder = tf.keras.Sequential([
            tf.keras.layers.Input((height, width, 1)),
            tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(24, activation="relu"),
        ], name="shared_frame_encoder")
        return tf.keras.Sequential([
            tf.keras.layers.Input((height, width, frames)),
            tf.keras.layers.Permute((3, 1, 2)),
            tf.keras.layers.Reshape((frames, height, width, 1)),
            tf.keras.layers.TimeDistributed(frame_encoder),
            # Fixed sequence length permits builtin TFLite operations without
            # TensorList/Flex runtime dependencies. Board cost remains unverified.
            tf.keras.layers.LSTM(24, unroll=True),
            tf.keras.layers.Dropout(.25),
            tf.keras.layers.Dense(count, activation="softmax"),
        ], name="cnn_lstm")
    if architecture not in {"pooled", "spatial"}:
        raise ValueError("Unknown architecture")
    # Temporal order is represented by separate input channels, not a still image.
    return tf.keras.Sequential([
        tf.keras.layers.Input((height, width, frames)),
        tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPool2D(2),
        tf.keras.layers.Conv2D(24, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPool2D(2),
        # Flatten retains where lip edges occur; pooled is the original baseline.
        tf.keras.layers.Flatten() if architecture == "spatial" else tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(.25),
        tf.keras.layers.Dense(count, activation="softmax"),
    ], name="temporal_channel_cnn_" + architecture)


class TriggerGate:
    def __init__(self, config):
        self.config = config
        self.reset()
        self.last_report = float("-inf")

    def reset(self):
        self.label, self.count = None, 0

    def update(self, label, score, now):
        if label == self.config["other_label"] or score < self.config["confidence_threshold"]:
            self.reset()
            return False
        self.count = self.count + 1 if label == self.label else 1
        self.label = label
        if self.count >= self.config["matching_predictions"] and now - self.last_report >= self.config["holdoff_seconds"]:
            self.last_report = now
            self.reset()
            return True
        return False


def quantize_input(x, info):
    dtype = info["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero = info["quantization"]
        if scale <= 0:
            raise ValueError("Invalid quantization scale")
        limits = np.iinfo(dtype)
        return np.clip(np.rint(x / scale + zero), limits.min, limits.max).astype(dtype)
    return x.astype(dtype)


def dequantize_output(y, info):
    if np.issubdtype(info["dtype"], np.integer):
        scale, zero = info["quantization"]
        return (y.astype(np.float32) - zero) * scale
    return y


def open_tflite(path):
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details()[0], interpreter.get_output_details()[0]


def run_tflite(interpreter, input_info, output_info, x):
    interpreter.set_tensor(input_info["index"], quantize_input(x[None], input_info))
    interpreter.invoke()
    return dequantize_output(interpreter.get_tensor(output_info["index"])[0], output_info)


def load_predictor(directory):
    directory = Path(directory)
    metadata = json.loads((directory/'metadata.json').read_text())
    if metadata.get('inference_backend') == 'keras':
        from . import research_model  # Register the custom shared frame encoder.
        import tensorflow as tf
        model = tf.keras.models.load_model(directory/'model.keras', compile=False)
        return metadata, lambda x: model(x[None], training=False).numpy()[0]
    interpreter, inputs, outputs = open_tflite(directory/metadata.get('model_filename', 'model-int8.tflite'))
    return metadata, lambda x: run_tflite(interpreter, inputs, outputs, x)
