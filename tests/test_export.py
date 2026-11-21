"""Optional TensorFlow integration test; core CI does not require TensorFlow."""
import numpy as np
import pytest


@pytest.mark.parametrize("architecture", ["pooled", "spatial", "cnn_lstm"])
def test_int8_export_has_no_runtime_variable_initialization(tmp_path, architecture):
    tf = pytest.importorskip("tensorflow")
    from lipread.common import load_config
    from lipread.modeling import build_model, open_tflite, run_tflite
    model = build_model(load_config(), 11, architecture)
    from lipread.common import image_shape
    height, width = image_shape(load_config())
    samples = np.random.default_rng(1).random((3, height, width, 16), dtype=np.float32)
    # Initialize and exercise the same direct converter as the training command.
    model(samples, training=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([x[None]] for x in samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    path = tmp_path / "model.tflite"
    path.write_bytes(converter.convert())
    interpreter, inputs, outputs = open_tflite(path)
    assert inputs["dtype"] == outputs["dtype"] == np.int8
    scores = run_tflite(interpreter, inputs, outputs, samples[0])
    assert scores.shape == (11,)
    assert np.isfinite(scores).all()
    assert abs(scores.sum() - 1) < .06
