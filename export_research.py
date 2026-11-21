"""Export a laptop/RPi FLOAT32 prototype and verify it on validation only."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from lipread import research_model  # Registers FrameEncoder for Keras loading.
from lipread.common import write_json, stack_sequence
from lipread.modeling import open_tflite, run_tflite


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    a=p.parse_args();report=a.model/'export-report.json'
    if report.exists():p.error('Export report already exists; preserve the measurement')
    metadata=json.loads((a.model/'metadata.json').read_text())
    import hashlib
    manifest_path=a.dataset/'manifest.json';manifest=json.loads(manifest_path.read_text())
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=metadata['dataset_manifest_sha256']:
        p.error('Dataset does not match trained model')
    model=tf.keras.models.load_model(a.model/'model.keras',compile=False)
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    binary=converter.convert();filename='model-float32.tflite';(a.model/filename).write_bytes(binary)
    interpreter,inputs,outputs=open_tflite(a.model/filename)
    if inputs['dtype']!=np.float32 or outputs['dtype']!=np.float32:raise ValueError('Unexpected export types')
    differences=[];correct=0;samples=[]
    for row in manifest['records']:
        if row['split']!='validation':continue
        with np.load(a.dataset/row['sequence'],allow_pickle=False) as f:x=stack_sequence(f['frames'],metadata['config'])
        expected=model(x[None],training=False).numpy()[0];actual=run_tflite(interpreter,inputs,outputs,x)
        differences.append(float(np.max(np.abs(expected-actual))))
        if int(expected.argmax())!=int(actual.argmax()):raise ValueError('Export changed validation argmax')
        correct+=manifest['labels'][int(actual.argmax())]==row['label'];samples.append(x)
    if max(differences)>1e-3:raise ValueError('Export changed probabilities by more than 0.001')
    for _ in range(10):run_tflite(interpreter,inputs,outputs,samples[0])
    timing=[]
    for i in range(50):
        started=time.perf_counter();run_tflite(interpreter,inputs,outputs,samples[i%len(samples)])
        timing.append((time.perf_counter()-started)*1000)
    write_json(report,{'format':'float32 TFLite, builtin operations only','bytes':len(binary),
        'validation_correct':int(correct),'validation_attempts':len(samples),
        'max_probability_difference':max(differences),'laptop_model_ms_mean':float(np.mean(timing)),
        'laptop_model_ms_p95':float(np.percentile(timing,95)),
        'input_bytes':int(np.prod(inputs['shape'])*np.dtype(inputs['dtype']).itemsize),
        'note':'No quantization or board measurements. Timing excludes capture, face detection, cropping, temporal sampling and normalization. Full application RAM unmeasured. Existing test remains unscored.'})
    metadata.update(inference_backend='tflite_float',model_filename=filename,tflite_bytes=len(binary))
    write_json(a.model/'metadata.json',metadata)
    print(json.dumps(json.loads(report.read_text()),indent=2))


if __name__=='__main__':main()
