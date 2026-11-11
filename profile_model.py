"""Profile model-only laptop time and explicitly limited static tensor storage."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from lipread.common import write_json
from lipread.modeling import load_split, open_tflite, run_tflite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    report = args.model / 'laptop-profile.json'
    if report.exists():
        parser.error('Profile already exists; preserve the measurement')
    manifest_path = args.dataset / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    metadata = json.loads((args.model / 'metadata.json').read_text())
    if metadata['dataset_manifest_sha256'] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        parser.error('Dataset differs from model training manifest')
    x, _, _ = load_split(args.dataset, manifest, 'train')
    interpreter, inputs, outputs = open_tflite(args.model / 'model-int8.tflite')
    for i in range(20):
        run_tflite(interpreter, inputs, outputs, x[i % len(x)])
    milliseconds = []
    for i in range(200):
        start = time.perf_counter_ns()
        run_tflite(interpreter, inputs, outputs, x[i % len(x)])
        milliseconds.append((time.perf_counter_ns() - start) / 1e6)
    # This is NOT a TFLM arena measurement. Sum all nonconstant graph tensors
    # without lifetime reuse. Scratch, alignment, runtime state and camera absent.
    from tensorflow.lite.python import schema_py_generated as schema
    model = schema.Model.GetRootAsModel((args.model / 'model-int8.tflite').read_bytes(), 0)
    graph = model.Subgraphs(0)
    tensors = []
    for i, details in enumerate(interpreter.get_tensor_details()):
        index = details['index']
        if index >= graph.TensorsLength():
            continue
        tensor = graph.Tensors(index)
        if model.Buffers(tensor.Buffer()).DataLength():
            continue
        tensors.append({'name': details['name'], 'shape': details['shape'].tolist(),
                        'bytes': int(np.prod(details['shape']) * np.dtype(details['dtype']).itemsize)})
    write_json(report, {
        'platform': platform.platform(), 'processor': platform.machine(),
        'warmup': 20, 'iterations': 200, 'mean_ms': float(np.mean(milliseconds)),
        'p95_ms': float(np.percentile(milliseconds, 95)),
        'input_bytes': int(np.prod(inputs['shape']) * np.dtype(inputs['dtype']).itemsize),
        'nonconstant_tensor_bytes_without_reuse': sum(t['bytes'] for t in tensors),
        'tensors': tensors,
        'note': 'Laptop model timing includes quantization/tensor I/O/invoke/dequantization; excludes camera/crop. Static tensor sum is a budgeting estimate, NOT total RAM or a TFLM arena bound: excludes scratch, alignment, runtime state and camera buffers. Nicla timing is unmeasured.',
    })
    print(json.dumps({k:v for k,v in json.loads(report.read_text()).items() if k != 'tensors'}, indent=2))


if __name__ == '__main__':
    main()
