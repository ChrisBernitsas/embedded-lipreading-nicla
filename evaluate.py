"""Evaluate a frozen int8 model; report accuracy and per-class confusion counts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from lipread.common import ROOT, write_json
from lipread.modeling import load_split, open_tflite, run_tflite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/baseline")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-final", action="store_true", help="Explicitly freeze choices before evaluating test")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final:
        parser.error("Tune on validation. Use --confirm-final only after model selection is complete.")
    report = args.model / (args.split + "-results.json")
    if report.exists():
        parser.error("This run has already been evaluated on that split; preserve the existing result")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    metadata = json.loads((args.model / "metadata.json").read_text())
    if metadata["dataset_manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        parser.error("Dataset differs from the model's training manifest")
    x, y, rows = load_split(args.dataset, manifest, args.split)
    interpreter, inputs, outputs = open_tflite(args.model / "model-int8.tflite")
    scores, milliseconds = [], []
    for sample in x:
        start = time.perf_counter()
        scores.append(run_tflite(interpreter, inputs, outputs, sample))
        milliseconds.append((time.perf_counter() - start) * 1000)
    scores = np.array(scores)
    predicted = scores.argmax(axis=1)
    matrix = np.zeros((len(manifest["labels"]),) * 2, dtype=int)
    for actual, guess in zip(y, predicted):
        matrix[actual, guess] += 1
    precision = np.diag(matrix) / np.maximum(matrix.sum(axis=0), 1)
    recall = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    write_json(report, {
        "split": args.split, "unit": "complete word attempt", "split_by": manifest["split_by"],
        "labels": manifest["labels"], "attempts": len(y), "accuracy": float(np.mean(predicted == y)),
        "confusion_counts_actual_rows": matrix.tolist(), "precision": precision.tolist(),
        "recall": recall.tolist(), "f1": f1.tolist(),
        "laptop_inference_ms_mean": float(np.mean(milliseconds)),
        "predictions": [{"attempt_id": r["attempt_id"], "actual": manifest["labels"][int(a)],
                         "predicted": manifest["labels"][int(p)], "confidence": float(s[p])}
                        for r, a, p, s in zip(rows, y, predicted, scores)],
        "note": "Clip evaluation does not measure continuous-stream false triggers or Nicla latency.",
    })
    if args.split == "test":
        metadata["test_evaluated"] = True
        write_json(args.model / "metadata.json", metadata)
    print(f"{args.split} accuracy: {np.mean(predicted == y):.1%}; {len(y)} complete attempts")
    print("Actual rows / predicted columns:", manifest["labels"])
    print(matrix)


if __name__ == "__main__":
    main()
