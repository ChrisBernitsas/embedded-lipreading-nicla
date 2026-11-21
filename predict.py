"""Continuous LAPTOP demonstration with the same crops and temporal sampling."""
import argparse
from collections import deque
import json
import time
from pathlib import Path

import cv2
import numpy as np

from lipread.common import MouthCropper, ROOT, sample_indices, stack_sequence
from lipread.modeling import TriggerGate, load_predictor
from lipread.async_prediction import PredictionWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/baseline")
    args = parser.parse_args()
    metadata, predict_scores = load_predictor(args.model)
    config, labels = metadata["config"], metadata["labels"]
    worker = PredictionWorker(predict_scores)
    cropper, gate = MouthCropper(config), TriggerGate(config)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")
    history, latest, last_run, generation = deque(), "Collecting frames", 0, 0
    print("Laptop-only inference. Q quits. Continuous behavior needs separate evaluation.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            now = time.monotonic()
            crop, box = cropper.crop(frame, timestamp=now)
            if crop is None:
                history.clear(); gate.reset(); latest = "Need foreground face"; generation += 1
            else:
                history.append((now, crop))
                # Keep the frame immediately before the start of the window too.
                while len(history) > 1 and history[1][0] < now - config["clip_seconds"]:
                    history.popleft()
                cv2.rectangle(frame, box[:2], box[2:], (0, 220, 0), 2)
                if history[-1][0] - history[0][0] >= config["clip_seconds"] and now - last_run >= config["stride_seconds"]:
                    times = np.array([t for t, _ in history])
                    # Anchor a two-second window ending now, rather than speeding up motion.
                    try:
                        indexes = sample_indices(times, config, window_start=now - config["clip_seconds"])
                    except ValueError:
                        gate.reset(); latest = "Camera too slow / frame gap"; generation += 1
                    else:
                        x = stack_sequence([history[int(i)][1] for i in indexes], config)
                        worker.submit(x, generation)
                    last_run = now
            scores = worker.poll(generation)
            if scores is not None:
                best = int(np.argmax(scores)); label, score = labels[best], float(scores[best])
                latest = f"{label}: {score:.2f}"
                if gate.update(label, score, now):
                    print(json.dumps({"word": label, "confidence": round(score, 4), "monotonic_seconds": now}), flush=True)
            cv2.putText(frame, latest, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 0), 2)
            cv2.imshow("Lip reading - LAPTOP", frame)
            if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty("Lip reading - LAPTOP", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release(); cv2.destroyAllWindows(); worker.close()


if __name__ == "__main__":
    main()
