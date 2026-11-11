"""Prompted laptop video collection. Raw frames are retained, without audio."""
import argparse
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2

from lipread.common import MouthCropper, ROOT, labels_for, load_config, safe_name, write_json


def save_attempt(frames, timestamps, output, label, speaker, session, config):
    if len(frames) < config["sequence_frames"] or timestamps[-1] <= timestamps[0]:
        raise ValueError("Too few captured frames")
    output.mkdir(parents=True, exist_ok=True)
    attempt = uuid.uuid4().hex
    video = output / (attempt + ".mp4")
    fps = (len(frames) - 1) / (timestamps[-1] - timestamps[0])
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Could not open video writer")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    write_json(video.with_suffix(".json"), {
        "attempt_id": attempt, "label": label, "speaker": speaker, "session": session,
        "video": video.name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "timestamps": [t - timestamps[0] for t in timestamps], "fps": fps,
        "frames": len(frames), "config": config, "audio_recorded": False,
    })
    return video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", required=True, help="Anonymous ID, e.g. chris or speaker02")
    parser.add_argument("--session", required=True, help="New ID for each recording session")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--labels", nargs="+", help="Subset of config labels, including other")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    safe_name(args.speaker); safe_name(args.session)
    selected = args.labels or labels_for(config)
    if args.repetitions < 1 or set(selected) - set(labels_for(config)):
        parser.error("Use positive repetitions and labels from config.json")
    print("Record consenting participants only. No microphone audio is recorded.")
    print("SPACE: countdown and record; R: discard last attempt and retry; Q: quit.")
    print("Say ONE prompted word naturally; stay still briefly before and after.")
    print("OTHER: vary still lips, non-target words, and unrelated mouth movements.")
    queue = selected * args.repetitions
    random.Random(config["seed"]).shuffle(queue)
    cropper = MouthCropper(config)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
    cap.set(cv2.CAP_PROP_FPS, config["camera_fps"])
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam. Check camera permission and --camera index.")
    state, deadline, frames, times = "ready", 0, [], []
    index, last_path, failed_reads = 0, None, 0
    try:
        while index < len(queue):
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 30:
                    raise RuntimeError("Camera stopped delivering frames")
                continue
            failed_reads = 0
            now = time.monotonic()
            if state == "countdown" and now >= deadline:
                state, deadline, frames, times = "recording", now + config["clip_seconds"], [], []
            if state == "recording":
                frames.append(frame.copy()); times.append(now)
                if now >= deadline:
                    last_path = save_attempt(frames, times, args.output / args.speaker / args.session,
                                             queue[index], args.speaker, args.session, config)
                    print(f"Saved {queue[index]} -> {last_path}")
                    index += 1
                    state = "ready"
                    if index == len(queue):
                        break
            preview = frame.copy()
            mouth, box = cropper.crop(frame, timestamp=now)
            if box:
                cv2.rectangle(preview, box[:2], box[2:], (0, 220, 0), 2)
                tile = cv2.cvtColor(cv2.resize(mouth, (192, 96)), cv2.COLOR_GRAY2BGR)
                preview[-96:, -192:] = tile
            status = "SPACE when ready" if state == "ready" else (
                f"Start in {max(1, int(deadline - now) + 1)}" if state == "countdown" else "SAY ONCE NOW")
            cv2.putText(preview, f"{index + 1}/{len(queue)} {queue[index].upper()} | {status}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255) if state == "recording" else (0, 220, 0), 2)
            if mouth is None:
                cv2.putText(preview, "Need ONE frontal face; check position/lighting", (10, 54),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
            cv2.imshow("Lip reading collection (unmirrored)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("Lip reading collection (unmirrored)", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and state == "ready" and last_path is not None:
                last_path.unlink(); last_path.with_suffix(".json").unlink()
                index -= 1; last_path = None
                print("Discarded last attempt; same prompt will be recorded again.")
            if key == 32 and state == "ready" and mouth is not None:
                state, deadline = "countdown", now + 3
    finally:
        cap.release(); cv2.destroyAllWindows()
    print(f"Finished: {index} attempts saved. Run prepare.py to check crops and timing.")


if __name__ == "__main__":
    main()
