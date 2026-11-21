import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .common import natural_key, sample_indices


def source_hash(path):
    path = Path(path)
    digest = hashlib.sha256()
    files = image_files(path) if path.is_dir() else [path]
    if not files:
        raise ValueError("No image frames found")
    for file in files:
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def image_files(path):
    return sorted((p for p in Path(path).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}), key=natural_key)


def read_source(record):
    path = Path(record["path"])
    frames = []
    if path.is_dir():
        fps = float(record.get("fps") or 0)
        if fps <= 0:
            raise ValueError("Image sequences require their original positive fps")
        for file in image_files(path):
            frame = cv2.imread(str(file))
            if frame is None:
                raise ValueError(f"Unreadable image: {file}")
            frames.append(frame)
    else:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = float(record.get("fps") or capture.get(cv2.CAP_PROP_FPS))
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
        if fps <= 0:
            raise ValueError("Missing video fps")
    times = record.get("timestamps")
    if times is None:
        times = np.arange(len(frames)) / fps
    if len(times) != len(frames):
        raise ValueError("Timestamp count differs from decoded frame count")
    times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("Frame timestamps must be finite and never run backward")
    # Some Windows captures have tied clock readings. Keep one frame per tied
    # timestamp without inventing timing or replacing it with the nominal fps.
    keep = np.r_[True, np.diff(times) > 0]
    record["duplicate_timestamps_removed"] = int(len(times) - keep.sum())
    return [frame for frame, retained in zip(frames, keep) if retained], times[keep]


def process_record(record, config, cropper):
    frames, times = read_source(record)
    selected = sample_indices(times, config)
    crops = []
    cropper.reset()
    # Version 2 updates tracking on every source frame, as live inference does.
    indexes = range(int(selected[-1]) + 1) if config.get("preprocessing_version", 1) >= 2 else selected
    selected_set = set(map(int, selected))
    for i in indexes:
        crop, _ = cropper.crop(frames[i], timestamp=float(times[i]))
        if crop is None:
            raise ValueError(f"Stable unambiguous foreground face required at frame {i}")
        if i in selected_set:
            crops.append(crop)
    record["background_face_frames"] = getattr(cropper, "background_face_frames", 0)
    record["held_face_frames"] = getattr(cropper, "held_face_frames", 0)
    record["fallback_face_frames"] = getattr(cropper, "fallback_face_frames", 0)
    return np.stack(crops)


def records_from_raw(root):
    records = []
    for sidecar in sorted(Path(root).rglob("*.json")):
        data = json.loads(sidecar.read_text())
        if "video" not in data or "attempt_id" not in data:
            continue
        data["path"] = str((sidecar.parent / data["video"]).resolve())
        records.append(data)
    return records


def records_from_csv(path):
    path = Path(path).resolve()
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if any(not row.get(k) for k in ["path", "label", "speaker", "session"]):
            raise ValueError("Import CSV requires path,label,speaker,session; fps for images")
        source = Path(row["path"])
        row["path"] = str((path.parent / source).resolve()) if not source.is_absolute() else str(source)
        row["attempt_id"] = "import-" + hashlib.sha256(row["path"].encode()).hexdigest()[:24]
    return rows


def split_records(records, mode="session", seed=42):
    """Assign whole attempts. Session/speaker splits never divide their groups."""
    if not records:
        raise ValueError("No accepted recordings to split")
    rng = random.Random(seed)
    if mode == "speaker-attempt":
        # Hold out 20% of attempts within each speaker/class, then reserve
        # validation within the remaining development data. Speakers overlap.
        groups = {}
        for record in records:
            groups.setdefault((record["speaker"], record["label"]), []).append(record)
        development = {}
        for key, rows in sorted(groups.items()):
            rows = sorted(rows, key=lambda r: r["attempt_id"])
            if len(rows) < 5:
                raise ValueError("Need >=5 attempts per speaker/class for speaker-attempt split")
            rng.shuffle(rows)
            test_n = max(1, round(len(rows) * .2))
            for i, row in enumerate(rows):
                if i < test_n:
                    row["split"] = "test"
                else:
                    development.setdefault(row["label"], []).append(row)
        for label, rows in sorted(development.items()):
            rng.shuffle(rows)
            val_n = max(1, round(len(rows) * .2))
            for i, row in enumerate(rows):
                row["split"] = "validation" if i < val_n else "train"
    elif mode == "attempt":
        groups = {}
        for record in records:
            groups.setdefault(record["label"], []).append(record)
        for label, rows in sorted(groups.items()):
            rows = sorted(rows, key=lambda x: x["attempt_id"])
            if len(rows) < 5:
                raise ValueError(f"Need at least 5 attempts of {label} for attempt split")
            rng.shuffle(rows)
            test_n = max(1, round(len(rows) * .2))
            val_n = max(1, round((len(rows) - test_n) * .2))
            for i, row in enumerate(rows):
                row["split"] = "test" if i < test_n else "validation" if i < test_n + val_n else "train"
    else:
        key = (lambda r: r["speaker"]) if mode == "speaker" else (lambda r: (r["speaker"], r["session"]))
        keys = sorted(set(key(r) for r in records))
        if len(keys) < 3:
            raise ValueError(f"Need >=3 {mode} groups, or explicitly use --split-by attempt for a limited pilot")
        rng.shuffle(keys)
        test_n = max(1, round(len(keys) * .2))
        val_n = max(1, round((len(keys) - test_n) * .2))
        allocation = {k: "test" if i < test_n else "validation" if i < test_n + val_n else "train" for i, k in enumerate(keys)}
        for record in records:
            record["split"] = allocation[key(record)]
    counts = Counter((r["split"], r["label"]) for r in records)
    for label in set(r["label"] for r in records):
        for split in ["train", "validation", "test"]:
            if not counts[split, label]:
                raise ValueError(f"{split} has no {label} attempts. Collect all labels in each session/group.")
    return records
