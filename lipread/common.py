import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    config = json.loads(Path(path or ROOT / "config.json").read_text())
    labels = config["words"] + [config["other_label"]]
    if len(set(labels)) != len(labels):
        raise ValueError("Class labels must be unique")
    if config["clip_seconds"] <= 0 or config["sequence_frames"] < 2 or config["image_size"] < 8:
        raise ValueError("Invalid sequence configuration")
    x, y, w, h = config["mouth_box"]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("mouth_box must be inside the face, in normalized coordinates")
    return config


def labels_for(config):
    return config["words"] + [config["other_label"]]


def safe_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Use letters, numbers, hyphens or underscores for IDs")
    return value


def natural_key(path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(path))]


def sample_indices(times, config, window_start=None):
    """Preserve a real two-second window; never stretch a shorter utterance."""
    times = np.asarray(times, dtype=float)
    if times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Frame timestamps must be finite and strictly increasing")
    times = times - (times[0] if window_start is None else window_start)
    targets = np.arange(config["sequence_frames"]) * config["clip_seconds"] / config["sequence_frames"]
    if times[-1] < targets[-1]:
        raise ValueError("Clip is too short for the configured temporal window")
    indexes = np.searchsorted(times, targets)
    indexes = np.minimum(indexes, len(times) - 1)
    previous = np.maximum(indexes - 1, 0)
    indexes = np.where(abs(times[previous] - targets) < abs(times[indexes] - targets), previous, indexes)
    if len(np.unique(indexes)) != len(indexes):
        raise ValueError("Not enough distinct frames; increase the recording frame rate")
    if np.max(abs(times[indexes] - targets)) > config["clip_seconds"] / config["sequence_frames"] / 2:
        raise ValueError("Recording has a large timing gap")
    return indexes


class MouthCropper:
    """Face detection plus a fixed proportional mouth ROI; not lip landmarks."""

    def __init__(self, config):
        self.config = config
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.detector.empty():
            raise RuntimeError("OpenCV face detector could not be loaded")

    def crop(self, frame):
        if frame is None or frame.size == 0:
            return None, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.config["min_face_pixels"],) * 2,
        )
        # Reject multiple faces rather than silently switching speakers.
        if len(boxes) != 1:
            return None, None
        x, y, w, h = map(int, boxes[0])
        rx, ry, rw, rh = self.config["mouth_box"]
        x1, y1 = int(x + rx * w), int(y + ry * h)
        x2, y2 = int(x + (rx + rw) * w), int(y + (ry + rh) * h)
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return None, None
        size = self.config["image_size"]
        return cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA), (x1, y1, x2, y2)


def stack_sequence(frames):
    """[time,height,width] uint8 -> [height,width,time] float32 in [0,1]."""
    array = np.asarray(frames)
    if array.ndim != 3:
        raise ValueError("Expected grayscale frame sequence")
    return np.moveaxis(array, 0, -1).astype(np.float32) / 255.0


def configuration_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
