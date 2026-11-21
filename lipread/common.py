import hashlib
import json
import re
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    config = json.loads(Path(path or ROOT / "config.json").read_text())
    labels = config["words"] + [config["other_label"]]
    if len(set(labels)) != len(labels):
        raise ValueError("Class labels must be unique")
    if config["clip_seconds"] <= 0 or config["sequence_frames"] < 2 or min(image_shape(config)) < 8:
        raise ValueError("Invalid sequence configuration")
    x, y, w, h = config["mouth_box"]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("mouth_box must be inside the face, in normalized coordinates")
    return config


def image_shape(config):
    """Height/width; retain compatibility with already exported square models."""
    return (config.get("image_height", config.get("image_size", 48)),
            config.get("image_width", config.get("image_size", 48)))


def fit_mouth(roi, config):
    """Resize without stretching lips; pad the narrow margins with edge pixels."""
    height, width = image_shape(config)
    if config.get("preprocessing_version", 1) == 1:
        return cv2.resize(roi, (width, height), interpolation=cv2.INTER_AREA)
    scale = min(width / roi.shape[1], height / roi.shape[0])
    w, h = max(1, round(roi.shape[1] * scale)), max(1, round(roi.shape[0] * scale))
    resized = cv2.resize(roi, (w, h), interpolation=cv2.INTER_AREA)
    top, left = (height - h) // 2, (width - w) // 2
    return cv2.copyMakeBorder(resized, top, height-h-top, left, width-w-left, cv2.BORDER_REPLICATE)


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
    if config.get("sampling_policy") == "monotonic_unique":
        if len(times) < len(targets):
            raise ValueError("Not enough distinct frames for monotonic sampling")
        error = np.abs(targets[:, None] - times[None, :])
        tolerance = config.get("max_sampling_error_seconds", config["clip_seconds"] / config["sequence_frames"] / 2)
        cost = np.where(error <= tolerance, error ** 2, np.inf)
        back = np.full(cost.shape, -1, dtype=int)
        previous_cost = cost[0].copy()
        for row in range(1, len(targets)):
            current = np.full(len(times), np.inf)
            best, best_index = np.inf, -1
            for column in range(len(times)):
                if column and previous_cost[column-1] < best:
                    best, best_index = previous_cost[column-1], column-1
                current[column] = cost[row, column] + best
                back[row, column] = best_index
            previous_cost = current
        column = int(np.argmin(previous_cost))
        if not np.isfinite(previous_cost[column]):
            raise ValueError("Recording has a large timing gap for distinct-frame sampling")
        result = [column]
        for row in range(len(targets)-1, 0, -1):
            column = int(back[row, column]); result.append(column)
        return np.array(result[::-1])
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
        self.fallback_detector = None
        if config.get("face_detector_fallback", False):
            self.fallback_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
            if self.fallback_detector.empty():
                raise RuntimeError("Fallback face detector could not be loaded")
        self.reset()

    def reset(self):
        self.face = None
        self.last_time = None
        self.background_face_frames = 0
        self.held_face_frames = 0
        self.fallback_face_frames = 0
        self.last_detection_time = None

    def select_face(self, boxes):
        """Acquire a dominant foreground face, then stay with that face."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if not len(boxes):
            return None
        if self.config.get("face_selection", "single") == "single":
            return boxes[0] if len(boxes) == 1 else None
        if self.face is not None:
            center = self.face[:2] + self.face[2:] / 2
            areas = boxes[:, 2] * boxes[:, 3]
            ratio = areas / (self.face[2] * self.face[3])
            distance = np.linalg.norm(boxes[:, :2] + boxes[:, 2:] / 2 - center, axis=1) / self.face[2]
            candidates = np.flatnonzero((distance <= .35) & (ratio >= .5) & (ratio <= 2))
            # Ambiguous matching faces must not silently replace the speaker.
            return boxes[candidates[0]] if len(candidates) == 1 else None
        order = np.argsort(boxes[:, 2] * boxes[:, 3])[::-1]
        if len(order) > 1:
            areas = boxes[:, 2] * boxes[:, 3]
            if areas[order[0]] < 1.5 * areas[order[1]]:
                return None
        return boxes[order[0]]

    def crop(self, frame, timestamp=None):
        if frame is None or frame.size == 0:
            self.reset()
            return None, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.config["min_face_pixels"],) * 2,
        )
        face = self.select_face(boxes)
        if face is None and self.fallback_detector is not None:
            minimum = self.config["min_face_pixels"]
            if self.face is not None:
                minimum = max(minimum, int(min(self.face[2:]) * .7))
            alternatives = self.fallback_detector.detectMultiScale(
                cv2.equalizeHist(gray), scaleFactor=1.05, minNeighbors=5,
                minSize=(minimum, minimum),
            )
            face = self.select_face(alternatives)
            if face is not None:
                boxes = alternatives
                self.fallback_face_frames += 1
        detected = face is not None
        if (not detected and self.face is not None and timestamp is not None
                and self.last_detection_time is not None
                and 0 < timestamp - self.last_detection_time <= self.config.get("face_hold_seconds", 0)):
            # Crop the CURRENT image at the last known box, never repeat an old image.
            face = self.face.copy()
            self.held_face_frames += 1
        if face is None:
            self.reset()
            return None, None
        if len(boxes) > 1:
            self.background_face_frames += 1
        tau = self.config.get("crop_smoothing_seconds", 0)
        if tau > 0 and timestamp is not None and self.face is not None and self.last_time is not None:
            dt = timestamp - self.last_time
            if dt <= 0:
                raise ValueError("Crop timestamps must increase")
            # Reject a large head move rather than mixing two positions/speakers.
            displacement = np.linalg.norm(face[:2] - self.face[:2]) / self.face[2]
            if displacement > .35:
                self.reset()
                return None, None
            alpha = 1 - math.exp(-dt / tau)
            face = self.face + alpha * (face - self.face)
        self.face, self.last_time = face, timestamp
        if detected:
            self.last_detection_time = timestamp
        x, y, w, h = face
        rx, ry, rw, rh = self.config["mouth_box"]
        x1, y1 = int(x + rx * w), int(y + ry * h)
        x2, y2 = int(x + (rx + rw) * w), int(y + (ry + rh) * h)
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return None, None
        return fit_mouth(roi, self.config), (x1, y1, x2, y2)


def activity_resample(frames):
    """Visual-only activity alignment; no labels/audio and no source modification.

    This deliberately normalizes motion duration and can repeat source frames.
    It is an experimental model-input transform, not a claim of sensor FPS.
    """
    array = np.asarray(frames)
    length,height,width = array.shape
    if length < 4:return array
    center = array[:,int(height*.2):int(height*.82),int(width*.2):int(width*.8)].astype(np.float32)/255.
    center -= center.mean(axis=(1,2),keepdims=True)
    motion = np.mean(np.abs(np.diff(center,axis=0)),axis=(1,2))
    smoothed = np.convolve(motion,[.25,.5,.25],mode='same')
    threshold = max(float(np.percentile(smoothed,25))*2.5,float(smoothed.max())*.25,.005)
    active = np.flatnonzero(smoothed>threshold)
    if not len(active):return array
    start=max(0,int(active[0])-3);end=min(length-1,int(active[-1])+4)
    if end-start<5:return array
    indexes=np.round(np.linspace(start,end,length)).astype(int)
    return array[indexes]


def stack_sequence(frames, config=None):
    """[time,height,width] uint8 -> [height,width,time] float32 in [0,1]."""
    array = np.asarray(frames)
    if array.ndim != 3:
        raise ValueError("Expected grayscale frame sequence")
    if (config or {}).get('input_temporal_policy') == 'visual_activity':
        array = activity_resample(array)
    x = np.moveaxis(array, 0, -1).astype(np.float32) / 255.0
    mode = (config or {}).get("input_normalization", "unit")
    if mode == "sequence_standardize":
        x = (x - x.mean()) / max(float(x.std()), .05)
    elif mode != "unit":
        raise ValueError("Unknown input normalization")
    if (config or {}).get("input_layout") == "time_height_width_channel":
        return np.moveaxis(x, -1, 0)[..., None]
    return x


def configuration_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
