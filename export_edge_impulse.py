"""Export frozen word attempts as Edge Impulse mouth-landmark CSV sequences.

Local files only: this command never authenticates, uploads, trains, or predicts.
"""
import argparse
import bz2
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import urllib.request

import cv2
import numpy as np

from lipread.landmarks import distinct_frame_indices, aligned_landmarks
from lipread.common import ROOT, MouthCropper, safe_name, write_json
from lipread.dataset import read_source, records_from_raw, source_hash


CATEGORIES = {"train": "training", "validation": "validation", "test": "testing"}
COLUMNS = [f"lip_{point}_{axis}" for point in range(48, 68) for axis in ("x", "y")]
PREDICTOR_URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
PREDICTOR_SHA256 = "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f"


def category_for(split, split_mode):
    if split_mode not in {"preserve", "train-test"}:
        raise ValueError("Unknown split mode")
    if split_mode == "train-test" and split == "validation":
        return "training"
    return CATEGORIES[split]


def download_predictor(destination):
    destination = Path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.download')
    print("Downloading official dlib 68-point predictor (about 61 MB compressed).", flush=True)
    print("Predictor uses the iBUG noncommercial dataset terms; see EXPORT_EDGE_IMPULSE.md.", flush=True)
    try:
        decoder = bz2.BZ2Decompressor()
        with urllib.request.urlopen(PREDICTOR_URL, timeout=60) as response, temporary.open('xb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(decoder.decompress(chunk))
        if not decoder.eof or hashlib.sha256(temporary.read_bytes()).hexdigest() != PREDICTOR_SHA256:
            raise ValueError("Predictor download failed integrity check")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def validate_records(manifest):
    records = manifest["records"]
    if not records:
        raise ValueError("Empty manifest")
    ids, hashes = set(), set()
    for record in records:
        for key in ("attempt_id", "label", "speaker", "session"):
            safe_name(record[key])
        if record["split"] not in CATEGORIES or record["label"] not in manifest["labels"]:
            raise ValueError("Unknown split or label")
        if record["attempt_id"] in ids or record["source_sha256"] in hashes:
            raise ValueError("Duplicate attempt or source across exported samples")
        ids.add(record["attempt_id"])
        hashes.add(record["source_sha256"])


def write_attempt(path, points, duration_seconds):
    """One complete sequence, nominal uniform timestamps, forty numeric channels."""
    points = np.asarray(points)
    if points.ndim != 3 or points.shape[1:] != (20, 2) or len(points) < 2:
        raise ValueError("Expected time x 20 mouth landmarks x 2 coordinates")
    if not np.isfinite(points).all() or not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Nonfinite landmarks or invalid duration")
    values = aligned_landmarks(points).reshape(len(points), 40)
    if not np.isfinite(values).all():
        raise ValueError("Normalization produced nonfinite values")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["timestamp", *COLUMNS])
        for i, row in enumerate(values):
            writer.writerow([f"{i * duration_seconds * 1000 / len(points):.9f}",
                             *[f"{float(value):.9g}" for value in row]])
    return values


def extract_landmarks(source, config, predictor, dlib):
    frames, times = read_source(dict(source))
    count, duration = config["sequence_frames"], config["clip_seconds"]
    indices = distinct_frame_indices(times, count=count, duration=duration)
    errors = np.abs(times[indices] - np.arange(count) * duration / count)
    if float(errors.max()) > config.get("max_sampling_error_seconds", .045):
        raise ValueError("Source timestamps exceed the frozen sampling tolerance")
    cropper = MouthCropper(config)
    selected = set(map(int, indices))
    points = []
    for i in range(int(indices[-1]) + 1):
        crop, _ = cropper.crop(frames[i], timestamp=float(times[i]))
        if crop is None:
            raise ValueError(f"Foreground face tracking failed at source frame {i}")
        if i in selected:
            x, y, w, h = map(int, cropper.face)
            shape = predictor(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY),
                              dlib.rectangle(x, y, x + w, y + h))
            points.append([[p.x, p.y] for p in shape.parts()][48:68])
    return np.asarray(points), {
        "max_source_sampling_error_seconds": float(errors.max()),
        "source_frame_indices": indices.tolist(),
        "background_face_frames": cropper.background_face_frames,
        "fallback_face_frames": cropper.fallback_face_frames,
        "held_face_frames": cropper.held_face_frames,
    }


def export_dataset(manifest_path, raw_root, output, predictor_path, cache=None, split_mode="train-test"):
    manifest_path, output, predictor_path = map(Path, (manifest_path, output, predictor_path))
    if output.exists():
        raise ValueError("Use a new output directory; existing exports are never overwritten")
    manifest = json.loads(manifest_path.read_text())
    validate_records(manifest)
    category_for("train", split_mode)
    config = manifest["config"]
    raw = {}
    for record in records_from_raw(raw_root):
        if record["attempt_id"] in raw:
            raise ValueError("Duplicate raw attempt ID")
        raw[record["attempt_id"]] = record
    predictor_hash = hashlib.sha256(predictor_path.read_bytes()).hexdigest()
    cached = {}
    if cache:
        cache = Path(cache)
        cached_manifest = json.loads((cache / "manifest.json").read_text())
        if (cached_manifest.get("source_manifest_sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                or cached_manifest.get("predictor_sha256") != predictor_hash):
            raise ValueError("Landmark cache has different manifest or predictor provenance")
        cached = {r["attempt_id"]: r for r in cached_manifest["records"]}
    output.mkdir(parents=True)
    labels_info, exported, failures = [], [], []
    predictor = dlib = None
    for index, record in enumerate(manifest["records"], 1):
        try:
            source = raw[record["attempt_id"]]
            if any(source[key] != record[key] for key in ("label", "speaker", "session")):
                raise ValueError("Raw sidecar differs from frozen labels or participant metadata")
            if source_hash(source["path"]) != record["source_sha256"]:
                raise ValueError("Source video differs from frozen hash")
            cached_record = cached.get(record["attempt_id"])
            if cached_record:
                if any(cached_record[k] != record[k] for k in ("split", "label", "source_sha256")):
                    raise ValueError("Cached attempt differs from frozen manifest")
                with np.load(cache / cached_record["sequence"], allow_pickle=False) as data:
                    points = data["landmarks"]
                provenance = {"landmark_source": "verified development cache",
                              "cache_npz_sha256": hashlib.sha256((cache / cached_record["sequence"]).read_bytes()).hexdigest()}
            else:
                if predictor is None:
                    import dlib as dlib_module
                    dlib = dlib_module
                    predictor = dlib.shape_predictor(str(predictor_path))
                points, provenance = extract_landmarks(source, config, predictor, dlib)
                provenance["landmark_source"] = "raw-video extraction"
            if points.shape != (config["sequence_frames"], 20, 2):
                raise ValueError("Wrong landmark sequence shape")
            category = category_for(record["split"], split_mode)
            relative = Path(category) / f"{record['label']}.{record['attempt_id']}.csv"
            write_attempt(output / relative, points, config["clip_seconds"])
            metadata = {key: record[key] for key in ("attempt_id", "speaker", "session")}
            labels_info.append({"path": relative.as_posix(), "category": category,
                                "label": {"type": "label", "label": record["label"]},
                                "metadata": metadata})
            exported.append({**record, "csv": relative.as_posix(), "category": category,
                             "csv_sha256": hashlib.sha256((output / relative).read_bytes()).hexdigest(),
                             "raw_sidecar_sha256": hashlib.sha256(Path(source["path"]).with_suffix('.json').read_bytes()).hexdigest(),
                             **provenance})
        except Exception as exc:
            failures.append({"attempt_id": record["attempt_id"], "split": record["split"], "reason": str(exc)})
        if index % 20 == 0:
            print(f"Exported {len(exported)}/{index}; failed {len(failures)}", flush=True)
    write_json(output / "export-manifest.json", {
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "split_mode": split_mode,
        "predictor_sha256": predictor_hash, "config": config, "labels": manifest["labels"],
        "csv_columns": ["timestamp", *COLUMNS], "frequency_hz": config["sequence_frames"] / config["clip_seconds"],
        "duration_ms": config["clip_seconds"] * 1000,
        "normalization": "Mouth-corner centering, rotation correction, per-attempt median mouth-width scaling; no dataset-level fitting",
        "timestamps": "Nominal uniform model grid in milliseconds; nearest distinct source frames, within frozen timing tolerance. No synthetic source pixels.",
        "records": exported, "failures": failures, "complete": not failures,
        "test_features_extracted": any(r["split"] == "test" for r in exported),
        "model_training_or_prediction_performed": False, "uploaded": False,
    })
    if failures:
        raise RuntimeError(f"{len(failures)} attempts failed. See export-manifest.json; no upload labels were written.")
    write_json(output / "info.labels", {"version": 1, "files": labels_info})
    counts = Counter(r["category"] for r in exported)
    (output / "README.txt").write_text(upload_instructions(config, counts, split_mode))
    return counts


def upload_instructions(config, counts, split_mode="train-test"):
    count, duration = config["sequence_frames"], config["clip_seconds"]
    frequency = count / duration
    validation_step = (
        "3. Keep the usual internal validation split when training in Edge Impulse.\n"
        "   The former local training and validation attempts are both in training/.\n"
        "   Testing remains unchanged. Validation scores are not directly comparable\n"
        "   to the former fixed 33-attempt validation split.\n"
        if split_mode == "train-test" else
        "3. Enable an explicit validation set in advanced settings. If unavailable,\n"
        "   keep validation/ locally rather than silently changing the split.\n"
    )
    category_folders = "training/ and testing/" if split_mode == "train-test" else "training/, validation/ and testing/"
    return f"""LIP READING — EDGE IMPULSE LANDMARK DATASET

One CSV = one complete word attempt. {count} chronological rows, 40 landmark
coordinate channels and a timestamp column. No images, audio, or raw videos.
Counts: {dict(counts)}. Labels: ten target words plus other.

UPLOAD
1. Unzip this folder. Use a separate time-series classification project for
   this representation; it is not an image-classification dataset.
2. Data acquisition > CSV Wizard: choose ONE CSV under training/ as reference.
   Header present, comma delimiter, time-series data; timestamp is milliseconds.
   The 40 lip_* columns are numeric axes. Rate: {frequency:g} Hz. Keep each entire
   file as one sample; duration {duration * 1000:g} ms. Do not split rows into examples.
{validation_step}
4. After configuring the wizard, upload using the official CLI from THIS folder:

       edge-impulse-uploader --info-file info.labels

   It preserves category, label and participant/session metadata. Alternatively,
   upload {category_folders} separately in Studio, selecting
   their respective categories and inferring labels from filenames.
   Upload only the CSV files; our JSON export manifest is not sensor data.
5. Verify {counts.get('training', 0)} training, {counts.get('validation', 0)} validation,
   {counts.get('testing', 0)} testing samples, eleven labels, forty axes, {count} rows/file,
   {frequency:g} Hz, approximately {duration:g} seconds per attempt. Check before training.

INITIAL IMPULSE
Time-series input, full {duration * 1000:g} ms window, Raw Data on all forty axes,
then a classification learning block. Verify {count * 40} raw features per full
window before choosing a neural architecture. Each full attempt needs one label.
No new model has been trained or tested in Edge Impulse by this exporter.

IMPORTANT
These are per-frame mouth-shape coordinates, not video pixels or our local SVM.
The local SVM additionally averages frames into twelve time bins. A new Edge
Impulse neural classifier will need its own validation; no accuracy is promised.
Camera-to-landmark extraction and identical normalization still run outside the
Edge Impulse classifier. That frontend is not verified on Nicla Vision.
Original split assignments remain recorded in export-manifest.json. Split mode:
{split_mode}. No original test attempt is moved to training. Existing test recordings were
already examined in earlier development; obtain a fresh final evaluation set.
This export extracts test features but performs no predictions or test scoring.
Close Live classification while uploading testing data if you want to avoid
Edge Impulse automatically classifying it against an existing impulse.

REPRODUCE
Run export_edge_impulse.py --help in the repository. It requires numpy,
opencv-python and dlib for uncached attempts plus the 68-point dlib predictor.
Raw MP4/JSON files and the frozen source manifest must be available locally.
Existing files are never overwritten. Failed attempts prevent a complete bundle.

Official references:
https://docs.edgeimpulse.com/studio/projects/data-acquisition/csv-wizard
https://docs.edgeimpulse.com/tools/clis/edge-impulse-cli/uploader
https://docs.edgeimpulse.com/apis/ingestion
https://docs.edgeimpulse.com/studio/projects/processing-blocks/blocks/raw-data
"""


def create_zip(folder, zip_path):
    folder, zip_path = Path(folder), Path(zip_path)
    if zip_path.exists():
        raise ValueError("Refusing to overwrite an existing ZIP")
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                archive.write(file, arcname=(Path(folder.name) / file.relative_to(folder)).as_posix())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "experiments/edge-impulse-export-20261120/split-manifest.json")
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    p.add_argument("--landmark-cache", type=Path)
    p.add_argument("--predictor", type=Path,
                   default=ROOT / "artifacts/models/shape_predictor_68_face_landmarks.dat")
    p.add_argument("--download-predictor", action="store_true", help="Download the official predictor if missing")
    p.add_argument("--split-mode", choices=["train-test", "preserve"], default="train-test",
                   help="train-test combines old train+validation; preserve keeps all three categories")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--zip", type=Path)
    a = p.parse_args()
    if a.zip and a.zip.exists():
        p.error("ZIP already exists; choose a new destination")
    if a.output.exists():
        p.error("Output directory already exists; choose a new destination")
    if a.download_predictor:
        download_predictor(a.predictor)
    if not a.predictor.exists():
        p.error("Landmark predictor missing; pass --download-predictor or --predictor PATH")
    counts = export_dataset(a.manifest, a.raw, a.output, a.predictor, a.landmark_cache, a.split_mode)
    if a.zip:
        create_zip(a.output, a.zip)
    print(f"Complete local export: {dict(counts)}. Nothing uploaded or trained.")


if __name__ == "__main__":
    main()
