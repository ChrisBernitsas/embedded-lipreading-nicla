"""Prepare recorded videos or ordered image sequences using shared cropping."""
import argparse
import json
import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from lipread.common import MouthCropper, ROOT, configuration_hash, labels_for, load_config, safe_name, write_json
from lipread.dataset import process_record, records_from_csv, records_from_raw, source_hash, split_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--import-manifest", type=Path, help="CSV for existing videos/frame folders")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--split-by", choices=["attempt", "session", "speaker"], default="session")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split-manifest", type=Path, help="Reuse existing attempt assignments; refuses changed/missing sources")
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        parser.error("Prepared dataset already exists. Use a new --output to preserve the frozen split.")
    config = load_config(args.config)
    cropper = MouthCropper(config)
    records = records_from_csv(args.import_manifest) if args.import_manifest else records_from_raw(args.raw)
    accepted, rejected, seen, seen_ids = [], [], set(), set()
    args.output.mkdir(parents=True, exist_ok=True)
    for record in records:
        try:
            if record["label"] not in labels_for(config):
                raise ValueError("Label is not in config.json")
            for name in ["speaker", "session", "attempt_id"]:
                safe_name(record[name])
            if record["attempt_id"] in seen_ids:
                raise ValueError("Duplicate attempt ID")
            digest = source_hash(record["path"])
            if digest in seen:
                raise ValueError("Duplicate source content; do not put copies in different splits")
            crops = process_record(record, config, cropper)
            seen.add(digest)
            seen_ids.add(record["attempt_id"])
            dest = args.output / "sequences" / (record["attempt_id"] + ".npz")
            dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest, frames=crops)
            contact = np.concatenate([np.concatenate(list(crops[i:i+4]), axis=1) for i in range(0, len(crops), 4)], axis=0) if len(crops) % 4 == 0 else np.concatenate(list(crops), axis=1)
            previews = args.output / "previews"; previews.mkdir(exist_ok=True)
            cv2.imwrite(str(previews / (record["attempt_id"] + ".png")), contact)
            accepted.append({k: record[k] for k in ["attempt_id", "label", "speaker", "session"]} | {
                "sequence": str(dest.relative_to(args.output)), "source_sha256": digest,
                "duplicate_timestamps_removed": record.get("duplicate_timestamps_removed", 0),
                "background_face_frames": record.get("background_face_frames", 0),
                "held_face_frames": record.get("held_face_frames", 0),
                "fallback_face_frames": record.get("fallback_face_frames", 0),
            })
        except (ValueError, OSError, KeyError) as exc:
            rejected.append({"path": record.get("path"), "reason": str(exc)})
            print(f"REJECT {record.get('path')}: {exc}")
    write_json(args.output / "rejected.json", rejected)
    missing = set(labels_for(config)) - {r["label"] for r in accepted}
    if missing:
        raise SystemExit(f"Missing classes: {sorted(missing)}. Add recordings before training.")
    split_by = args.split_by
    if args.split_manifest:
        previous = json.loads(args.split_manifest.read_text())
        old = {r["attempt_id"]: r for r in previous["records"]}
        if set(old) != {r["attempt_id"] for r in accepted}:
            raise SystemExit("Accepted attempts changed; cannot silently reuse a different split")
        for row in accepted:
            reference = old[row["attempt_id"]]
            if any(row[k] != reference[k] for k in ["source_sha256", "label", "speaker", "session"]):
                raise SystemExit("Source or label changed; frozen split cannot be reused")
            row["split"] = reference["split"]
        split_by = previous["split_by"]
    else:
        try:
            split_records(accepted, args.split_by, config["seed"])
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    write_json(args.output / "manifest.json", {
        "config": config, "config_sha256": configuration_hash(config),
        "labels": labels_for(config), "split_by": split_by,
        "split_source_sha256": hashlib.sha256(args.split_manifest.read_bytes()).hexdigest() if args.split_manifest else None,
        "records": accepted, "rejected_count": len(rejected),
    })
    print(f"Accepted {len(accepted)}, rejected {len(rejected)}. Inspect previews/ before training.")
    for key, count in sorted(Counter((r["split"], r["label"]) for r in accepted).items()):
        print(f"{key[0]:10s} {key[1]:10s} {count}")


if __name__ == "__main__":
    main()
