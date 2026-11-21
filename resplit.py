"""Copy reviewed sequences into a new frozen attempt split without recropping."""
import argparse
import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from lipread.common import configuration_hash, write_json
from lipread.dataset import split_records


def resplit(source, output, mode="speaker-attempt", normalization=None, temporal_policy=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory; existing splits are never overwritten")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if configuration_hash(manifest["config"]) != manifest["config_sha256"]:
        raise ValueError("Source configuration hash mismatch")
    rows = copy.deepcopy(manifest["records"])
    if len({r['attempt_id'] for r in rows}) != len(rows) or len({r['source_sha256'] for r in rows}) != len(rows):
        raise ValueError("Duplicate attempts or sources")
    split_records(rows, mode, manifest["config"]["seed"])
    if normalization:
        manifest["config"]["input_normalization"] = normalization
    if temporal_policy:
        manifest['config']['input_temporal_policy']=temporal_policy
    if normalization or temporal_policy:
        manifest["config_sha256"] = configuration_hash(manifest["config"])
    output.mkdir(parents=True)
    for row in rows:
        relative = Path(row["sequence"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid sequence path")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    write_json(output / "manifest.json", manifest | {
        "records": rows, "split_by": mode,
        "resplit_source_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "evaluation_scope": "New attempts from represented speakers/sessions; not unseen-speaker accuracy. Existing recordings were used in earlier development, so a fresh final test is still needed.",
    })
    return Counter(r["split"] for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-by", choices=["speaker-attempt", "speaker", "session", "attempt"], default="speaker-attempt")
    parser.add_argument("--normalization", choices=["unit", "sequence_standardize"])
    parser.add_argument('--temporal-policy',choices=['full_window','visual_activity'])
    args = parser.parse_args()
    print(dict(resplit(args.source, args.output, args.split_by, args.normalization, args.temporal_policy)))
