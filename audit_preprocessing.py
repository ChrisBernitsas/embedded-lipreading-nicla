"""Audit prepared word sequences without training a model or changing a split."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from lipread.common import image_shape, write_json


def inspect_frames(frames, config):
    expected=(config['sequence_frames'], *image_shape(config))
    if frames.shape != expected or frames.dtype != np.uint8:
        raise ValueError(f'Expected uint8 {expected}, got {frames.dtype} {frames.shape}')
    values=frames.astype(np.float32)
    motion=float(np.mean(np.abs(np.diff(values,axis=0))))
    summary={
        'mean_brightness':float(values.mean()), 'contrast_std':float(values.std()),
        'dark_pixel_fraction':float(np.mean(values<=5)),
        'bright_pixel_fraction':float(np.mean(values>=250)),
        'mean_absolute_frame_change':motion,
    }
    # Advisory screening only: thresholds are starting points, not proof of
    # unusable data. Static OTHER attempts are valid and must not be discarded.
    warnings=[]
    if summary['mean_brightness']<35:warnings.append('dark: inspect lighting')
    if summary['mean_brightness']>220:warnings.append('bright: inspect exposure')
    if summary['contrast_std']<8:warnings.append('low contrast: inspect crop')
    if motion<1:warnings.append('little image change: inspect word timing; still OTHER can be valid')
    return {**summary,'warnings':warnings}


def audit_dataset(dataset):
    dataset=Path(dataset)
    manifest=json.loads((dataset/'manifest.json').read_text())
    rows=manifest['records'];seen_ids=set();seen_sources=set();entries=[]
    for row in rows:
        if row['attempt_id'] in seen_ids or row['source_sha256'] in seen_sources:
            raise ValueError('Duplicate attempt/source in prepared manifest')
        seen_ids.add(row['attempt_id']);seen_sources.add(row['source_sha256'])
        with np.load(dataset/row['sequence'],allow_pickle=False) as data:
            quality=inspect_frames(data['frames'],manifest['config'])
        entries.append({k:row[k] for k in ['attempt_id','label','speaker','session','split']}|quality)
    return {
        'attempts':len(rows),'counts_per_class':dict(Counter(r['label'] for r in rows)),
        'counts_per_split':dict(Counter(r['split'] for r in rows)),
        'speakers':sorted({r['speaker'] for r in rows}),
        'sessions':sorted({r['speaker']+'/'+r['session'] for r in rows}),
        'shape':[manifest['config']['sequence_frames'],*image_shape(manifest['config'])],
        'tied_timestamps_removed':sum(r.get('duplicate_timestamps_removed',0) for r in rows),
        'warning_attempts':sum(bool(e['warnings']) for e in entries),'records':entries,
        'note':'Advisory image quality checks only. Frame change includes head/lighting motion. These checks cannot verify word labels or that a mouth crop works on unseen speakers. No recordings were removed, no split changed, and no model was trained.',
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output path to preserve earlier audits')
    report=audit_dataset(args.dataset);write_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','note']},indent=2))


if __name__=='__main__':main()
