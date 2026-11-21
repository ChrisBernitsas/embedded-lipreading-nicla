"""Prepare ONLY the old project's train/validation lip images for pretraining."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from lipread.common import MouthCropper, fit_mouth, load_config, natural_key, write_json


def prepare_legacy(project, output, config, source_kind='masked'):
    project, output = Path(project), Path(output)
    if output.exists():
        raise ValueError("Use a new legacy output directory")
    output.mkdir(parents=True)
    rows, seen, rejected = [], set(), []
    cropper=MouthCropper(config) if source_kind=='context' else None
    for split, filename in [('train', 'train.csv'), ('validation', 'val.csv')]:
        for row in csv.DictReader((project/'data/processed/dataset_splits'/filename).open()):
            relative = Path(row['image_path']).parent
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError("Invalid legacy frame path")
            if str(relative) in seen:
                raise ValueError("Legacy attempt appears more than once/across splits")
            seen.add(str(relative))
            image_root='speaking_frames' if source_kind=='context' else 'lips'
            files = sorted((project/'data/processed'/image_root/relative).glob('*.jpg'), key=natural_key)
            if not files:
                raise ValueError(f"Missing old frames: {relative}")
            indexes = np.round(np.linspace(0, len(files)-1, config['sequence_frames'])).astype(int)
            digest = hashlib.sha256()
            images = []
            fps=None
            if cropper:
                video=project/'data/raw/videos'/relative.with_suffix('.mp4')
                cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
                if fps<=0:raise ValueError(f'Missing original video FPS for {relative}')
                cropper.reset()
            for file in files:
                digest.update(file.read_bytes())
                image = cv2.imread(str(file), cv2.IMREAD_COLOR if cropper else cv2.IMREAD_GRAYSCALE)
                if image is None:raise ValueError(f"Unreadable {file}")
                if cropper:
                    frame_index=int(file.stem.rsplit('_',1)[-1])
                    crop,_=cropper.crop(image,timestamp=frame_index/fps)
                    if crop is None:
                        rejected.append({'source_attempt':str(relative),'split':split,'reason':f'Face crop failed at {file.name}'})
                        images=[];break
                    images.append(crop)
                else:images.append(fit_mouth(image, config))
            if not images:continue
            key = hashlib.sha256(str(relative).encode()).hexdigest()[:24]
            sequence = Path('sequences')/(key+'.npz')
            (output/'sequences').mkdir(exist_ok=True)
            np.savez_compressed(output/sequence, frames=np.stack(images)[indexes])
            rows.append({'attempt_id':key,'label':row['label'],'split':split,
                         'sequence':str(sequence),'source_sha256':digest.hexdigest(),
                         'original_frames':len(files),'source_attempt':str(relative)})
    if {r['label'] for r in rows if r['split']=='train'} != {r['label'] for r in rows if r['split']=='validation'}:
        raise ValueError('Legacy training/validation class coverage differs')
    write_json(output/'manifest.json', {'config':config,'labels':sorted({r['label'] for r in rows}),
        'records':rows,'test_images_loaded':False,
        'temporal_policy':'Old speech-trimmed sequences resampled by normalized position; repeated frames are explicit legacy-pretraining behavior, not 48 distinct frames or a two-second sensor window.',
        'source_kind':source_kind,
        'crop_policy':('Same foreground mouth/context cropper as current clips, on original speech frames with original video FPS.' if cropper else 'Existing 112x112 masked lip images fitted without additional aspect stretching. Different from current proportional mouth/context crops.'),
        'rejected':rejected})
    print(f"Legacy prepared: {len(rows)} attempts; old test images never loaded")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/rich-v1.json'))
    p.add_argument('--source-kind',choices=['masked','context'],default='masked')
    a=p.parse_args();prepare_legacy(a.project,a.output,load_config(a.config),a.source_kind)
