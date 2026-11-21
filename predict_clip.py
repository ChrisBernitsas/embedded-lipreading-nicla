"""Predict one recorded clip locally, using the model's own preprocessing."""
import argparse
import json
from pathlib import Path

import numpy as np

from lipread.common import MouthCropper, stack_sequence
from lipread.dataset import process_record
from lipread.modeling import load_predictor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    a=p.parse_args();metadata,predict=load_predictor(a.model)
    sidecar=a.video.with_suffix('.json')
    record={'path':str(a.video.resolve())}
    if sidecar.exists():
        data=json.loads(sidecar.read_text())
        record.update({k:data[k] for k in ['timestamps','fps'] if k in data})
    # The collection label is deliberately not supplied to preprocessing/model.
    frames=process_record(record,metadata['config'],MouthCropper(metadata['config']))
    scores=predict(stack_sequence(frames,metadata['config']))
    print(json.dumps([{'word':metadata['labels'][int(i)],'confidence':float(scores[i])}
                      for i in np.argsort(scores)[-3:][::-1]],indent=2))


if __name__=='__main__':main()
