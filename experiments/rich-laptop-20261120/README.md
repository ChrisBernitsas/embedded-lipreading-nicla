# Rich laptop experiments — November 20, 2026

## Outcome

The richer input/temporal network and old-project pretraining are implemented.
They have **not reached the 70% target or beaten the previous small CNN**.
Current rich selection: 8/33 validation (24.2%); previous small CNN: 9/33 (27.3%).
See `comparison.json` for all six current-vocabulary candidates, including failures.
`selected/` holds the best rich model, not the best model overall.

All current candidates use the same 143 train / 33 validation / 44 test attempts
from 220 clips, four speakers, eleven classes. Speakers/sessions overlap across
sets. No current candidate was scored on test. The old 44-attempt test has already
been inspected in earlier development and should not serve as a fresh final test.
Repeated validation comparisons also make these exploratory development scores.
No Raspberry Pi, Nicla, Edge Impulse training or webcam live trial was performed.

## Inputs and model

- 48 distinct chronological source frames, mouth context 96 wide × 64 high,
  grayscale, over a two-second window. All 220 current clips passed preparation.
- Monotonic frame selection, maximum permitted timestamp error 45 ms; actual
  timing audit saved separately. No synthesized source pixels.
- Shared frame CNN plus residual temporal convolutions: 358,651 parameters.
- Coherent training-only spatial/temporal/brightness augmentation; validation
  never augmented. The final control used no augmentation and light dropout.
- Best rich variant adds label-free visual activity alignment at model input.
  It trims by frame differences and resamples to 48; this can repeat input frames
  and changes duration. It is experimental, not an actual higher camera frame rate
  or a verified speech boundary detector. Training and prediction use the same rule.
- Source arrays remain unchanged. `manifest-activity.json` preserves the frozen
  split; `manifest-full-window.json` records full-window preparation.

## Transfer provenance

Old project: `ChrisBernitsas/lip-reading-project`, local historical dataset.
Its 50 spoken words do not overlap the ten current targets. Its spoken word
`other` is not our background category. Only old train/validation images were read;
old test images were not used. Whole attempts stay in their original split.

Masked-mouth pretraining used 900 train / 300 validation and scored 293/300
(97.7%) on that old task. Matched mouth-context adaptation used 897 train / 300
validation and scored 288/300 (96%). Three old training attempts failed face
cropping and were excluded; no current clips were excluded. Old clips are
speech-trimmed, mostly one person/session, and have more repetitions; these scores
are not comparable to our current multi-person continuous-window task.

A new classifier was fitted using current training labels only. The old-task
context weights are included for reproducibility; no old raw participant images
or videos are included. Full source manifests and hashes are preserved.
The frame-order diagnostic indicates static/pose-set information in the old task;
it does not demonstrate split leakage and is not current-vocabulary accuracy.

## Reproduce (use new output directories)

Install `requirements-train.txt` in the project's Python 3.12 environment first.
The old source project/data is required only for rebuilding source pretraining.

```sh
python prepare.py --config configs/rich-v1.json \
  --split-manifest experiments/model-comparison-20261120/attempt-normalized-manifest.json \
  --output data/rich-new
python resplit.py --source data/rich-new --output data/rich-activity-new \
  --temporal-policy visual_activity
python train_research.py --dataset data/rich-activity-new --output artifacts/rich-new \
  --pretrained experiments/rich-laptop-20261120/rich-20261120-context-pretrain \
  --transfer-scope backbone --linear-probe --warmup-epochs 0 \
  --learning-rate .0001 --epochs 100 --patience 25 --batch-size 8
python export_research.py --model artifacts/rich-new --dataset data/rich-activity-new
```

`prepare_legacy.py` can rebuild masked or matched-context inputs from the old
project's original CSV splits using `--source-kind masked` or `context`.
Source model and current candidate histories/metadata record actual training times.
Training used local TensorFlow CPU execution. Exact repeatability across machines
is not guaranteed.

## Export and laptop demo

The selected rich export is float32 TFLite with builtin operations, 1,466,164 bytes.
All 33 validation decisions match Keras; maximum probability difference is about
0.0000012. Measured model-only mean latency on this laptop: 5.20 ms, p95 5.38 ms.
These exclude camera/cropping/preprocessing and do not measure board latency or
full application RAM. Float input alone occupies 1,179,648 bytes. There is no int8
or microcontroller-fit claim for this model.

```sh
python predict.py --model experiments/rich-laptop-20261120/selected
python predict_clip.py --model experiments/rich-laptop-20261120/selected \
  --video path/to/recording.mp4
```

`Run Laptop Demo.command` selects the better small CNN.
`Run Rich Laptop Demo.command` selects this research candidate.
Inference runs in a single worker without queuing stale windows. A face/timing
failure clears state and invalidates in-flight results. Raw-video smoke testing
reproduced the saved preprocessing exactly, but the example was misclassified;
see `raw-clip-smoke.json`. Confidence/holdoff settings are provisional and have not
been calibrated for continuous performance. Press Q to quit.

## Next evidence needed

Collect substantially more current-word attempts across sessions, review word
completion/crops, then freeze fresh development and final evaluation data.
Aim initially for 20–30 attempts per class/person; the existing five are limited.
More data does not guarantee success. Keep board deployment paused until laptop
recognition is useful. Do not report old-task pretraining accuracy as project accuracy.

Verification: 41 host tests passed; exported validation probabilities checked;
raw-video preprocessing exactly matched its saved validation sequence.
