# Embedded lip reading — Nicla Vision project

Ten target words plus `other`, collected with laptop webcams. Python 3.12 is
recommended. This is a starter pipeline, not a trained or board-verified system.

## What is implemented

- `collect.py`: guided webcam collection, two-second attempts, randomized labels,
  three-second countdown, mouth preview, retry, speaker/session metadata, no audio.
- `prepare.py`: the SAME face-to-mouth preprocessing for recorded videos or ordered
  image folders; real-time sampling, contact-sheet previews, rejection reasons,
  duplicate-source checks, and frozen train/validation/test assignment.
- `train.py`: a small temporal-channel CNN and full-int8 TFLite export. Frames are
  ordered input channels, so it uses motion sequences rather than one still image.
- `evaluate.py`: per-class confusion counts, accuracy, precision/recall/F1 and
  laptop latency; validation by default, explicitly frozen test evaluation.
- `predict.py`: rolling two-second LAPTOP inference, confidence filtering and
  duplicate suppression. Same cropping, normalization and temporal sampling.
- Host pipeline tests and GitHub CI.

## Setup (each teammate)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows use `py -3.12 -m venv .venv`, then `.venv\Scripts\activate`.
On macOS, allow camera access for the terminal/Python process when prompted.
Close Zoom/FaceTime if they hold the camera. Use `--camera 1` if the wrong camera opens.

## 1. Pilot collection

```sh
python collect.py --speaker chris --session day1 --repetitions 5
```

Record consenting participants. Use anonymous speaker IDs for friends. Change
the session ID when returning later, changing setup, or recording on another day.
Speaker IDs must be unique across laptops. Each attempt gets a UUID to avoid collisions.

The preview is unmirrored. Face forward, one person in view, steady camera and
adequate light. Check the small mouth preview: both lips should fit during speech.
Press SPACE, wait for the countdown, and say the prompted word ONCE naturally
inside the two-second recording; keep brief stillness before/after. Do not silently
exaggerate mouth movements. R discards the previous saved attempt and retries it;
Q quits. A session of 5 repetitions is 55 clips including `other`.

For `other`, mix still lips, unrelated mouth movement, and non-target words. Do
not use one repeated unrelated word as the entire other class. Target words:
**hello, goodbye, yes, no, please, thanks, help, stop, water, computer**.
The vocabulary is a pilot choice; revise it before large-scale collection if needed.

Record the pilot first. After reviewing crops/timing, aim initially for 20–30
attempts per word per speaker, spread across sessions. More data may be needed.
Record some additional `other` clips with `--labels other --repetitions 20`.

Original video and JSON sidecars go to `data/raw/<speaker>/<session>/` and are
ignored by Git by default. The team deliberately committed Jason's small pilot
to this PRIVATE repository to share it; use separate private storage for larger
collections. No audio is captured or used for labeling/inference. Keep originals
private and share them with your teammate only through an agreed private folder.
Merge both laptops' speaker folders into one `data/raw/` before preparing data.
Do not make the repository or participant recordings public without consent.

## 2. Prepare and inspect

```sh
python prepare.py --split-by session
```

Default processing: one frontal face detected with OpenCV, a proportional lower-face
mouth box, grayscale, 48×48, 16 chronological frames sampled at 8 Hz over two seconds.
This is an estimated mouth region, not anatomical lip landmarks. No face, multiple
faces, bad timing, insufficient duration, or duplicate source content is rejected.
Review `data/processed/previews/` visually and `rejected.json` before training.
The `mouth_box` ratios in `config.json` can be adjusted during the pilot. If you change
preprocessing, regenerate the entire dataset into a NEW output directory and retrain.

Session split is the default: every (speaker, session) stays together. Aim for
80% development / 20% test, with 20% of development held for validation; group
counts are rounded, so actual percentages differ with few sessions. At least
three groups are required and every class must occur in every split. Collect all
labels in each session. For >=3 speakers, `--split-by speaker` gives a stronger
test on unseen speakers. Session splits can still include the same people on both sides.

For a limited pilot ONLY, `python prepare.py --split-by attempt` splits whole
attempts by class (roughly 64/16/20). Never split individual frames. This pilot
score is not a claim of session-independent or speaker-independent accuracy.
All attempted splits and their limitations should be reported.

Existing sources:

```sh
python prepare.py --import-manifest examples/import.csv --output data/imported
```

Edit the CSV first: one row per COMPLETE attempt, `path,label,speaker,session,fps`.
Paths are relative to the CSV location or absolute. A source may be a video or
a directory of ordered image frames; original fps is required for image sequences.
Natural numeric frame order is used. Arbitrary still images are not word sequences.
Long recordings must first be separated into labeled attempts; the importer uses
the first two seconds and does not find word boundaries automatically. Image inputs
must contain the original full face, not previously cropped lips, to use this cropper.

Prepared manifests freeze the split and config. Do not regenerate splits to improve
test results or put copies of an attempt into different sessions. Dataset changes
require a new output directory; coordinate a single frozen manifest with your teammate.

## 3. Train, validate, then test

```sh
pip install -r requirements-train.txt
python train.py --dataset data/processed --output artifacts/baseline
python evaluate.py --model artifacts/baseline --split validation
# Only after architecture and thresholds have been selected using validation:
python evaluate.py --model artifacts/baseline --split test --confirm-final
python predict.py --model artifacts/baseline
```

The first real-data pilot is documented in `experiments/jason-pilot-20261111/`.
It scored 9.1% on a tiny same-session test and is not a working word recognizer.
Synthetic smoke tests verify plumbing only and are not performance evidence. The starter CNN is the compact
baseline/fallback; the proposed CNN+LSTM is a later experiment, not implemented here.
The training script uses local TensorFlow; it does not create an Edge Impulse project
or upload data. If the course requires Edge Impulse training/import, decide that path
with the instructor and verify the temporal input format rather than using independent
image classification. Exported int8 calibration uses training examples only.

## 4. Nicla milestone — still to implement and verify

Before a large data collection, check camera capture, face/mouth cropping, memory,
supported operators and latency on the actual Nicla Vision. Laptop OpenCV code does
not run unchanged on the board. Port an equivalent cropper or revise both pipelines
consistently; compare crops from both cameras and gather Nicla recordings if needed.

No firmware or on-board face detector is included yet. A TFLite file alone is not
proof that the complete pipeline fits. Continuous inference, no-face handling,
false triggers, latency AFTER word end, and unseen-speaker behavior must all be
measured separately from clip test accuracy. The 70% accuracy / <1 second after-word
target is a project goal, not a verified result; a rolling two-second window may
require temporal-alignment training to reach the latency goal.

## Tests and collaboration

```sh
pip install -r requirements-dev.txt
python -m pytest -q
```

Use branches and pull requests for code changes. Commit config changes before new
collection; agree on the same ten labels and version. Raw clips, generated crops,
credentials and artifacts are ignored. No footage from the earlier lip-reading
project is copied into this repository.

## References and assistance

- OpenCV face cascade API: https://docs.opencv.org/4.x/d1/de5/classcv_1_1CascadeClassifier.html
- TensorFlow full-integer conversion: https://ai.google.dev/edge/litert/models/post_training_integer_quant
- AI assisted in scaffolding this starter and its tests. Team members must review,
  understand and validate the code and document assistance in course submissions.
