# Embedded lip reading — Nicla Vision project

Ten target words plus `other`, collected with laptop webcams. Python 3.12 is
recommended. A small real-data pilot has been trained; it is not a board-verified
or reliable continuous word recognizer yet.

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

## Preprocessing map

See [PREPROCESSING.md](PREPROCESSING.md) for the current pipeline, collection
protocol, quality checks and remaining milestones. Laptop model development has resumed. Board deployment and Edge Impulse training
have not been performed for the current models.

## Latest results — November 20, laptop only

All 220 clips from four speakers pass reviewed foreground-mouth preprocessing.
We compared the small CNN with a stronger shared frame CNN plus temporal
convolutions, using 48 distinct chronological 96×64 crops per two-second clip.
Training ran locally on the CPU, not Edge Impulse or the laptop GPU.

| Candidate | Validation (33 attempts) |
|---|---:|
| Previous normalized small CNN | 9/33 (27.3%) |
| Rich temporal model from scratch | 4/33 (12.1%) |
| Old-project frame/backbone transfer | 5/33 (15.2%) |
| Transfer with matched mouth context | 7/33 (21.2%) |
| Same transfer with visual activity alignment | 8/33 (24.2%) |
| Light regularization, no augmentation control | 3/33 (9.1%) |

The larger model did not improve on the small CNN. Keep the small CNN as the
best development candidate. Neither meets the 70% goal. Validation has been used
for several comparisons and is no longer an unbiased final performance estimate.
The previously scored 44-attempt test is also development evidence; no new test
scoring was performed. Collect fresh recordings for final evaluation.

Pretraining on the old project's **different 50-word task** reached 97.7% validation;
matched-context adaptation reached 96%. Those are source-task scores, **not**
accuracy on our ten words. Only old training/validation images were used; old test
images were not used. Its spoken word `other` was not mapped to our background class.

Double-click **Run Laptop Demo.command** for the best small CNN, or
**Run Rich Laptop Demo.command** for the experimental larger model. These open
the webcam locally; they do not program either board. Camera permission is needed.
The confidence gate is provisional; continuous false triggers and misses still
need measurement. Q closes the preview.

Evidence and reproduction: [rich laptop experiments](experiments/rich-laptop-20261120/README.md).
Next: increase from five to roughly 20–30 attempts per class/person across sessions,
review crops, and freeze a fresh evaluation set. More recordings do not guarantee
70%; further changes must be judged on new development data.

## Current pilot (November 11)

Jason supplied 55 original clips, five per class, from one speaker/session.
Version 2 preprocessing uses a smoothed face box and a **64 wide × 32 high** mouth
crop with aspect-preserving resizing. All 55 passed preparation. Original MP4/JSON
files and the original 33 train / 11 validation / 11 test assignments are unchanged.

The new CNN retains the spatial mouth features instead of averaging them away.
It achieved **63.6% int8 validation accuracy (7/11)**; float training accuracy was
90.9% (30/33). This is a tiny, same-speaker/session development result, not evidence
of accuracy on new speakers or continuous video. The original CNN trained on the
same revised crops achieved 18.2% int8 validation accuracy. Crop changes alone are
not proven to explain the improvement. See `experiments/jason-crop-v2-20261111/`.

Latest model: 30,779 parameters, 38,656-byte int8 export. No new test evaluation was
run during this comparison. The old pilot's test was already examined; collect a
fresh final holdout for a credible final evaluation. Keep gathering other speakers
and sessions; do not treat this pilot as ready for deployment.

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

Latest local comparison (November 20): `experiments/model-comparison-20261120/`.
An 80% development / 20% test attempt split gives 143 training, 33 validation,
and 44 test clips. Test allocation is balanced within each speaker/class. This
measures new attempts from represented speakers/sessions, not new-speaker accuracy.
The same recordings have been used in earlier development, so this is not a fresh
final test. CNN and small CNN+LSTM variants were compared using validation only.
The best candidate was the CNN with per-sequence brightness/contrast normalization:
9/33 (27.3%) validation and, after freezing selection, 8/44 (18.2%) test.
The normalized CNN+LSTM scored 1/33 validation and was not selected. A separate
speaker-disjoint normalized CNN check scored 5/55 on Chris, with Charles/Michelle
for training. These results do not meet our goal and should not be deployed.
All experiments and selection criteria are preserved; no test-based retuning.

Reproduce into new output directories (commands preserve old results):

```sh
python resplit.py --source data/processed-20261120-foreground-v4 \
  --output data/attempt-normalized --normalization sequence_standardize
python train.py --dataset data/attempt-normalized --output artifacts/cnn-normalized \
  --architecture spatial --epochs 200 --batch-size 11 --patience 60
python train.py --dataset data/attempt-normalized --output artifacts/lstm-normalized \
  --architecture cnn_lstm --epochs 200 --batch-size 11 --patience 60
```

`resplit.py` reuses reviewed pixel sequences unchanged, writes a new split manifest,
and records provenance. For the unnormalized comparison omit `--normalization`.
Sequence normalization subtracts each clip/window's mean and divides by its standard
deviation (floor 0.05), using the same shared code in training and laptop prediction.
The LSTM shares one CNN across frames and uses a fixed, unrolled 16-step LSTM for
builtin full-int8 TFLite export. Export success does not verify Nicla compatibility,
RAM, camera processing, or speed. Current best output is a development artifact.

November 20 update: all 220 clips from four speakers now pass v4 preprocessing.
Foreground selection plus a second detector recovered background-face and transient
detection failures. All 220 original clips were reviewed via five sampled frames,
and every prepared 16-frame mouth preview was visually checked. This checks crop
visibility, not independent word-label transcription. No source clips were changed.
The speaker-disjoint baseline uses Charles/Michelle for training (110), Chris for
validation (55), and Jason for a reserved development test (55). Both early-stop
and extended runs score 9.1% validation; the longer run overfits training without
generalizing to Chris. This is harder than the earlier same-speaker pilot and is
not evidence of a usable live model. Jason's old clips are not a fresh final test.
See `experiments/four-speaker-20261120/` for frozen data assignments and evidence.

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

Default processing: a foreground frontal face detected with OpenCV, a proportional lower-face
mouth box, grayscale, 64×32, 16 chronological frames sampled at 8 Hz over two seconds.
Version 2 smooths the face box with a 150 ms time constant on every source frame,
then resizes without stretching the mouth, padding narrow margins with edge pixels.
It keeps the full lips and nearby context; it does not mask out the lip outline.
Version 3 acquires the largest face only when its area is at least 1.5 times the
next face's area, then follows the matching position and scale. Smaller background
faces are ignored and their frame count is saved in the manifest. If the foreground
face disappears, the cropper rejects the frame rather than switching to a smaller
background person. Similar-size people at acquisition remain ambiguous.
Missing/ambiguous foreground faces or a large head jump reset tracking. Preparation rejects
attempts with these interruptions; live inference clears its rolling window.
Collection preview and live inference use the same cropper. The preview is guidance;
raw videos are always saved so preprocessing can be revised without rerecording.
This is an estimated mouth region, not anatomical lip landmarks. Missing or ambiguous
foreground faces, bad timing, insufficient duration, or duplicate source content are rejected.
Existing model configurations without `face_selection` retain the old single-face rule.
Version 4 retries failed detection using a second face cascade with contrast
equalization. After acquiring a face, it can reuse its position for at most 0.2 s
from the last successful detection, cropping the current frame rather than
repeating old pixels. Fallback and held-box frame counts are saved per attempt.
Long detection loss still rejects the clip. This shared behavior also applies to
the laptop preview/predictor; its cost and availability on the board remain unverified.
Review `data/processed/previews/` visually and `rejected.json` before training.
The `mouth_box` ratios in `config.json` can be adjusted during the pilot. If you change
preprocessing, regenerate the entire dataset into a NEW output directory and retrain.

To reproduce the latest pilot while preserving every original split assignment:

```sh
python prepare.py --raw data/raw/jason --output data/pilot-crop-v2 \
  --split-manifest experiments/jason-pilot-20261111/dataset-manifest.json
python train.py --dataset data/pilot-crop-v2 --output artifacts/spatial-v2 \
  --architecture spatial --epochs 100 --batch-size 11 --patience 25
python evaluate.py --dataset data/pilot-crop-v2 --model artifacts/spatial-v2
python profile_model.py --dataset data/pilot-crop-v2 --model artifacts/spatial-v2
# Optional LAPTOP demo of the committed pilot, not a Nicla deployment:
python predict.py --model experiments/jason-crop-v2-20261111/spatial
```

The earlier square preprocessing remains supported when loading older model
metadata; do not combine an older model with new crop settings.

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
The revised validation-only pilot above supersedes it for ongoing development.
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
