# Revised mouth preprocessing and real-data pilot — November 11, 2026

## Decision

Use a rectangular **64 × 32 grayscale mouth region**, with the full lips and
nearby context, as the current front-facing prototype. This replaces a wide ROI
stretched to 48 × 48. A proportional box is cheaper to reproduce on the board than
the older desktop project's dlib 68-landmark lip mask. It is a practical starting
point, not a claim that this is the best crop for every face or pose.

The normalized mouth rectangle is `[0.18, 0.64, 0.64, 0.30]` within the face.
A timestamp-based EMA (150 ms time constant) smooths face position/scale on every
source frame. Resize fits the ROI within the target rectangle and replicates edge
pixels for the small remaining margins; it never independently stretches x/y.
Missing/multiple faces and large position jumps reset tracking. Offline preparation,
collection preview, and laptop prediction share this implementation. The original
raw recordings and sidecars are unchanged. Older square-model metadata still uses
the original crop path, so earlier artifacts are reproducible.

We reviewed five sampled frames from each of all 55 clips in `crop-review-0.png`
through `crop-review-4.png`. Full mouths remain visible in these examples. All
55 clips passed the stricter frame-by-frame face/timing checks; rejected.json is
empty. This does not verify other speakers, poses, lighting, or the Nicla camera.

## Data and split

- Jason, one recording session, 55 MP4/JSON pairs; five per class.
- Ten target words plus `other`. No extra class or synthetic training examples.
- Same frozen attempt assignments as the earlier pilot: 33 train, 11 validation,
  11 test (three/one/one per class). Source hashes are checked when reusing a split.
- 16 chronological frames over two seconds, sampled at 8 Hz. A repeated timestamp
  is collapsed by keeping one corresponding frame, as documented in the first pilot.
- Current processed data locally: `data/pilot-20261111-crop-v2-reviewed/`.
  Regenerate from the committed raw clips using the main README commands.

## Comparison on validation only

Both runs use identical revised crops/splits, seed 42, Adam 0.001, batch size 11,
a maximum of 100 epochs, and early stopping on validation loss with patience 25.
Calibration uses training examples only. The spatial CNN is selected for further
work, based on validation, not the old test results.

| Model | Float train | Float validation | Int8 validation | Parameters | Int8 export |
|---|---:|---:|---:|---:|---:|
| Original pooled head, revised crops | 12.1% (4/33) | 9.1% (1/11) | 18.2% (2/11) | 6,971 | 14,144 bytes |
| Spatial head, revised crops | 90.9% (30/33) | 63.6% (7/11) | 63.6% (7/11) | 30,779 | 38,656 bytes |

The spatial head uses Flatten instead of global average pooling, retaining where
mouth features occur. This is still a temporal-channel CNN: 16 ordered frames are
input channels. It is **not CNN+LSTM**, not Edge Impulse training, and not a finished
continuous word recognizer. Early stopping restored the best validation-loss
weights; the spatial run completed 97 epochs and the pooled run completed 100.
The float/int8 discrepancy in the weak pooled model reflects near-tied class
scores; it is not evidence of a reliable two-class capability.

The initial square-crop pilot had 9.1% validation/test accuracy and predicted yes
for every clip. Several things changed since that run (crop, training budget and
spatial head), so we do not attribute all improvement to cropping. The two new
runs above isolate the head choice on the same revised inputs/training budget.

**No new test evaluation was performed.** The old pilot's test clips were already
examined. Keep them fixed, but obtain a fresh final holdout after development.
An 11-clip same-speaker/session validation set is extremely small; one changed
prediction moves the accuracy by 9.1 percentage points. These results do not
establish the 70% final target or unseen-speaker performance.

## Budget and timing (spatial model)

- Int8 model file: **38,656 bytes (38.7 decimal kB)**; not total firmware flash.
- Int8 input: **32,768 bytes (32.8 kB)**.
- Static sum of nonconstant graph tensors without lifetime reuse: **51,794 bytes
  (51.8 kB)**. This is a tensor-storage budgeting estimate, not total RAM or a
  bound for the TFLM arena. It excludes scratch allocations, alignment, runtime
  state, framebuffers, face detector, and crop storage. Those still need measuring.
- Laptop model-only time: **0.061 ms mean**, **0.068 ms p95**, 200 iterations after
  20 warmups on arm64 macOS. Includes input/output conversion and invoke;
  excludes camera capture/cropping. This is not a Nicla latency estimate and does
  not measure response after word end.
- Full train → convert → full-int8 quantize → validation path completed.
- No Nicla integration, RAM measurement, or board timing completed yet.

## Next checks

1. Test camera capture and equivalent face/mouth cropping on the Nicla before
   large-scale collection; desktop OpenCV/dlib code does not transfer unchanged.
2. Collect more sessions and speakers with the same vocabulary and originals.
3. Evaluate on validation during development; reserve fresh final recordings.
4. Measure live false triggers, word-end latency, and full on-board memory.

## Reproduce

Commands are in the main README. `spatial/` and `pooled/` each contain metadata,
training history, int8 validation predictions/confusion counts, laptop timing,
and their exported int8 model. The manifest records configuration and source hashes.
No synthetic data or test examples entered training or quantization calibration.

References: the older local project's `scripts/extract_lips.py` (dlib landmarks),
OpenCV's face cascade API (https://docs.opencv.org/4.x/d1/de5/classcv_1_1CascadeClassifier.html),
and the original LRW paper's mouth-centered preprocessing
(https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16/chung16.pdf).
The paper motivates preserving mouth context; these particular dimensions and
ratios are our prototype choices, not a validated recommendation from that paper.

AI assistance: Codex implemented the crop changes, training comparison, checks,
and presentation update. Team members should review the code and report this
assistance according to the course requirements.
