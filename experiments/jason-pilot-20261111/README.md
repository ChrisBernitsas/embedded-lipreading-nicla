# First real-data pilot — 2026-11-11

## Data and preprocessing

- Raw source commit: `eaa3301` (Jason's uploaded recordings).
- 55 videos with matching JSON metadata, one speaker (`jason`), one session
  (`day1`), five attempts per class across ten words plus `other`.
- All 55 attempts passed preprocessing. Eleven tied timestamp entries across
  eight recordings were removed before sampling, keeping one frame per timestamp.
  Original videos/metadata were not modified, nominal fps was not substituted,
  and backward/nonfinite timestamps still fail validation.
- One face per sampled frame, proportional mouth crop, grayscale, 48×48 pixels,
  16 chronological frames sampled over two seconds. Crop previews were generated
  and an example was visually inspected.
- With only one session, this is explicitly an attempt-level pilot split:
  33 training / 11 validation / 11 test attempts (3/1/1 per class). Frames from
  an attempt never cross splits. This does not test new sessions or speakers.

## Frozen first baseline

The existing 6,971-parameter temporal-channel CNN was trained with the default
settings: Adam 0.001, batch 16, maximum 30 epochs, validation-loss early stopping
with patience seven and best-weight restoration. It stopped after ten epochs.
Training and int8 calibration used only the training split. Architecture and
hyperparameters were not changed after viewing test results.

Train → convert → full-int8 export → validation/test prediction completed on
real recordings. The int8 model file is 14,000 bytes (14.0 decimal kB), not the
size of complete Nicla firmware.

## Results and limitations

- Int8 validation: 1/11 correct (9.1%).
- Int8 test: 1/11 correct (9.1%).
- Both confusion matrices show every attempt predicted as `yes`. This baseline
  has not learned useful discrimination. Its overall confidence is also low.
- These are complete-attempt scores, not individual frame scores. With one test
  attempt per class and one speaker/session, no generalization claim is justified.
- Laptop inference mean: approximately 0.063 ms over 200 timed runs after 20
  warmups. Includes input quantization, tensor I/O, model invocation, and output
  dequantization. Excludes camera and mouth preprocessing. See laptop-profile.json.
- Int8 input storage: 16×48×48 = 36,864 bytes. Full activation arena, camera/face
  detector working memory, and on-board timing remain unmeasured. This input
  count is not an estimate of the complete system's RAM.
- No Nicla deployment or on-board face detector was validated in this experiment.

Next: inspect timing/crops across all classes, gather additional speakers and
sessions, compare model/input choices using validation, and reserve fresh recordings
for the final measurement after those development choices. Do not treat this pilot
test set as an untouched benchmark for further model selection.

## Reproduce

```sh
python prepare.py --raw data/raw --split-by attempt --output data/pilot-reproduced
python train.py --dataset data/pilot-reproduced --output artifacts/pilot-reproduced --epochs 30
python evaluate.py --dataset data/pilot-reproduced --model artifacts/pilot-reproduced --split validation
python evaluate.py --dataset data/pilot-reproduced --model artifacts/pilot-reproduced --split test --confirm-final
```

See dataset-manifest.json for the frozen attempt assignments and source-content
hashes. Model files, metrics and history here refer to this first baseline only.
The example PNG shows actual processed frames from a `hello` recording.
