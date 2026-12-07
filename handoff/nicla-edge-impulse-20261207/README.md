# Nicla lip-reading data for Edge Impulse

## What to share

Push **this folder** to GitHub. It includes the prepared upload ZIP, the CNN
architecture snippet, and these instructions. No raw NPZ conversion is needed
on Jason's computer. No credentials are included. This package has not been
uploaded to Studio or trained there yet.

The input is one complete word attempt, not one still image. We retain the
16 ordered grayscale mouth frames (40 high x 64 wide) as 16 model channels.
The exporter applies our existing per-attempt motion normalization, then packs
the tensor into one numeric feature vector. No test-set statistics are fitted.


`recordings.zip` contains the original cropped NPZ frame sequences, labels,
collection metadata and quality-control exclusions for reference/reproduction.
It contains no original MP4 video. Do not upload this archive to Edge Impulse.
For Studio use only the extracted files from `preprocessed-dataset.zip`.

## 1. Upload

1. Extract `preprocessed-dataset.zip` locally. Do not upload the ZIP itself.
2. Create a separate **time-series classification** Edge Impulse project.
   This prepared representation uses Raw Data, not the Image processing block.
3. Leave the **explicit validation set disabled**. Let Edge Impulse reserve an
   internal validation portion from training, as in the assignments (start with 20%).
4. Upload only the sample `.json` files from each folder into its matching category:

   | Folder | Category | Expected attempts |
   |---|---|---:|
   | `training/` | Training | 98 |
   | `testing/` | Testing | 40 |

   Infer labels from filenames (`hello.ID.json`, `no.ID.json`, etc.).
   Do not automatically resplit, split each file, or upload `export-manifest.json`
   as a sample. There are four labels: hello, no, stop, silence.

   Alternatively, run this from the extracted folder:

   ```sh
   edge-impulse-uploader --info-file info.labels
   ```

## 2. Set the impulse

- Input frequency: **20,480 Hz**.
- Window length: **2,000 ms**. Window increase: **2,000 ms**.
- One numeric axis: `packed_mouth_feature`.
- Processing block: **Raw Data**. Axis scaling **1**. Feature normalization **off**.
- Learning block: **Classification**.
- Disable zero padding and automatic sampling-rate changes/resampling.
- Generate features. Before training, verify **40,960 features per complete attempt**.
  If the count differs, stop and fix the import/window settings.

**Important:** 20,480 Hz is only the feature-serialization rate used to pack
40,960 tensor values into a two-second sample. The real camera sampling remains
**16 frames over two seconds (about 8 frames/s)**. This is not an audio signal
or a claim of a 20 kHz camera. Do not add spectral analysis, audio DSP, or image
resizing to this representation. Temporal centering is already applied.

## 3. Set the CNN and train

In NN Classifier, switch to **Keras Expert Mode**. Use `keras_model.py` to replace
only the architecture-creation section. Keep Studio's generated dataset loading,
label handling, compile, fit, callback and export code. The snippet creates
`model`; do not also keep the old generated Dense architecture.

The model reshapes 40,960 input values back into (40,64,16), then uses the same
small Conv2D(8/12/16), Dense16, four-class network. Parameter count: **14,104**.
Use Studio's class order, not a hardcoded guess about stop/silence ordering.

Suggested starting settings: learning rate 0.001, batch size 8, up to 300 epochs,
early stopping on validation loss with best-weight restoration. Our local run
used patience 80. Keep any Studio augmentation that changes feature order off.
The architecture includes small spatial translation during training only.
The local right-shift temporal augmentation is not included in this Studio
snippet, so do not expect identical scores or training behavior.

This upload merges our former 73 training and 25 validation clips into 98
training-category clips. Edge Impulse chooses a new internal validation split.
The 40 reserved test clips remain untouched in testing/. Its validation score
is not directly comparable to our earlier whole-session validation score.

Select settings using internal validation only. Freeze the choices before Model testing
on the 40 reserved test attempts. This is one speaker/day, not a demonstration
of new-speaker or new-day generalization. Our local test set has already been
examined once for a separate model; don't repeatedly select Studio models using it.

## Checks before claiming it works

- 98 training / 40 testing attempts and four labels in the correct categories.
- Internal validation enabled during training, not live Nicla trials.
- 40,960 raw features, no additional normalization or resampling.
- Architecture input `(40960,)`, internal reshape `(40,64,16)`, output four classes.
- Quantized model tested separately from floating point.
- Match exported class labels and feature layout when integrating the new model
  into the camera firmware. The default motion/image example is not a complete
  camera application for this input representation.

Local checks verify JSON schema fields, all feature values/order after JSON
round-trip, source hashes, splits and Keras forward-pass compatibility. **Studio
import, feature generation, training, and board deployment are not yet verified.**
Start with one sample and confirm the generated-feature length before uploading
or processing the full dataset. Platform plan/resource limits may still require
adjustment. If Studio rejects the packed input, do not split the frames as a workaround.

## Sources and reproducibility

- Exporter: repository root `export_nicla_edge_impulse.py` (requires the current
  `lipread/common.py` temporal-centering implementation).
- Source dataset: reviewed 138 usable attempts from 160 captures. Corrupted clips
  are excluded. Three collection sessions are development/training. A separate session tests.
  Whole attempts stay together. The training-category sessions mix when Studio
  selects internal validation; this is not a whole-session validation split.
- Source and export hashes are preserved in `export-manifest.json` inside the ZIP.
- [JSON data format](https://docs.edgeimpulse.com/tools/specifications/data-acquisition/json-cbor)
- [Uploader and categories](https://docs.edgeimpulse.com/studio/projects/data-acquisition/dataset/uploader)
- [Raw Data](https://docs.edgeimpulse.com/studio/projects/processing-blocks/blocks/raw-data)
- [Keras Expert Mode](https://docs.edgeimpulse.com/studio/projects/learning-blocks/expert-mode)
