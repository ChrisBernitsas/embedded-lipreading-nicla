# Export the recorded videos for Edge Impulse

This script runs directly from this repository and its recorded MP4/JSON files.
It does not need `prepare.py`, local training checkpoints, TensorFlow, PyTorch,
or the author's processed-data folders. Use Python 3.12 and the project environment.

```sh
python -m pip install -r requirements-export.txt
python export_edge_impulse.py --download-predictor \
  --output data/edge-impulse --zip data/edge-impulse.zip
```

On Windows, run these with the environment's `python`; on macOS/Linux, activate
`.venv` first. dlib may require a C++ compiler to install. The first export downloads
the official 68-point landmark predictor; later exports reuse it. Its source and
noncommercial dataset terms are described in the
[official dlib example](https://dlib.net/face_landmark_detection.py.html).

The exporter creates **279 CSVs: 223 training and 56 testing**, plus `info.labels`,
an audit manifest, upload instructions and an optional ZIP. Each CSV is one complete
two-second attempt: 48 chronological rows, forty normalized mouth-coordinate axes,
and timestamps in milliseconds. This is a landmark sequence dataset, not an image
dataset. Live camera-to-landmark processing still needs separate application code.

## Splits

The default `--split-mode train-test` combines the 190 fixed training and 33
validation attempts into the 223-file development/training category. Let Edge
Impulse reserve a portion of those training files for validation, as in the labs.
Its new validation score is not directly comparable to the earlier fixed split.
**No test attempt moves to training.** The original 44 test attempts remain there,
plus twelve newly reserved attempts. The original 44 were examined during earlier
development, so obtain fresh recordings for a final independent test.

Use `--split-mode preserve` to retain the fixed 190/33/56 categories instead;
that mode requires Edge Impulse's explicit validation-set option when uploading.

The versioned manifest at
`experiments/edge-impulse-export-20261120/split-manifest.json` freezes the current
recordings and configuration. Source video hashes, labels, and participant metadata
are checked. Newly recorded videos are not silently added; prepare a new frozen
manifest and pass `--manifest PATH` for a later dataset version. No old vocabulary
or source-project recordings are included.

## Upload and initial setup

1. Unzip the export. In a time-series classification project, open **Data acquisition
   → CSV Wizard**, and choose a file under `training/` as the reference.
2. Use the header/comma delimiter, select time-series, map `timestamp` in
   **milliseconds**, and use all forty `lip_*` columns as numeric axes.
   The frequency is **24 Hz**. Keep each complete file as one two-second sample.
3. Once the wizard is configured, upload from the extracted dataset folder:

   ```sh
   edge-impulse-uploader --info-file info.labels
   ```

   Or upload `training/` and `testing/` separately in Studio, selecting the matching
   category and inferring labels from filenames. Do not use automatic train/test
   splitting. Do not upload `export-manifest.json` as sensor data.
4. Verify **223 training / 56 testing**, eleven labels (ten words plus `other`),
   forty axes, and 48 rows per attempt before training.
5. Start with a **2,000 ms window → Raw Data → classifier**. Check that a complete
   window produces 1,920 raw features. The neural architecture and validation
   settings are selected after this import check.

The local SVM averages frames into twelve time bins; this export retains all 48
frames. A newly trained Edge Impulse classifier will not automatically reproduce
the SVM's accuracy. No import, training, or board compatibility is claimed by an
export-only success. Test feature extraction performs no predictions or scoring.

Official references: [CSV Wizard](https://docs.edgeimpulse.com/studio/projects/data-acquisition/csv-wizard),
[uploader and label metadata](https://docs.edgeimpulse.com/tools/clis/edge-impulse-cli/uploader),
[Raw Data](https://docs.edgeimpulse.com/studio/projects/processing-blocks/blocks/raw-data).
