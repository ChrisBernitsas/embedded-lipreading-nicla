# Starter validation

Validation performed on the development laptop on 2026-11-10:

- 16 automated tests passed with Python 3.12, including the optional TensorFlow
  full-int8 conversion/invocation test.
- Tests cover actual video write/decode and timestamp-sidecar round trips,
  ordered image import, temporal sampling, timing gaps, split-group isolation,
  class coverage, quantization, no-face rejection, and report filtering.
- A synthetic 165-attempt dataset exercised the training command for one epoch,
  int8 export and validation evaluation. Inputs were random grayscale sequences;
  resulting accuracy is meaningless and is NOT lip-reading performance evidence.
- The starter CNN has 6,971 parameters; its synthetic-smoke int8 export was 14,000
  bytes. This does not measure activation RAM, camera buffers or board latency.
- An initial hand-written SavedModel wrapper failed conversion with an uninitialized
  READ_VARIABLE operation. Direct Keras conversion fixed it; a regression test now
  converts and invokes the int8 model.

Not yet verified: permission/opening of the user's webcam, real mouth-crop quality,
real-data recognition accuracy, continuous false triggers, unseen-speaker behavior,
or any Nicla Vision firmware, memory, camera/preprocessing or inference timing.
GitHub CI installs the core/dev requirements; the TensorFlow test skips there
unless training dependencies are installed.
