# Lip-reading preprocessing and project map

## Current scope

Laptop development is active; neither Nicla nor Raspberry Pi deployment is underway.
The original 16-frame pipeline remains supported. The research configuration
`configs/rich-v1.json` uses 48 distinct 96×64 mouth crops over two seconds, with
per-sequence normalization. All 220 current clips pass this preparation.
See the current results and limitations in `README.md` and
`experiments/rich-laptop-20261120/README.md`. Edge Impulse has not trained these models.

## Pipeline

```mermaid
flowchart LR
    A[Full-face video + word label] --> B[Check timestamps and duplicates]
    B --> C[Detect one frontal face]
    C --> D[Smooth the face box]
    D --> E[Crop mouth and nearby context]
    E --> F[Grayscale, fit to 64 wide × 32 high]
    F --> G[16 ordered frames over 2 seconds]
    G --> H[Review previews and quality report]
    H --> I[Freeze complete-attempt splits]
    I --> J[Laptop sequence training and validation]
```

Board deployment remains planned work. The processing scripts do not upload recordings
or train automatically.

## Decisions already implemented

| Step | Current behavior | Why |
|---|---|---|
| Originals | Save full-face MP4 and matching JSON, no audio | Cropping can be revised without rerecording |
| Labels | Ten target words plus `other`; one word attempt per clip | Frames from one attempt form one example |
| Metadata | Attempt UUID, speaker, session and actual capture timestamps | Trace recordings and prevent mixed splits |
| Detection | Acquire a clearly largest foreground face, then match its position and scale; record frames with ignored background faces | Follow the person in front without switching to background people |
| Stability | Smooth face position/size with a 150 ms time constant | Reduce detector jitter without tracking individual lips |
| Mouth region | Proportional lower-face rectangle with surrounding context | Keep the complete lips visible without a tight dynamic lip mask |
| Resize | Fit to 64 × 32; preserve proportions and pad narrow margins | Avoid stretching the mouth into a square |
| Color | Grayscale | Keep the input small and consistent |
| Time | Sample 16 ordered frames at 8 Hz over the original two-second window | Preserve sequence order and real elapsed time |
| Storage | uint8 sequences and chronological preview grids | Inspect and reuse the same processed inputs |
| Later normalization | Divide grayscale values by 255 at the shared input step | Use the same numeric input scale in training and prediction |
| Invalid input | Reject timing gaps, missing/ambiguous foreground faces, large head jumps and duplicate sources | Avoid silently manufacturing valid-looking examples |

The dimensions and crop ratios are prototype choices, not an established optimum.
The proportional crop is suitable for our current frontal recordings. It must be
checked on other faces and on the Nicla camera. The older project's dlib landmark
mask is not required for this first embedded prototype, and is not yet a verified
on-board option.

## Collection protocol to keep

- Record one consenting person facing the camera, with the full mouth clearly visible.
- Use a steady camera, adequate light, and a natural speaking pace.
- Press Space, wait for the countdown, then say the prompted word once in the
  two-second clip. Leave a short still interval before and after the word.
- Keep the original videos. Do not resize or manually replace individual frames.
- Use a different session ID when returning later or changing camera/setup.
- `other` should include still lips, varied unrelated mouth movements and non-target
  words. A motionless `other` clip is valid; do not remove it for low motion.
- Initially aim for 20–30 attempts per class per person across sessions. This is a
  collection target, not a guarantee of sufficient data or accuracy. Verify the
  Nicla crop path before expanding collection substantially.

## Quality checks

**Automatic, already implemented:** timestamp integrity, real duration/frame-gap
checks, source duplicates, one-face tracking, expected frame shape/type, per-class
counts, brightness/contrast screening and image-change screening. Quality flags
are advisory; their thresholds are initial screening choices and do not silently
remove recordings. Image change can include head motion or lighting, not just lips.

**Manual, still needed as data grows:** full lips visible throughout the clip,
correct word label, full utterance inside the clip, reasonable focus/exposure,
and no interruption. Neither the detector nor a quality score verifies that the
person spoke the correct word. Do not infer a word from one static frame.

**Do not add yet:** an audio-based speech detector, a tight lip mask, aggressive
contrast changes, independent random frame transforms, or automatic trimming that
changes the live task. The old project selected speaking frames using audio;
our planned live system is visual-only. Any future alignment or augmentation must
be consistent with the intended live pipeline and evaluated separately.

## Historical initial audit (November 11)

- 55 accepted clips, five per class, one speaker and one session.
- Shape per attempt: 16 × 32 × 64 grayscale uint8 values.
- The original split is unchanged: 33 train / 11 validation / 11 test.
- Zero duplicate sources and zero advisory quality warnings in the current audit.
- Eleven tied timestamp entries were removed by keeping one frame per timestamp;
  original MP4/JSON files were preserved.
- Preview sheets show sampled frames from every clip. No claim of unseen-speaker
  or Nicla-camera quality follows from this single-speaker audit.

Evidence: `experiments/jason-crop-v2-20261111/preprocessing-audit.json` and the five
`crop-review-*.png` sheets. Prepared data: `data/pilot-20261111-crop-v2-reviewed/`.

To rerun the audit without training:

```sh
python audit_preprocessing.py --dataset data/pilot-20261111-crop-v2-reviewed \
  --output data/preprocessing-review-new.json
```

## Roadmap and ownership

| Stage | Work | Owner | Completion check |
|---|---|---|---|
| Done | Record and preprocess initial 55 clips | Jason: recordings; Chris: preprocessing review | Original clips, processed sequences and audit available |
| Next | Compare laptop/Nicla mouth regions on both team members | Chris, with Jason reviewing examples | Full lips remain visible; record actual board behavior |
| Next | Collect more sessions and speakers using the same protocol | Chris + Jason | Counts and manual quality review recorded |
| Before training | Freeze data version and complete-attempt splits | Chris + Jason | No attempt appears in multiple sets; preserve session/speaker grouping where enough groups exist |
| Later | Verify how Edge Impulse receives complete sequences | Jason, with Chris checking preprocessing | Frame order, scaling and dimensions survive import; no individual-frame word examples |
| Later | Select and train a small temporal model, then test on Nicla | Chris + Jason | Measured accuracy, full memory and latency; not just an exported model file |
| Final | Continuous demo and fresh final evaluation | Chris + Jason | Record missed words, wrong labels, false triggers and response after word end |

The tiny current attempt split is for development. Future final evaluation needs
fresh recordings and should keep speakers or sessions separate when practical.
A different validation split must be documented; do not reshuffle repeatedly to
seek a higher score.
