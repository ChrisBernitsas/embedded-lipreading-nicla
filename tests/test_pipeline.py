import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from collect import save_attempt
from lipread.common import MouthCropper, fit_mouth, image_shape, load_config, natural_key, sample_indices, stack_sequence
from lipread.dataset import process_record, records_from_csv, records_from_raw, split_records
from lipread.modeling import TriggerGate, dequantize_output, quantize_input


def test_temporal_sampling_preserves_duration_and_order():
    config = load_config()
    times = np.arange(61) / 30
    selected = sample_indices(times, config)
    assert len(selected) == 16
    assert selected[0] == 0 and selected[-1] in (56, 57)
    assert np.all(np.diff(selected) > 0)
    assert np.array_equal(selected, sample_indices(times + 100, config, window_start=100))


@pytest.mark.parametrize("times", [np.arange(20)/30, [0, .1, .1, .2], [0, .1, float('nan')]])
def test_bad_recording_timestamps_rejected(times):
    with pytest.raises(ValueError):
        sample_indices(times, load_config())


def test_missing_frames_rejected():
    times = np.concatenate([np.arange(10)/30, np.arange(30, 61)/30])
    with pytest.raises(ValueError, match="gap|distinct"):
        sample_indices(times, load_config())


def test_channel_order_is_time_order():
    frames = np.stack([np.full((48, 48), i, np.uint8) for i in range(16)])
    x = stack_sequence(frames)
    assert x.shape == (48, 48, 16)
    np.testing.assert_allclose(x[0, 0], np.arange(16)/255, rtol=1e-6)


def example_records():
    return [{"attempt_id": f"{speaker}-{session}-{label}-{i}", "speaker": speaker,
             "session": session, "label": label}
            for speaker in ["a", "b", "c", "d", "e"] for session in ["one", "two"]
            for label in ["hello", "other"] for i in range(5)]


@pytest.mark.parametrize("mode", ["session", "speaker", "attempt"])
def test_no_split_leakage_and_complete_class_coverage(mode):
    records = split_records(example_records(), mode)
    allocations = {}
    for row in records:
        key = row["speaker"] if mode == "speaker" else (row["speaker"], row["session"]) if mode == "session" else row["attempt_id"]
        allocations.setdefault(key, set()).add(row["split"])
    assert all(len(values) == 1 for values in allocations.values())
    assert all({r["label"] for r in records if r["split"] == s} == {"hello", "other"} for s in ["train", "validation", "test"])
    assert records == split_records(example_records(), mode)


def test_group_split_requires_enough_groups():
    with pytest.raises(ValueError, match=">=3"):
        split_records([{"speaker": "a", "session": "one", "label": "hello"}], "session")


def test_gate_other_low_confidence_holdoff_and_label_changes():
    gate = TriggerGate(load_config())
    assert not gate.update("hello", .9, 1)
    assert gate.update("hello", .9, 1.25)
    assert not gate.update("hello", .9, 1.5)
    assert not gate.update("hello", .9, 1.75)
    assert not gate.update("other", .99, 4)
    assert not gate.update("hello", .9, 4.25)
    assert not gate.update("no", .9, 4.5)
    assert gate.update("no", .9, 4.75)
    assert not gate.update("no", .1, 8)
    assert not gate.update("no", .9, 8.25)


def test_quantization_roundtrip():
    info = {"dtype": np.int8, "quantization": (1/255, -128)}
    x = np.array([0, .5, 1], np.float32)
    q = quantize_input(x, info)
    assert q.dtype == np.int8
    np.testing.assert_allclose(dequantize_output(q, info), x, atol=1/255)


class DummyCropper:
    def reset(self):
        pass
    def crop(self, frame, timestamp=None):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 48)), (0, 0, 32, 32)


def test_video_capture_sidecar_prepare_roundtrip(tmp_path):
    config = load_config()
    frames = [np.full((64, 64, 3), i * 3, np.uint8) for i in range(61)]
    path = save_attempt(frames, list(np.arange(61)/30), tmp_path, "hello", "speaker1", "day1", config)
    rows = records_from_raw(tmp_path)
    assert len(rows) == 1
    crops = process_record(rows[0], config, DummyCropper())
    assert crops.shape == (16, 48, 48)
    assert crops[-1].mean() > crops[0].mean()
    assert not json.loads(path.with_suffix('.json').read_text())["audio_recorded"]


def test_tied_windows_capture_timestamps_are_deduplicated(tmp_path):
    config = load_config()
    frames = [np.full((64, 64, 3), i * 3, np.uint8) for i in range(61)]
    times = list(np.arange(61) / 30)
    times[15] = times[14]
    save_attempt(frames, times, tmp_path, "hello", "a", "day1", config)
    record = records_from_raw(tmp_path)[0]
    assert process_record(record, config, DummyCropper()).shape == (16, 48, 48)
    assert record["duplicate_timestamps_removed"] == 1


def test_backward_capture_timestamp_is_still_rejected(tmp_path):
    config = load_config()
    frames = [np.zeros((64, 64, 3), np.uint8) for _ in range(61)]
    times = list(np.arange(61) / 30)
    times[15] = times[14] - .01
    save_attempt(frames, times, tmp_path, "hello", "a", "day1", config)
    with pytest.raises(ValueError, match="backward"):
        process_record(records_from_raw(tmp_path)[0], config, DummyCropper())


def test_import_natural_frame_order_and_fps(tmp_path):
    source = tmp_path / "images"; source.mkdir()
    for i in range(61):
        cv2.imwrite(str(source / f"frame{i}.png"), np.full((32, 32, 3), i, np.uint8))
    manifest = tmp_path / "import.csv"
    manifest.write_text("path,label,speaker,session,fps\nimages,hello,a,day1,30\n")
    rows = records_from_csv(manifest)
    crops = process_record(rows[0], load_config(), DummyCropper())
    assert crops.shape == (16, 48, 48)
    assert 55 <= crops[-1].mean() <= 57
    rows[0]['fps'] = ''
    with pytest.raises(ValueError, match="fps"):
        process_record(rows[0], load_config(), DummyCropper())


def test_face_detector_does_not_accept_blank_image():
    crop, box = MouthCropper(load_config()).crop(np.zeros((480, 640, 3), np.uint8))
    assert crop is None and box is None


def test_rectangular_resize_preserves_lip_geometry():
    roi = np.zeros((20, 40), np.uint8)
    roi[5:15, 15:25] = 255
    output = fit_mouth(roi, load_config())
    assert output.shape == (32, 64)
    ys, xs = np.where(output > 128)
    assert abs(np.ptp(xs) - np.ptp(ys)) <= 1
    # Previously exported models must keep their original preprocessing.
    assert fit_mouth(roi, {"image_size": 48}).shape == (48, 48)


def test_crop_smoothing_resets_and_rejects_large_jumps():
    class Detector:
        box = (100, 100, 200, 200)
        def detectMultiScale(self, *args, **kwargs):
            return [] if self.box is None else [self.box]
    cropper = MouthCropper(load_config() | {"face_detector_fallback": False, "face_hold_seconds": 0})
    cropper.detector = Detector()
    frame = np.zeros((480, 640, 3), np.uint8)
    first, box1 = cropper.crop(frame, timestamp=0.)
    cropper.detector.box = (110, 100, 200, 200)
    _, box2 = cropper.crop(frame, timestamp=.03)
    assert first.shape == image_shape(load_config())
    assert 0 < box2[0] - box1[0] < 10
    cropper.detector.box = (350, 100, 200, 200)
    assert cropper.crop(frame, timestamp=.06) == (None, None)
    assert cropper.face is None
    cropper.detector.box = None
    assert cropper.crop(frame, timestamp=.09) == (None, None)


def test_prepared_sequence_uses_same_frame_tracking_as_live(monkeypatch):
    import lipread.dataset as dataset
    config = load_config()
    frames = [np.tile(np.arange(640, dtype=np.uint8), (480, 1))[..., None].repeat(3, axis=2) for _ in range(61)]
    times = np.arange(61) / 30
    monkeypatch.setattr(dataset, "read_source", lambda record: (frames, times))
    class Detector:
        def __init__(self):
            self.calls = 0
        def detectMultiScale(self, *args, **kwargs):
            self.calls += 1
            return [(100 + self.calls % 5, 100, 200, 200)]
    prepared_cropper = MouthCropper(config)
    prepared_cropper.detector = Detector()
    actual = process_record({}, config, prepared_cropper)
    live_cropper = MouthCropper(config)
    live_cropper.detector = Detector()
    history = [live_cropper.crop(frame, timestamp=float(t))[0] for frame, t in zip(frames, times)]
    np.testing.assert_array_equal(actual, np.stack(history)[sample_indices(times, config)])
    assert prepared_cropper.detector.calls > config['sequence_frames']


def test_foreground_selection_ignores_smaller_background_face():
    cropper = MouthCropper(load_config())
    foreground = [150, 70, 240, 240]
    background = [25, 80, 90, 90]
    np.testing.assert_array_equal(cropper.select_face([background, foreground]), foreground)
    cropper.face = np.array(foreground, dtype=float)
    np.testing.assert_array_equal(cropper.select_face([foreground, background]), foreground)
    assert cropper.select_face([background]) is None


def test_foreground_selection_rejects_ambiguous_initial_people():
    cropper = MouthCropper(load_config())
    assert cropper.select_face([[50, 50, 200, 200], [320, 50, 190, 190]]) is None
    legacy = MouthCropper(load_config() | {'face_selection': 'single'})
    assert legacy.select_face([[150, 70, 240, 240], [25, 80, 90, 90]]) is None


def test_background_faces_are_recorded_without_switching_speaker():
    class Detector:
        def detectMultiScale(self, *args, **kwargs):
            return [[20, 20, 90, 90], [150, 70, 240, 240]]
    cropper = MouthCropper(load_config())
    cropper.detector = Detector()
    crop, _ = cropper.crop(np.zeros((480, 640, 3), np.uint8), timestamp=0)
    assert crop is not None
    assert cropper.background_face_frames == 1
    cropper.reset()
    assert cropper.background_face_frames == 0


def test_brief_detection_loss_uses_current_frame_and_expires():
    class Detector:
        boxes = [[150, 70, 240, 240]]
        def detectMultiScale(self, *args, **kwargs):
            return self.boxes
    cropper = MouthCropper(load_config() | {'face_detector_fallback': False})
    cropper.detector = Detector()
    first, _ = cropper.crop(np.zeros((480, 640, 3), np.uint8), timestamp=0.)
    cropper.detector.boxes = []
    held, _ = cropper.crop(np.full((480, 640, 3), 150, np.uint8), timestamp=.1)
    assert first.mean() == 0 and held.mean() == 150
    assert cropper.held_face_frames == 1
    assert cropper.crop(np.zeros((480, 640, 3), np.uint8), timestamp=.21) == (None, None)


def test_fallback_can_acquire_face_but_blank_first_frame_cannot_be_held():
    class Detector:
        def __init__(self, boxes):self.boxes = boxes
        def detectMultiScale(self, *args, **kwargs):return self.boxes
    cropper = MouthCropper(load_config())
    cropper.detector = Detector([])
    cropper.fallback_detector = Detector([[150, 70, 240, 240]])
    assert cropper.crop(np.zeros((480, 640, 3), np.uint8), timestamp=0.)[0] is not None
    assert cropper.fallback_face_frames == 1
    cropper.reset();cropper.fallback_detector = Detector([])
    assert cropper.crop(np.zeros((480, 640, 3), np.uint8), timestamp=0.) == (None, None)


def test_speaker_attempt_split_holds_whole_clips_and_represents_every_speaker():
    from collections import Counter
    rows = [{'attempt_id': f'{s}-{label}-{i}', 'speaker': s, 'session': 'one', 'label': label}
            for s in ['a', 'b', 'c', 'd'] for label in range(11) for i in range(5)]
    result = split_records(rows, 'speaker-attempt')
    assert Counter(r['split'] for r in result) == {'train': 143, 'validation': 33, 'test': 44}
    assert len({r['attempt_id'] for r in result}) == 220
    for speaker in ['a', 'b', 'c', 'd']:
        assert Counter(r['label'] for r in result if r['speaker'] == speaker and r['split'] == 'test') == dict.fromkeys(range(11), 1)
    assert len({r['speaker'] for r in result if r['split'] == 'train'}) == 4


def test_sequence_normalization_preserves_timing_and_brightness_offset_invariance():
    frames=np.arange(16*8*8,dtype=np.uint16).reshape(16,8,8)%100+50
    frames=frames.astype(np.uint8)
    config={'input_normalization':'sequence_standardize'}
    a=stack_sequence(frames,config);b=stack_sequence(frames+20,config)
    np.testing.assert_allclose(a,b,atol=2e-6)
    assert abs(a.mean())<1e-5 and abs(a.std()-1)<1e-5
    assert stack_sequence(np.zeros_like(frames),config).max()==0
    with pytest.raises(ValueError):stack_sequence(frames,{'input_normalization':'bad'})


def test_resplit_preserves_sources_and_freezes_the_same_assignments(tmp_path):
    from resplit import resplit
    from lipread.common import configuration_hash
    source=tmp_path/'source';(source/'sequences').mkdir(parents=True)
    config=load_config();rows=[]
    for speaker in ['a','b','c','d']:
        for label in ['hello','other']:
            for i in range(5):
                key=f'{speaker}-{label}-{i}';sequence=f'sequences/{key}.npz'
                np.savez_compressed(source/sequence,frames=np.full((16,32,64),i,np.uint8))
                rows.append({'attempt_id':key,'speaker':speaker,'session':'one','label':label,
                             'source_sha256':key,'sequence':sequence})
    manifest={'config':config,'config_sha256':configuration_hash(config),'records':rows,'split_by':'speaker'}
    text=json.dumps(manifest);(source/'manifest.json').write_text(text)
    resplit(source,tmp_path/'unit')
    resplit(source,tmp_path/'normalized',normalization='sequence_standardize')
    unit=json.loads((tmp_path/'unit/manifest.json').read_text())
    normalized=json.loads((tmp_path/'normalized/manifest.json').read_text())
    assert unit['records']==normalized['records']
    assert unit['config_sha256']!=normalized['config_sha256']
    assert (source/'manifest.json').read_text()==text
    assert (source/rows[0]['sequence']).read_bytes()==(tmp_path/'normalized'/rows[0]['sequence']).read_bytes()
    with pytest.raises(ValueError):resplit(source,tmp_path/'unit')
