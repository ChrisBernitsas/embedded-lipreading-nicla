import json
from pathlib import Path
import numpy as np
import pytest
from lipread.common import load_config, sample_indices, stack_sequence


def test_rich_monotonic_sampler_uses_unique_frames_without_stretching():
    config=load_config()|{'sequence_frames':48,'sampling_policy':'monotonic_unique','max_sampling_error_seconds':.045}
    times=np.arange(62)/30;times[11]+=.025;times=np.sort(times)
    chosen=sample_indices(times,config)
    assert len(chosen)==48 and np.all(np.diff(chosen)>0)
    targets=np.arange(48)*2/48
    assert max(abs(times[chosen]-targets))<=.045
    with pytest.raises(ValueError):sample_indices(np.arange(40)/30,config)
    with pytest.raises(ValueError):sample_indices(np.r_[np.arange(10)/30,np.arange(25,62)/30],config)


def test_rich_layout_preserves_temporal_order_and_matches_normalization():
    tf=pytest.importorskip('tensorflow')
    from lipread.research_model import normalize_video,augment_video
    frames=np.arange(48*16*24,dtype=np.uint16).reshape(48,16,24)%200
    frames=frames.astype(np.uint8)
    config={'input_normalization':'sequence_standardize','input_layout':'time_height_width_channel'}
    actual=stack_sequence(frames,config)
    assert actual.shape==(48,16,24,1)
    np.testing.assert_allclose(actual,normalize_video(frames[...,None]).numpy(),atol=2e-6)
    # An identical-frame video remains temporally identical after spatial augmentation.
    static=np.repeat(frames[:1],48,axis=0)[...,None]
    aug=augment_video(static).numpy()
    np.testing.assert_allclose(aug,np.repeat(aug[:1],48,axis=0),atol=1e-6)


def test_research_model_saves_reloads_and_shares_encoder(tmp_path):
    tf=pytest.importorskip('tensorflow')
    from lipread.research_model import build_research_model
    config={'sequence_frames':8,'image_height':32,'image_width':48}
    model=build_research_model(config,11)
    x=np.random.default_rng(1).normal(size=(1,8,32,48,1)).astype(np.float32)
    scores=model(x,training=False).numpy()
    model.save(tmp_path/'model.keras')
    restored=tf.keras.models.load_model(tmp_path/'model.keras',compile=False)
    np.testing.assert_allclose(scores,restored(x,training=False),atol=1e-6)
    assert scores.shape==(1,11) and abs(scores.sum()-1)<1e-5
    assert model.get_layer('frame_encoder').count_params()==restored.get_layer('frame_encoder').count_params()


def test_inference_worker_does_not_queue_stale_camera_windows():
    from threading import Event
    from lipread.async_prediction import PredictionWorker
    started,finish=Event(),Event()
    def predict(x):started.set();assert finish.wait(2);return x
    worker=PredictionWorker(predict)
    try:
        sample=np.array([1.],np.float32)
        assert worker.submit(sample,1) and started.wait(1)
        sample[:]=9
        assert not worker.submit(sample,1)
        assert worker.poll(1) is None
        finish.set();np.testing.assert_array_equal(worker.future.result(timeout=2),[1.])
        assert worker.poll(2) is None  # Face/timing changed while the job ran.
        assert worker.submit(np.array([3.]),2)
        worker.future.result(timeout=2)
        np.testing.assert_array_equal(worker.poll(2),[3.])
    finally:finish.set();worker.close()


def test_legacy_preparation_never_reads_test_images(tmp_path):
    import csv,cv2
    from prepare_legacy import prepare_legacy
    project=tmp_path/'old';splits=project/'data/processed/dataset_splits';splits.mkdir(parents=True)
    for split,name in [('train','one'),('val','two')]:
        directory=project/'data/processed/lips'/name;directory.mkdir(parents=True)
        cv2.imwrite(str(directory/'frame_1.jpg'),np.full((112,112),100,np.uint8))
        with (splits/(split+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['image_path','label']);writer.writeheader()
            writer.writerow({'image_path':name+'/frame_1.jpg','label':'word'})
    # No test frames exist. Reading the test bin would fail.
    (splits/'test.csv').write_text('image_path,label\nmissing/frame_1.jpg,secret\n')
    config=load_config()|{'sequence_frames':48,'image_height':64,'image_width':96}
    prepare_legacy(project,tmp_path/'prepared',config)
    manifest=json.loads((tmp_path/'prepared/manifest.json').read_text())
    assert manifest['test_images_loaded'] is False and manifest['labels']==['word']
    assert len(manifest['records'])==2


def test_research_float_tflite_export_preserves_scores(tmp_path):
    tf=pytest.importorskip('tensorflow')
    from lipread.research_model import build_research_model
    from lipread.modeling import open_tflite,run_tflite
    model=build_research_model({'sequence_frames':8,'image_height':32,'image_width':48},3)
    x=np.random.default_rng(5).normal(size=(8,32,48,1)).astype(np.float32)
    expected=model(x[None],training=False).numpy()[0]
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    path=tmp_path/'model.tflite';path.write_bytes(converter.convert())
    runtime,inputs,outputs=open_tflite(path)
    actual=run_tflite(runtime,inputs,outputs,x)
    np.testing.assert_allclose(expected,actual,atol=1e-4)


def test_activity_alignment_is_label_free_and_leaves_static_clips_unchanged():
    from lipread.common import activity_resample
    frames=np.full((48,64,96),100,np.uint8)
    np.testing.assert_array_equal(activity_resample(frames),frames)
    moving=frames.copy()
    for i in range(12,24):moving[i,28:40,35:60]=150+(i%3)*20
    original=moving.copy();aligned=activity_resample(moving)
    assert aligned.shape==moving.shape and aligned.dtype==np.uint8
    np.testing.assert_array_equal(moving,original)
    # Every aligned image comes from the original clip; no synthesized mouth pixels.
    assert all(any(np.array_equal(frame,source) for source in moving) for frame in aligned)
    cfg={'input_layout':'time_height_width_channel','input_normalization':'sequence_standardize',
         'input_temporal_policy':'visual_activity'}
    expected=stack_sequence(aligned,cfg|{'input_temporal_policy':'full_window'})
    np.testing.assert_allclose(stack_sequence(moving,cfg),expected,atol=1e-6)


def test_regularized_head_initialization_is_exportable_without_validation_labels():
    tf=pytest.importorskip('tensorflow')
    from lipread.research_model import build_research_model,normalize_video
    from train_research import initialize_linear_probe
    model=build_research_model({'sequence_frames':8,'image_height':32,'image_width':48},3)
    frames=np.random.default_rng(10).integers(0,255,(9,8,32,48,1),dtype=np.uint8)
    x=np.stack([normalize_video(v).numpy() for v in frames]);y=np.array([0,1,2,0,1,2])
    train=tf.data.Dataset.from_tensor_slices((x[:6],y)).batch(3)
    validation=tf.data.Dataset.from_tensor_slices((x[6:],np.zeros(3,np.int32))).batch(3)
    result=initialize_linear_probe(model,train,validation,y)
    assert result['fit_split']=='train only'
    assert result['validation_scores'].shape==(3,3)
    np.testing.assert_allclose(result['validation_scores'].sum(axis=1),1,atol=1e-5)
