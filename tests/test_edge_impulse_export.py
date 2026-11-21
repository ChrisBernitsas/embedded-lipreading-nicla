import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from export_edge_impulse import COLUMNS, category_for, create_zip, export_dataset, validate_records, write_attempt
from lipread.landmarks import aligned_landmarks


def mouth_points():
    rng = np.random.default_rng(12)
    points = rng.normal(size=(48, 20, 2)).astype(np.float32) * 2 + [30, 30]
    points[:, 0] = [10, 30]
    points[:, 6] = [50, 30]
    return points


def test_csv_roundtrip_preserves_sequence_order_channels_and_normalization(tmp_path):
    points = mouth_points()
    path = tmp_path / 'hello.a.csv'
    write_attempt(path, points, 2)
    with path.open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['timestamp', *COLUMNS]
    values = np.asarray(rows[1:], dtype=float)
    assert values.shape == (48, 41)
    np.testing.assert_allclose(values[:, 0], np.arange(48) * 1000 / 24, atol=1e-8)
    np.testing.assert_allclose(values[:, 1:].reshape(48, 20, 2), aligned_landmarks(points), atol=1e-8)
    with pytest.raises(FileExistsError):
        write_attempt(path, points, 2)


def test_invalid_landmarks_do_not_create_a_csv(tmp_path):
    points = mouth_points()
    points[0, 0, 0] = np.nan
    path = tmp_path / 'invalid.csv'
    with pytest.raises(ValueError):
        write_attempt(path, points, 2)
    assert not path.exists()


def test_manifest_cannot_silently_duplicate_attempts_or_change_categories():
    record = {'attempt_id': 'a', 'label': 'hello', 'speaker': 'chris',
              'session': 'day1', 'source_sha256': 'abc', 'split': 'train'}
    validate_records({'records': [record], 'labels': ['hello']})
    with pytest.raises(ValueError, match='Duplicate'):
        validate_records({'records': [record, dict(record, split='test')], 'labels': ['hello']})
    with pytest.raises(ValueError, match='Unknown'):
        validate_records({'records': [dict(record, split='random')], 'labels': ['hello']})


def test_zip_has_only_relative_paths_and_preserves_label_file(tmp_path):
    folder = tmp_path / 'bundle'; folder.mkdir()
    (folder / 'info.labels').write_text(json.dumps({'version': 1, 'files': []}))
    archive = tmp_path / 'bundle.zip'
    create_zip(folder, archive)
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ['bundle/info.labels']
    with pytest.raises(ValueError):
        create_zip(folder, archive)


def test_train_test_mode_never_moves_test_attempts_into_training():
    assert category_for('train', 'train-test') == 'training'
    assert category_for('validation', 'train-test') == 'training'
    assert category_for('test', 'train-test') == 'testing'
    assert category_for('validation', 'preserve') == 'validation'
    with pytest.raises(ValueError):
        category_for('train', 'unknown')


@pytest.mark.parametrize('mode,expected', [('train-test', {'training': 2, 'testing': 1}),
                                         ('preserve', {'training': 1, 'validation': 1, 'testing': 1})])
def test_complete_export_from_portable_manifest_preserves_attempts(tmp_path, mode, expected):
    import hashlib
    raw=tmp_path/'raw';raw.mkdir();cache=tmp_path/'cache';cache.mkdir()
    predictor=tmp_path/'predictor.dat';predictor.write_bytes(b'cached-fixture-no-model-loading')
    records=[]
    for i,split in enumerate(['train','validation','test']):
        name=f'a{i}';video=raw/(name+'.mp4');video.write_bytes(f'unique-raw-fixture-{i}'.encode())
        r={'attempt_id':name,'label':'hello','speaker':'chris','session':'day1',
           'split':split,'sequence':name+'.npz','source_sha256':hashlib.sha256(video.read_bytes()).hexdigest()}
        (raw/(name+'.json')).write_text(json.dumps({**r,'video':video.name}))
        np.savez_compressed(cache/r['sequence'],landmarks=mouth_points())
        records.append(r)
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'records':records,'labels':['hello'],
        'config':{'sequence_frames':48,'clip_seconds':2}}))
    (cache/'manifest.json').write_text(json.dumps({'records':records,
        'source_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'predictor_sha256':hashlib.sha256(predictor.read_bytes()).hexdigest()}))
    output=tmp_path/'export'
    assert dict(export_dataset(manifest,raw,output,predictor,cache,mode))==expected
    info=json.loads((output/'info.labels').read_text())
    assert len(info['files'])==3
    test=next(f for f in info['files'] if f['metadata']['attempt_id']=='a2')
    assert test['category']=='testing'
    provenance=json.loads((output/'export-manifest.json').read_text())
    assert [r['split'] for r in provenance['records']]==['train','validation','test']
    assert not provenance['model_training_or_prediction_performed']
