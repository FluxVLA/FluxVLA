# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise the DROID reader with a small on-disk dataset."""
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mmengine import Config
from scipy.spatial.transform import Rotation

from fluxvla.datasets.droid_dataset import (ACTION, EXTERIOR, LANGUAGE,
                                            POSE_ACTION, POSE_STATE, STATE,
                                            WRIST, DroidParquetDataset,
                                            DroidPoseParquetDataset,
                                            pack_droid_pose)

_STATISTICS = {'robolab_droid': {}}
_EPISODES = 'meta/episodes/chunk-000/file-000.parquet'
_TASKS = 'meta/tasks.parquet'


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def droid_bundle(tmp_path):
    root = tmp_path / 'data'
    episodes = root / _EPISODES
    episodes.parent.mkdir(parents=True)
    pq.write_table(
        pa.table({
            'episode_index': [0, 1],
            'dataset_from_index': [0, 3],
            'dataset_to_index': [3, 6],
            'data/chunk_index': [0, 0],
            'data/file_index': [0, 0],
        }), episodes)
    pq.write_table(
        pa.table({
            'task_index': [0],
            'task': ['pick | lift | move'],
        }), root / _TASKS)
    frames = root / 'data/chunk-000/file-000.parquet'
    frames.parent.mkdir(parents=True)
    pq.write_table(
        pa.table({
            'index': list(range(6)),
            'episode_index': [0, 0, 0, 1, 1, 1],
            'frame_index': [0, 1, 2, 0, 1, 2],
            'timestamp': [0., 1 / 15, 2 / 15] * 2,
            'task_index': [0] * 6,
            LANGUAGE[0]: ['pick'] * 6,
            LANGUAGE[1]: ['lift'] * 6,
            LANGUAGE[2]: ['move'] * 6,
            STATE[0]: [[i / 10] * 7 for i in range(6)],
            STATE[1]: [0.] * 6,
            ACTION[0]: [[i / 10] * 7 for i in range(6)],
            ACTION[1]: [0., 0., 1., 0., 0., 1.],
        }),
        frames,
        row_group_size=2)
    info = root / 'meta/info.json'
    info.write_text(
        json.dumps(
            dict(
                codebase_version='v3.0',
                fps=15,
                total_frames=6,
                data_path=('data/chunk-{chunk_index:03d}/'
                           'file-{file_index:03d}.parquet'),
            )),
        encoding='utf-8')
    starts = tmp_path / 'starts/train.npy'
    starts.parent.mkdir()
    np.save(starts, np.asarray([1, 2, 3], dtype=np.uint32))
    manifest = dict(
        horizon=32,
        window_start_idx=0,
        terminal_repeat_and_supervise=True,
        data_root='data',
        inputs_sha256={
            key: _sha256(root / key)
            for key in ('meta/info.json', _EPISODES, _TASKS)
        },
        outputs_sha256={'starts/train.npy': _sha256(starts)},
        counts={'train': {
            'starts': 3
        }},
    )
    return root, manifest


def _open_dataset(root, manifest, **kwargs):
    path = root.parent / 'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    return DroidParquetDataset(
        manifest_path=path,
        manifest_sha256=_sha256(path),
        split='train',
        transforms=[],
        **kwargs)


def test_droid_windows_cross_row_group_and_repeat_episode_tail(droid_bundle):
    dataset = _open_dataset(*droid_bundle)
    assert len(dataset) == 3
    first = dataset.__getitem__(0, _STATISTICS)
    last = dataset.__getitem__(1, _STATISTICS)
    np.testing.assert_allclose(first['actions'][:, 0], [.1] + [.2] * 31)
    np.testing.assert_allclose(last['actions'],
                               np.tile([.2] * 7 + [1.], (32, 1)))
    np.testing.assert_array_equal(first['action_masks'], np.ones(32))
    np.testing.assert_array_equal(last['action_masks'], np.ones(32))
    assert first['lerobot_episode_meta']['dataset_to_index'] == 3


def test_droid_h10_crosses_row_group_and_supervises_nine_terminal_repeats(
        droid_bundle):
    root, manifest = droid_bundle
    manifest['horizon'] = 10
    dataset = _open_dataset(root, manifest, action_window_size=10)
    first = dataset.__getitem__(0, _STATISTICS)
    tail = dataset.__getitem__(1, _STATISTICS)
    np.testing.assert_allclose(first['actions'][:, 0], [.1] + [.2] * 9)
    np.testing.assert_allclose(tail['actions'],
                               np.tile([.2] * 7 + [1.], (10, 1)))
    np.testing.assert_array_equal(tail['action_masks'], np.ones(10))
    assert first['lerobot_episode_meta']['dataset_to_index'] == 3
    assert len(dataset) == manifest['counts']['train']['starts']


@pytest.mark.parametrize('window', [True, 0, -1, 10.5, '10'])
def test_droid_rejects_invalid_explicit_window(droid_bundle, window):
    with pytest.raises((TypeError, ValueError), match='action_window_size'):
        _open_dataset(*droid_bundle, action_window_size=window)


def test_droid_rejects_manifest_and_config_window_mismatch(droid_bundle):
    with pytest.raises(ValueError, match='supervised H10 manifest'):
        _open_dataset(*droid_bundle, action_window_size=10)


def test_droid_camera_and_instruction_choices_are_stable_per_episode(
        droid_bundle):
    dataset = _open_dataset(*droid_bundle)
    dataset.set_sample_epoch(0)
    first = dataset.__getitem__(0, _STATISTICS)
    same_episode = dataset.__getitem__(1, _STATISTICS)
    assert first['lerobot_video_keys'] == same_episode['lerobot_video_keys']
    assert first['task_description'] == same_episode['task_description']
    # For this seed and episode, epochs 0 and 1 choose different pairs.
    dataset.set_sample_epoch(1)
    changed = dataset.__getitem__(0, _STATISTICS)
    assert changed['lerobot_video_keys'] != first['lerobot_video_keys']
    assert changed['task_description'] != first['task_description']
    assert changed['lerobot_video_keys'][0] in EXTERIOR
    assert changed['lerobot_video_keys'][1] == WRIST
    dataset.set_sample_epoch(0)
    repeated = dataset.__getitem__(0, _STATISTICS)
    assert repeated['lerobot_video_keys'] == first['lerobot_video_keys']
    assert repeated['task_description'] == first['task_description']


@pytest.mark.parametrize('relative_path', [
    'starts/train.npy',
    'data/' + _TASKS,
    'data/' + _EPISODES,
])
def test_droid_rejects_tampered_manifest_input(droid_bundle, relative_path):
    root, manifest = droid_bundle
    path = root.parent / relative_path
    path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(ValueError, match='SHA-256 mismatch:.*' + path.name):
        _open_dataset(root, manifest)


def test_droid_rejects_unlisted_episode_metadata(droid_bundle):
    root, manifest = droid_bundle
    unlisted = root / 'meta/episodes/nested/another.parquet'
    unlisted.parent.mkdir()
    unlisted.write_bytes((root / _EPISODES).read_bytes())
    with pytest.raises(
            ValueError, match='Missing SHA-256.*nested/another.parquet'):
        _open_dataset(root, manifest)


@pytest.mark.parametrize('legacy', [False, True])
def test_droid_reads_relocated_data(droid_bundle, legacy):
    root, manifest = droid_bundle
    if legacy:
        manifest['data_root'] = str(root)
        del manifest['inputs_sha256'][_TASKS]
        manifest['inputs_sha256'] = {
            str(root / key): value
            for key, value in manifest['inputs_sha256'].items()
        }
    previous = _open_dataset(root, manifest).__getitem__(0, _STATISTICS)
    moved = root.rename(root.parent / 'moved-droid')
    sample = _open_dataset(
        root, manifest, data_root=moved).__getitem__(0, _STATISTICS)
    assert sample['data_root'] == str(moved)
    assert sample['task_description'] == previous['task_description']
    assert sample['lerobot_video_keys'] == previous['lerobot_video_keys']
    np.testing.assert_array_equal(sample['actions'], previous['actions'])
    np.testing.assert_array_equal(sample['action_masks'],
                                  previous['action_masks'])


def test_droid_legacy_manifest_accepts_symlinked_root(droid_bundle):
    root, manifest = droid_bundle
    link = root.parent / 'mounted-droid'
    try:
        link.symlink_to(root, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f'Directory symlinks unavailable: {exc}')
    manifest['data_root'] = str(link)
    manifest['inputs_sha256'] = {
        str(root / key): value
        for key, value in manifest['inputs_sha256'].items()
    }
    sample = _open_dataset(root, manifest).__getitem__(0, _STATISTICS)
    assert sample['data_root'] == str(root)


def test_droid_new_manifest_requires_selected_task_table_hash(droid_bundle):
    root, manifest = droid_bundle
    del manifest['inputs_sha256'][_TASKS]
    fallback = root / 'meta/tasks.jsonl'
    fallback.write_text(
        '{"task_index": 0, "task": "pick | lift | move"}\n', encoding='utf-8')
    manifest['inputs_sha256']['meta/tasks.jsonl'] = _sha256(fallback)
    with pytest.raises(ValueError, match='Missing SHA-256.*tasks.parquet'):
        _open_dataset(root, manifest)
    (root / _TASKS).unlink()
    sample = _open_dataset(root, manifest).__getitem__(0, _STATISTICS)
    assert sample['task_description'] in ('pick', 'lift', 'move')


def test_droid_legacy_manifest_checks_task_hash_when_listed(droid_bundle):
    root, manifest = droid_bundle
    manifest['data_root'] = str(root)
    manifest['inputs_sha256'] = {
        str(root / key): value
        for key, value in manifest['inputs_sha256'].items()
    }
    path = root / _TASKS
    path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(ValueError, match='SHA-256 mismatch:.*tasks.parquet'):
        _open_dataset(root, manifest)


@pytest.mark.parametrize('statistics', [None, {}])
def test_droid_reports_missing_wrapper_statistics(droid_bundle, statistics):
    dataset = _open_dataset(*droid_bundle)
    with pytest.raises(ValueError, match='dataset_statistics.*robolab_droid'):
        dataset.__getitem__(0, statistics)


def test_droid_config_routes_mount_override_to_both_splits(
        monkeypatch, tmp_path):
    monkeypatch.setenv('FLUXVLA_PI05_DROID_ROOT', str(tmp_path))
    cfg = Config.fromfile(
        'configs/pi05/pi05_paligemma_robolab_droid_full_finetune.py')
    assert cfg.train_dataloader.dataset.datasets.data_root == str(tmp_path)
    assert cfg.val_dataloader.dataset.datasets.data_root == str(tmp_path)


def _pose_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pose_bundle(tmp_path):
    root = tmp_path / 'data'
    meta = root / 'meta'
    episodes = meta / 'episodes/chunk-000/file-000.parquet'
    episodes.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            dict(
                episode_index=[0, 1],
                dataset_from_index=[0, 43],
                dataset_to_index=[43, 86],
                **{
                    'data/chunk_index': [0, 0],
                    'data/file_index': [0, 0]
                })), episodes)
    pq.write_table(
        pa.table(
            dict(task_index=[4, 7], task=[' pick |pick| lift | ', ' | | '])),
        meta / 'tasks.parquet')
    frame = list(range(43)) * 2
    rows = dict(
        index=list(range(86)),
        episode_index=[0] * 43 + [1] * 43,
        frame_index=frame,
        timestamp=[i / 15 for i in frame],
        task_index=[4] * 43 + [7] * 43,
        **{
            LANGUAGE[0]: [' pick '] * 43 + [''] * 43,
            LANGUAGE[1]: ['pick'] * 43 + [' '] * 43,
            LANGUAGE[2]: [' lift '] * 43 + [''] * 43,
        })
    for fields in (STATE, ACTION):
        rows[fields[0]] = [[i / 100] * 7 for i in range(86)]
        rows[fields[1]] = [0.25] * 86
    for fields in (POSE_STATE, POSE_ACTION):
        rows[fields[0]] = [[i / 100, 0.2, 0.3, 0.2, -0.3, 0.4]
                           for i in range(86)]
    table = root / 'data/chunk-000/file-000.parquet'
    table.parent.mkdir(parents=True)
    # One window crosses a row-group; the second episode remains independent.
    pq.write_table(pa.table(rows), table, row_group_size=16)
    layout = 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
    (meta / 'info.json').write_text(
        json.dumps(
            dict(
                codebase_version='v3.0',
                fps=15,
                total_frames=86,
                data_path=layout)))
    starts = tmp_path / 'starts/train.npy'
    starts.parent.mkdir()
    np.save(starts, np.array([0, 3, 43, 46], dtype=np.uint32))
    manifest = dict(
        horizon=40,
        window_start_idx=0,
        terminal_repeat_and_supervise=False,
        data_root=str(root),
        inputs_sha256={
            str(p.relative_to(root)): _pose_sha(p)
            for p in (meta / 'info.json', meta / 'tasks.parquet', episodes)
        },
        outputs_sha256={'starts/train.npy': _pose_sha(starts)},
        counts={'train': {
            'starts': 4
        }})
    return root, manifest


def open_pose(bundle):
    root, manifest = bundle
    path = root.parent / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return DroidPoseParquetDataset(
        manifest_path=str(path),
        manifest_sha256=_pose_sha(path),
        split='train',
        transforms=[])


def test_full_h40_and_last_legal_start_preserve_raw_episode(pose_bundle):
    dataset = open_pose(pose_bundle)
    stats = {'robolab_droid': {}}
    for i, first in enumerate([0, 3, 43, 46]):
        sample = dataset.__getitem__(i, stats)
        assert sample['actions'].shape == (40, 17)
        np.testing.assert_allclose(sample['actions'][:, 0],
                                   np.arange(first, first + 40) / 100)
        np.testing.assert_array_equal(sample['action_masks'], np.ones(40))
        assert sample['lerobot_video_keys'] == [EXTERIOR[0], WRIST]
        assert sample['task_description'] in (['pick', 'lift']
                                              if i < 2 else [''])


@pytest.mark.parametrize('start', [4, 42, 47, 85, 86])
def test_incomplete_or_outside_episode_start_rejected(pose_bundle, start):
    root, manifest = pose_bundle
    path = root.parent / 'starts/train.npy'
    np.save(path, np.array([start], dtype=np.uint32))
    manifest['outputs_sha256']['starts/train.npy'] = _pose_sha(path)
    manifest['counts']['train']['starts'] = 1
    with pytest.raises(ValueError, match='incomplete H40'):
        open_pose(pose_bundle)


def test_nontrivial_euler_pose_agrees_with_quaternion_service():
    from fluxvla.transforms.transform_inputs import ProcessDroidEvalInputs
    xyz = [0.1, 0.2, 0.3]
    euler = [0.2, -0.3, 0.4]
    row = dict(zip(POSE_STATE, [xyz + euler, 0.25, list(range(7))]))
    expected = pack_droid_pose(row, POSE_STATE)
    quat = Rotation.from_euler('xyz', euler).as_quat()
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    actual = ProcessDroidEvalInputs(['exterior', 'wrist'])(
        dict(
            states=np.r_[np.arange(7), .25],
            ee_pos=np.array(xyz),
            ee_quat=quat[[3, 0, 1, 2]],
            exterior=image,
            wrist=image))
    np.testing.assert_allclose(actual['states'], expected, atol=1e-7)


@pytest.mark.parametrize('key,value', [(POSE_STATE[0], [0] * 5),
                                       (POSE_STATE[1], [0, 1]),
                                       (POSE_STATE[1], np.nan),
                                       (POSE_STATE[2], [np.inf] * 7)])
def test_bad_pose_fields_rejected_before_packing(key, value):
    row = dict(zip(POSE_STATE, [[0] * 6, 0.25, [0] * 7]))
    row[key] = value
    with pytest.raises(ValueError):
        pack_droid_pose(row, POSE_STATE)


def test_pose_config_resume_signature_binds_index_and_manifest(
        pose_bundle, monkeypatch):
    import importlib
    from pathlib import Path
    from types import SimpleNamespace

    from mmengine import Config

    from fluxvla.datasets.dataset_wrapper import DistributedRepeatingDataset
    from fluxvla.engines.runners import base_train_runner
    from fluxvla.engines.runners.fsdp_train_runner import FSDPTrainRunner

    importlib.import_module('fluxvla.transforms.modality_state_action')
    pose = open_pose(pose_bundle)
    cfg = Config.fromfile(
        str(
            Path(__file__).parents[2] / 'configs/gr00tn17/'
            'gr00tn17_qwen3vl_2b_robolab_droid_full_finetune.py'))
    options = dict(cfg.train_dataloader.dataset)
    options.pop('type')
    assert isinstance(options['datasets'], dict)
    options['datasets'] = dict(
        options['datasets'],
        manifest_path=str(pose_bundle[0].parent / 'manifest.json'),
        manifest_sha256=pose.manifest_sha256,
        transforms=[])
    dataset = DistributedRepeatingDataset(**options)
    runner = object.__new__(FSDPTrainRunner)
    runner.per_device_batch_size = 1
    runner.grad_accumulation_steps = 1
    runner.per_device_num_workers = 0
    runner.dataset_sharding_strategy = 'round_robin'
    runner.steps_per_epoch = 4
    runner.resume_data_progress = True
    runner.metric = SimpleNamespace(global_step=0)
    monkeypatch.setattr(base_train_runner.overwatch, 'world_size', lambda: 1)
    signature = runner._data_progress_signature(dataset)
    assert signature['sample_indices_sha256'] == pose.sample_indices_sha256
    assert signature['manifest_sha256'] == pose.manifest_sha256
    for field in ('sample_indices_sha256', 'manifest_sha256'):
        original = getattr(dataset.dataset, field)
        setattr(dataset.dataset, field, 'changed-digest')
        runner._pending_data_progress = dict(
            signature, version=1, epoch=0, epoch_step=0)
        with pytest.raises(ValueError, match=field):
            runner._apply_data_progress(dataset)
        setattr(dataset.dataset, field, original)


def test_language_columns_preserve_embedded_separator(droid_bundle):
    root, manifest = droid_bundle
    frames = root / 'data/chunk-000/file-000.parquet'
    rows = pq.read_table(frames).to_pydict()
    for key in LANGUAGE:
        rows[key] = ['pick | lift'] * 6
    pq.write_table(pa.table(rows), frames, row_group_size=2)
    sample = _open_dataset(root, manifest).__getitem__(0, _STATISTICS)
    assert sample['task_description'] == 'pick | lift'
    assert sample['lerobot_video_keys'][0].startswith('observation.images.')


@pytest.mark.parametrize('missing', [STATE[0], LANGUAGE[1]])
def test_rejects_incomplete_or_incompatible_schema(droid_bundle, missing):
    root, manifest = droid_bundle
    frames = root / 'data/chunk-000/file-000.parquet'
    rows = pq.read_table(frames).to_pydict()
    removed = rows.pop(missing)
    if missing == STATE[0]:
        rows['observation.state.joint_positions'] = removed
    pq.write_table(pa.table(rows), frames, row_group_size=2)
    with pytest.raises(ValueError, match='DROID shard lacks columns'):
        _open_dataset(root, manifest)


def test_pose_instructions_do_not_use_task_table(pose_bundle):
    root, manifest = pose_bundle
    tasks = root / _TASKS
    pq.write_table(
        pa.table(
            dict(task_index=[4, 7], task=['unrelated task', 'another task'])),
        tasks)
    manifest['inputs_sha256'][_TASKS] = _sha256(tasks)
    dataset = open_pose((root, manifest))
    assert dataset.__getitem__(
        0, _STATISTICS)['task_description'] in ['pick', 'lift']
    assert dataset.__getitem__(2, _STATISTICS)['task_description'] == ''
