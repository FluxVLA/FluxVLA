# Copyright 2026 Limx Dynamics
"""Payload compatibility and failure-safe latest publication."""

import json
import random
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, StateDictType

from fluxvla.engines.runners import base_train_runner, fsdp_train_runner
from fluxvla.engines.runners.fsdp_train_runner import FSDPTrainRunner
from fluxvla.engines.utils import streaming_checkpoint as storage


def _checkpoint(step):
    weights = {'weight': torch.arange(16, dtype=torch.float32)}
    return {
        'model': weights,
        'train_model': {
            'weight': weights['weight'] + 0.5
        },
        'global_step': step,
        'epoch': 4,
        'ema_decay': 0.99,
        'optimizer_state_dict': {
            'state': {}
        },
        'scheduler_state_dict': {
            'last_epoch': step
        },
        'data_progress': {
            'version': 1,
            'epoch': 4,
            'epoch_step': 1
        },
    }


def _save(root, step):
    checkpoint = _checkpoint(step)
    storage.save_streaming_checkpoint(checkpoint, checkpoint['model'],
                                      root / f'step-{step}.pt')
    return root / 'latest-checkpoint.json'


@pytest.mark.parametrize('dtype', [
    torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64,
    torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool,
    torch.complex64
])
def test_streamed_payload_loads_with_native_safetensors(tmp_path, dtype):
    tensors = {
        'matrix': torch.arange(12).reshape(3, 4).to(dtype),
        'scalar': torch.tensor(1).to(dtype),
        'empty': torch.empty((0, 3), dtype=dtype),
    }
    path = tmp_path / 'model.safetensors'
    info = storage.write_safetensors_streaming(tensors, path)
    loaded = load_file(path)
    assert info['sha256'] == storage._sha256(path)
    for key, expected in tensors.items():
        assert loaded[key].dtype == expected.dtype
        assert loaded[key].shape == expected.shape
        assert torch.equal(loaded[key], expected)


def test_streaming_uses_bounded_zero_copy_payload_views(tmp_path, monkeypatch):
    tensor = torch.zeros(storage.CHUNK_BYTES * 3, dtype=torch.uint8)
    original = storage._write_all
    observed = []

    def record(stream, data, digest):
        if isinstance(data, memoryview):
            assert data.obj.ctypes.data == tensor.data_ptr()
        original(stream, data, digest)

    class Writer:

        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            observed.append(len(data))
            return self.stream.write(data)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

    path_type = type(tmp_path)
    original_open = path_type.open

    def wrapped_open(path, mode='r', *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        return Writer(stream) if mode == 'xb' else stream

    monkeypatch.setattr(storage, '_write_all', record)
    monkeypatch.setattr(path_type, 'open', wrapped_open)
    storage.write_safetensors_streaming({'weight': tensor},
                                        tmp_path / 'model.safetensors')
    assert max(observed) <= storage.CHUNK_BYTES
    assert len(observed) >= 5


@pytest.mark.parametrize('invalid', ['shared', 'sparse', 'noncontiguous'])
def test_invalid_tensors_fail_before_publication(tmp_path, invalid):
    tensor = torch.ones(2, 3)
    tensors = {
        'shared': {
            'a': tensor,
            'b': tensor
        },
        'sparse': {
            'a': tensor.to_sparse()
        },
        'noncontiguous': {
            'a': tensor.t()
        },
    }[invalid]
    with pytest.raises((ValueError, RuntimeError)):
        storage.save_streaming_checkpoint(
            _checkpoint(17), tensors, tmp_path / 'step-17.pt')
    assert not list(tmp_path.iterdir())


def test_latest_replacement_roundtrips_full_training_state(tmp_path):
    latest = _save(tmp_path, 17)
    first = latest.read_bytes()
    _save(tmp_path, 32)
    assert latest.read_bytes() != first
    loaded = torch.load(
        storage.resolve_streaming_checkpoint(latest),
        map_location='cpu',
        weights_only=True)
    assert loaded['global_step'] == 32
    assert loaded['data_progress']['epoch_step'] == 1
    assert loaded['ema_decay'] == 0.99
    assert torch.equal(loaded['train_model']['weight'],
                       loaded['model']['weight'] + 0.5)
    assert not (tmp_path / 'latest-checkpoint.pt').exists()


@pytest.mark.parametrize(
    'phase', ['torch', 'safetensors', 'rename-1', 'rename-2', 'rename-3'])
def test_failed_save_keeps_old_latest(tmp_path, phase, monkeypatch):
    latest = _save(tmp_path, 17)
    old = latest.read_bytes()

    def failed(*args, **kwargs):
        raise OSError('injected storage failure')

    if phase == 'torch':
        monkeypatch.setattr(storage.torch, 'save', failed)
    elif phase == 'safetensors':
        monkeypatch.setattr(storage, 'write_safetensors_streaming', failed)
    else:
        real_replace = storage.os.replace
        calls = []

        def replace(src, dst):
            calls.append((src, dst))
            if len(calls) == int(phase[-1]):
                failed()
            real_replace(src, dst)

        monkeypatch.setattr(storage.os, 'replace', replace)
    with pytest.raises(OSError, match='injected'):
        _save(tmp_path, 32)
    assert latest.read_bytes() == old
    assert storage.resolve_streaming_checkpoint(latest).endswith('step-17.pt')


@pytest.mark.parametrize('key', ['checkpoint', 'safetensors'])
def test_corrupt_payload_cannot_resume(tmp_path, key):
    latest = _save(tmp_path, 17)
    target = tmp_path / json.loads(latest.read_text())[key]['path']
    with target.open('rb+') as stream:
        stream.write(b'broken')
    with pytest.raises(OSError, match='integrity'):
        storage.resolve_streaming_checkpoint(latest)


@pytest.mark.parametrize('name', ['../other.pt', '/other.pt', 'a\\other.pt'])
def test_reference_rejects_nonlocal_paths(tmp_path, name):
    latest = _save(tmp_path, 17)
    manifest = json.loads(latest.read_text())
    manifest['checkpoint']['path'] = name
    latest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='basenames'):
        storage.resolve_streaming_checkpoint(latest)


def test_duplicate_filename_does_not_replace_a_checkpoint(tmp_path):
    latest = _save(tmp_path, 17)
    original = latest.read_bytes()
    with pytest.raises(FileExistsError):
        _save(tmp_path, 17)
    assert latest.read_bytes() == original


def test_requires_grad_tensor_is_exported_without_copy(tmp_path):
    tensor = torch.arange(8, dtype=torch.float32, requires_grad=True)
    path = tmp_path / 'model.safetensors'
    storage.write_safetensors_streaming({'weight': tensor}, path)
    assert torch.equal(load_file(path)['weight'], tensor)


def test_short_write_is_an_error():

    class Writer:

        def write(self, data):
            return len(data) - 1

    import hashlib
    with pytest.raises(OSError, match='Short'):
        storage._write_all(Writer(), b'bytes', hashlib.sha256())


def test_failed_hash_readback_does_not_publish(tmp_path, monkeypatch):
    latest = _save(tmp_path, 17)
    original = latest.read_bytes()
    real_hash = storage._sha256

    def mismatch(path):
        if '.safetensors.' in str(path):
            return '0' * 64
        return real_hash(path)

    monkeypatch.setattr(storage, '_sha256', mismatch)
    with pytest.raises(OSError, match='readback'):
        _save(tmp_path, 32)
    assert latest.read_bytes() == original


def test_empty_export_is_not_published(tmp_path):
    with pytest.raises(ValueError, match='exported weights'):
        storage.save_streaming_checkpoint(
            _checkpoint(17), {}, tmp_path / 'step-17.pt')
    assert not list(tmp_path.iterdir())


def test_streaming_resume_uses_existing_strict_restore(tmp_path):
    latest = _save(tmp_path, 17)
    runner = object.__new__(FSDPTrainRunner)
    runner.resume_from = str(latest)
    runner.checkpoint_storage = 'streaming'
    runner.strict_training_state = True
    runner.metric = SimpleNamespace(global_step=0)
    runner.current_epoch = 0
    runner.optimizer = mock.Mock()
    runner.lr_scheduler = mock.Mock()
    runner.ema_decay = 0.99
    runner._load_model_state = mock.Mock()
    runner._initialize_ema_parameters = mock.Mock()
    runner._load_optimizer_state = mock.Mock(return_value=True)
    with mock.patch.object(
            base_train_runner.overwatch, 'is_rank_zero',
            return_value=False), mock.patch.object(base_train_runner.dist,
                                                   'barrier'):
        runner.resume()
    assert runner.metric.global_step == 17
    assert runner._load_model_state.call_count == 2
    runner._initialize_ema_parameters.assert_called_once()
    runner._load_optimizer_state.assert_called_once_with({'state': {}})


def test_storage_default_and_validation():
    with mock.patch.object(
            base_train_runner.BaseTrainRunner, '__init__',
            return_value=None), mock.patch.object(
                fsdp_train_runner.overwatch,
                'local_rank',
                return_value=0,
                create=True):
        runner = FSDPTrainRunner(
            cfg={}, max_grad_norm=1, collator={}, sampler='default', metric={})
        assert runner.checkpoint_storage == 'native'
        with pytest.raises(ValueError, match='checkpoint_storage'):
            FSDPTrainRunner(
                cfg={},
                max_grad_norm=1,
                collator={},
                sampler='default',
                metric={},
                checkpoint_storage='invalid')


@pytest.mark.parametrize('storage_mode', ['native', 'streaming'])
def test_training_returns_a_loadable_checkpoint_path(tmp_path, storage_mode):
    directory = tmp_path / 'checkpoints'
    directory.mkdir()
    runner = object.__new__(FSDPTrainRunner)
    runner.metric = SimpleNamespace(run_dir=tmp_path)
    runner.checkpoint_storage = storage_mode
    if storage_mode == 'native':
        expected = directory / 'latest-checkpoint.pt'
        torch.save(_checkpoint(17), expected)
    else:
        _save(directory, 17)
        expected = directory / 'step-17.pt'
    returned = runner._get_checkpoint_path()
    assert returned == str(expected)
    assert torch.load(returned, weights_only=True)['global_step'] == 17
    if storage_mode == 'streaming':
        assert load_file(str(expected.with_suffix('.safetensors')))
        assert not (directory / 'latest-checkpoint.pt').exists()


def _metadata_runner(storage_mode):
    runner = object.__new__(FSDPTrainRunner)
    if storage_mode is not None:
        runner.checkpoint_storage = storage_mode
    runner.vla = SimpleNamespace(
        _fsdp_wrapped_module=SimpleNamespace(
            llm_backbone=SimpleNamespace(config=mock.Mock()),
            vlm_backbone=SimpleNamespace(config=mock.Mock())))
    runner.tokenizer = mock.Mock()
    return runner


@pytest.mark.parametrize('storage_mode', [None, 'native', 'streaming'])
@pytest.mark.parametrize('rank_zero', [False, True])
def test_checkpoint_metadata_writer_ownership(tmp_path, storage_mode,
                                              rank_zero):
    runner = _metadata_runner(storage_mode)
    model = runner.vla._fsdp_wrapped_module
    with mock.patch.object(
            fsdp_train_runner.overwatch, 'is_rank_zero',
            return_value=rank_zero), mock.patch.object(
                fsdp_train_runner.dist, 'broadcast_object_list') as broadcast:
        runner._save_checkpoint_metadata(tmp_path)
    should_write = storage_mode != 'streaming' or rank_zero
    for name in ('llm_backbone', 'vlm_backbone'):
        writer = getattr(model, name).config.to_json_file
        if should_write:
            writer.assert_called_once_with(
                str(tmp_path / f'{name}_config.json'))
        else:
            writer.assert_not_called()
    if should_write:
        runner.tokenizer.save_pretrained.assert_called_once_with(
            str(tmp_path / 'tokenizer'))
    else:
        runner.tokenizer.save_pretrained.assert_not_called()
    if storage_mode == 'streaming':
        broadcast.assert_called_once_with([None], src=0)
    else:
        broadcast.assert_not_called()


@pytest.mark.parametrize('component',
                         ['llm_backbone', 'vlm_backbone', 'tokenizer'])
@pytest.mark.parametrize('storage_mode', ['native', 'streaming'])
def test_metadata_errors_are_explicit(tmp_path, component, storage_mode):
    runner = _metadata_runner(storage_mode)
    model = runner.vla._fsdp_wrapped_module
    writer = (
        runner.tokenizer.save_pretrained if component == 'tokenizer' else
        getattr(model, component).config.to_json_file)
    failure = OSError(22, f'{component} write failed')
    writer.side_effect = failure
    expected = RuntimeError if storage_mode == 'streaming' else OSError
    with mock.patch.object(
            fsdp_train_runner.overwatch,
            'is_rank_zero', return_value=True), mock.patch.object(
                fsdp_train_runner.dist, 'broadcast_object_list') as broadcast:
        with pytest.raises(expected, match=component) as captured:
            runner._save_checkpoint_metadata(tmp_path)
    if storage_mode == 'streaming':
        assert captured.value.__cause__ is failure
        assert broadcast.call_args.args[0] == [f'OSError: {failure}']
    else:
        assert captured.value is failure
        broadcast.assert_not_called()


def test_streaming_metadata_failure_reaches_nonwriter(tmp_path):
    runner = _metadata_runner('streaming')

    def receive_error(status, src):
        assert src == 0
        status[0] = 'OSError: rank-zero metadata failure'

    with mock.patch.object(
            fsdp_train_runner.overwatch, 'is_rank_zero',
            return_value=False), mock.patch.object(
                fsdp_train_runner.dist,
                'broadcast_object_list',
                side_effect=receive_error):
        with pytest.raises(RuntimeError, match='rank-zero metadata failure'):
            runner._save_checkpoint_metadata(tmp_path)
    model = runner.vla._fsdp_wrapped_module
    model.llm_backbone.config.to_json_file.assert_not_called()
    model.vlm_backbone.config.to_json_file.assert_not_called()
    runner.tokenizer.save_pretrained.assert_not_called()


def test_streaming_metadata_without_optional_components(tmp_path):
    runner = _metadata_runner('streaming')
    runner.vla._fsdp_wrapped_module = SimpleNamespace()
    runner.tokenizer = None
    with mock.patch.object(
            fsdp_train_runner.overwatch,
            'is_rank_zero', return_value=True), mock.patch.object(
                fsdp_train_runner.dist, 'broadcast_object_list') as broadcast:
        runner._save_checkpoint_metadata(tmp_path)
    broadcast.assert_called_once_with([None], src=0)


def test_real_cpu_fsdp_streaming_save_includes_ema(tmp_path):
    dist.init_process_group(
        'gloo',
        init_method=f'file://{tmp_path}/rendezvous',
        rank=0,
        world_size=1)
    runner = None
    try:
        model = FSDP(
            torch.nn.Linear(4, 2),
            device_id=torch.device('cpu'),
            use_orig_params=True,
            sharding_strategy=ShardingStrategy.NO_SHARD)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(1, 4)).sum().backward()
        optimizer.step()
        runner = object.__new__(FSDPTrainRunner)
        runner.vla = model
        runner.optimizer = optimizer
        runner.lr_scheduler = None
        runner.tokenizer = None
        runner.change_key_name = False
        runner.fsdp_state_dict_type = StateDictType.FULL_STATE_DICT
        runner.fsdp_save_policy = FullStateDictConfig(
            offload_to_cpu=True, rank0_only=True)
        runner.max_keep_ckpts = 2
        runner.checkpoint_storage = 'streaming'
        runner.checkpoint_training_rng = True
        runner.ema_decay = 0.99
        runner._ema_params = {
            name: parameter.detach().clone() + 0.5
            for name, parameter in model.named_parameters()
        }
        with mock.patch.object(
                fsdp_train_runner.overwatch, 'is_rank_zero',
                return_value=True):
            runner.save_checkpoint(
                tmp_path, global_step=17, epoch=4, train_loss=1.0)
        expected = random.random(), np.random.random(), torch.rand(4)
        latest = tmp_path / 'checkpoints' / 'latest-checkpoint.json'
        pt = storage.resolve_streaming_checkpoint(latest)
        checkpoint = torch.load(pt, map_location='cpu', weights_only=True)
        exported = load_file(str(pt).replace('.pt', '.safetensors'))
        assert checkpoint['global_step'] == 17
        assert checkpoint['ema_decay'] == 0.99
        for key, tensor in exported.items():
            assert torch.equal(tensor, checkpoint['model'][key])
            assert torch.equal(tensor, checkpoint['train_model'][key] + 0.5)
        # JSON -> verified .pt -> strict restore must recover the next draw.
        runner.resume_from = str(latest)
        runner.strict_training_state = True
        runner.metric = SimpleNamespace(global_step=0)
        runner._ema_params = None
        random.random()
        np.random.random()
        torch.rand(4)
        runner.resume()
        assert runner.metric.global_step == 17
        assert (random.random(), np.random.random()) == expected[:2]
        assert torch.equal(torch.rand(4), expected[2])
    finally:
        if runner is not None:
            runner._ema_params = None
        dist.destroy_process_group()


@pytest.mark.parametrize('max_steps, saved', [(7, [5, 7]), (10, [5, 10])])
def test_step_training_saves_the_final_update_once(tmp_path, max_steps, saved):

    class Metric:
        global_step = 0
        run_dir = tmp_path

        def commit(self, **values):
            self.global_step = values['global_step']

        def push(self):
            return ''

        def get_status(self):
            return ''

    dist.init_process_group(
        'gloo',
        init_method=f'file://{tmp_path}/rendezvous',
        rank=0,
        world_size=1)
    try:
        runner = object.__new__(FSDPTrainRunner)
        runner.vla = FSDP(
            torch.nn.Linear(2, 2),
            sharding_strategy=ShardingStrategy.NO_SHARD,
            device_id=torch.device('cpu'),
            use_orig_params=True)
        runner.ema_decay = 0.99
        runner._ema_params = {
            name: parameter.detach().clone()
            for name, parameter in runner.vla.named_parameters()
        }
        runner.metric = Metric()
        runner.max_steps = max_steps
        runner.steps_per_epoch = 50
        runner.current_epoch = 0
        runner.checkpoint_storage = 'streaming'
        runner._mixed_training = None
        runner._loss_accumulator = []
        runner.evaluator = None
        runner.save_iter_interval = 5
        runner.max_keep_ckpts = 3
        runner.optimizer = None
        runner.lr_scheduler = None
        runner.tokenizer = None
        runner.change_key_name = False
        runner.fsdp_state_dict_type = StateDictType.FULL_STATE_DICT
        runner.fsdp_save_policy = FullStateDictConfig(
            offload_to_cpu=True, rank0_only=True)
        runner._run_accumulated_training_step = lambda *args: (0.25, None)
        runner._get_log_lr = lambda: 0.0
        runner.save_checkpoint = mock.Mock(wraps=runner.save_checkpoint)
        with mock.patch.object(
                fsdp_train_runner.overwatch, 'is_rank_zero',
                return_value=True):
            latest = runner._run_step_based(None, None, None)
        steps = [
            call.args[1] for call in runner.save_checkpoint.call_args_list
        ]
        assert steps == saved
        manifest = tmp_path / 'checkpoints' / 'latest-checkpoint.json'
        assert latest == storage.resolve_streaming_checkpoint(manifest)
        payload = torch.load(latest, map_location='cpu', weights_only=True)
        assert payload['global_step'] == max_steps
        assert 'train_model' in payload
        pairs = sorted((tmp_path / 'checkpoints').glob('step-*.safetensors'))
        assert [int(f.name.split('-')[1]) for f in pairs] == saved
    finally:
        dist.destroy_process_group()


def test_resume_rejects_a_different_index_of_the_same_length():

    class Dataset:

        def __len__(self):
            return 12

        def set_resume_position(self, *args):
            pass

    runner = object.__new__(FSDPTrainRunner)
    runner.resume_data_progress = True
    runner.expected_global_batch_size = 2
    runner.per_device_batch_size = 2
    runner.per_device_num_workers = 1
    runner.grad_accumulation_steps = 1
    runner.dataset_sharding_strategy = 'round_robin'
    runner.steps_per_epoch = 6
    runner.current_epoch = 0
    runner._epoch_step_count = 3
    runner.metric = SimpleNamespace(global_step=3)
    dataset = Dataset()
    dataset.dataset = SimpleNamespace(sample_indices_sha256='a' * 64)
    runner._train_dataset = dataset
    with mock.patch.object(
            base_train_runner.overwatch, 'world_size', return_value=1):
        progress = runner._data_progress_state()
        assert progress['sample_indices_sha256'] == 'a' * 64
        runner._pending_data_progress = progress
        runner._apply_data_progress(dataset)
        runner._pending_data_progress = progress
        dataset.dataset.sample_indices_sha256 = 'b' * 64
        with pytest.raises(ValueError, match='sample_indices_sha256'):
            runner._apply_data_progress(dataset)
