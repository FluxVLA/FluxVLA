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
"""Evaluation runtime assembly, lazy loading and resume compatibility."""

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mmengine import Config
from safetensors.torch import save_file

import fluxvla.engines as engines
from fluxvla.engines import evaluation_runtime
from fluxvla.engines.runners import (base_eval_runner, libero_eval_runner,
                                     robocasa_eval_runner,
                                     robotwin_eval_runner)
from fluxvla.engines.runners.base_eval_runner import BaseEvalRunner
from fluxvla.policies.runtime import (predictor_fingerprint,
                                      resolve_policy_options)

BACKENDS = {
    'libero': libero_eval_runner.LiberoEvalRunner,
    'robocasa': robocasa_eval_runner.RobocasaEvalRunner,
}


class TinyVLA(torch.nn.Module):

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, dtype=dtype))

    def predict_action(self, **inputs):
        return torch.zeros(1, 2, 7)


def make_runner(backend, cfg, *, direct=True, **overrides):
    args = dict(
        cfg=cfg,
        seed=7,
        ckpt_path=None,
        model_family='fake',
        dataset=dict(type='Dataset'),
        denormalize_action=dict(type='Denormalizer'),
        model_build_device='cpu',
        requires_dataset_stats=False,
        enable_mixed_precision_training=False)
    task_args = {
        'libero': dict(task_suite_name='libero_10'),
        'robocasa': dict(task_list=['FakeTask'], action_keys={'arm': [0, 7]}),
    }
    args.update(task_args[backend])
    args.update(overrides)
    if direct:
        return BACKENDS[backend](**args)
    return engines.build_runner_from_cfg(dict(type=BACKENDS[backend], **args))


@pytest.fixture
def component_builders(monkeypatch):
    events = []

    def model(cfg):
        events.append('model')
        return TinyVLA(cfg.get('torch_dtype', torch.float32))

    model_builder = Mock(side_effect=model)
    dataset_builder = Mock(return_value=lambda obs: (dict(), None))
    denormalizer_builder = Mock(
        side_effect=lambda cfg: lambda data: np.asarray(data['action']))
    monkeypatch.setattr(engines, 'build_vla_from_cfg', model_builder)
    monkeypatch.setattr(engines, 'build_dataset_from_cfg', dataset_builder)
    monkeypatch.setattr(engines, 'build_transform_from_cfg',
                        denormalizer_builder)
    monkeypatch.setattr(
        base_eval_runner.overwatch, 'local_rank', lambda: 0, raising=False)
    monkeypatch.setattr(
        base_eval_runner.overwatch, 'distributed_state', None, raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    return events, model_builder, dataset_builder, denormalizer_builder


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_construct_prepare_load_assemble_and_repeat_lifecycle(
        monkeypatch, component_builders, backend, direct, enabled):
    events, model, dataset, denormalize = component_builders
    module = {
        'libero': libero_eval_runner,
        'robocasa': robocasa_eval_runner
    }[backend]
    monkeypatch.setattr(module, 'set_seed_everywhere',
                        lambda _: events.append('seed'))
    # Simulate rank selection without ever using a real CUDA device.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device',
                        lambda _: events.append('device'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'ipc_collect', lambda: None)
    original_assemble = evaluation_runtime.build_action_predictor

    def assemble(io, **options):
        events.append('policy')
        return original_assemble(io, **options)

    monkeypatch.setattr(evaluation_runtime, 'build_action_predictor', assemble)
    policy = dict(type='VLAPolicy') if enabled else None
    cfg = Config(dict(model=dict(type='Tiny'), policy=dict(type='VLAPolicy')))
    overrides = {}
    if direct:
        cfg.eval = dict(policy=policy)
    else:
        overrides['policy'] = policy
    runner = make_runner(backend, cfg, direct=direct, **overrides)
    saved_dataset = copy.deepcopy(runner.dataset_cfg)
    saved_denormalize = copy.deepcopy(runner.denormalize_action_cfg)
    assert runner.predictor is runner.vla is runner.dataset is None
    assert not events
    model.assert_not_called()
    dataset.assert_not_called()
    denormalize.assert_not_called()

    runner.run_setup()
    assert events == ['device', 'model', 'policy', 'seed']
    first = runner.require_predictor()
    assert first.fingerprint == predictor_fingerprint(
        dict(policy=policy, observation_adapter=None))
    runner.run_setup()
    assert runner.require_predictor() is first
    model.assert_called_once()
    dataset.assert_called_once()
    denormalize.assert_called_once()
    assert runner.dataset_cfg == saved_dataset
    assert runner.denormalize_action_cfg == saved_denormalize

    runner.cleanup()
    assert runner.predictor is runner.vla is runner.dataset is None
    assert not runner._eval_setup_done
    assert runner.require_predictor() is not first
    assert events == ['device', 'model', 'policy', 'seed'] * 2
    assert model.call_count == 2
    runner.cleanup()


@pytest.mark.parametrize('backend', BACKENDS)
def test_setup_retains_checkpoint_stats_and_construction_dtype(
        tmp_path, component_builders, backend):
    _, model, dataset, denormalize = component_builders
    checkpoint = tmp_path / 'checkpoints/step-1.safetensors'
    checkpoint.parent.mkdir()
    save_file({'weight': torch.tensor([2., 3.])}, str(checkpoint))
    stats = {'custom': dict(mean=[1., 2.])}
    stats_path = tmp_path / 'dataset_statistics.json'
    stats_path.write_text(json.dumps(stats))
    cfg = Config(dict(model=dict(type='Tiny', torch_dtype='bf16')))
    runner = make_runner(
        backend,
        cfg,
        ckpt_path=str(checkpoint),
        requires_dataset_stats=True,
        model_build_dtype='fp32')
    model.assert_not_called()
    runner.run_setup()
    torch.testing.assert_close(runner.vla.weight,
                               torch.tensor([2., 3.], dtype=torch.float32))
    assert runner.vla.norm_stats == stats
    assert model.call_args.args[0]['torch_dtype'] == torch.float32
    assert cfg.model.torch_dtype == 'bf16'
    assert dataset.call_args.args[0]['norm_stats'] == str(stats_path)
    assert denormalize.call_args.args[0]['norm_stats'] == str(stats_path)


def test_robocasa_setup_keeps_source_name_mapping_and_group_statistics(
        tmp_path, component_builders):
    _, _, dataset, denormalize = component_builders
    checkpoint = tmp_path / 'checkpoints/step-1.safetensors'
    checkpoint.parent.mkdir()
    save_file({'source.weight': torch.tensor([4., 5.])}, str(checkpoint))
    groups = {
        'a': {
            'custom': dict(mean=[1.])
        },
        'b': {
            'custom': dict(mean=[2.])
        }
    }
    for name, stats in groups.items():
        (tmp_path / f'dataset_statistics_{name}.json').write_text(
            json.dumps(stats))
    cfg = Config(
        dict(
            model=dict(type='Tiny', name_mapping={'weight': 'source.weight'})))
    runner = make_runner(
        'robocasa',
        cfg,
        ckpt_path=str(checkpoint),
        task_list=['TaskB', 'TaskA'],
        unnorm_key='custom',
        grouped_norm_stats=True,
        norm_stats_group_names=['b', 'a'])
    runner.run_setup()
    torch.testing.assert_close(runner.vla.weight, torch.tensor([4., 5.]))
    assert runner.vla.norm_stats == groups['b']
    assert runner._stats_full_by_group == groups
    assert denormalize.call_count == 2
    assert dataset.call_args.args[0]['norm_stats'].endswith(
        'dataset_statistics_b.json')
    assert runner.predictor.io.group_stats == groups


@pytest.mark.parametrize('backend', BACKENDS)
def test_failed_setup_clears_partial_components_and_allows_retry(
        tmp_path, component_builders, backend):
    _, model, _, _ = component_builders
    path = tmp_path / 'stats.json'
    runner = make_runner(
        backend,
        Config(dict(model=dict(type='Tiny'))),
        norm_stats_path=str(path))
    model.assert_not_called()
    with pytest.raises(AssertionError, match='not found'):
        runner.run_setup()
    assert runner.predictor is runner.vla is runner.dataset is None
    assert not runner._eval_setup_done
    path.write_text('{}')
    assert runner.require_predictor() is not None
    assert runner._eval_setup_done
    assert model.call_count == 2


def test_new_backend_uses_factory_without_changing_common_entrypoints(
        monkeypatch):
    predictor = Mock()
    build = Mock(return_value=predictor)
    monkeypatch.setitem(evaluation_runtime.EVAL_RUNTIME_FACTORIES,
                        'future-backend', build)
    options = dict(policy=None, observation_adapter=None)
    factory = evaluation_runtime.EvaluationRuntimeFactory(options)
    runner = BaseEvalRunner(runtime_factory=factory)
    runner.inference_backend = 'future-backend'
    build.assert_not_called()
    assert runner.require_predictor() is predictor
    runner.run_setup()
    build.assert_called_once_with(runner, options)


@pytest.mark.parametrize('backend', BACKENDS)
def test_model_initialization_does_not_shift_legacy_action_sampling_rng(
        monkeypatch, component_builders, backend):

    def build(cfg):
        torch.randn(17)
        return TinyVLA()

    monkeypatch.setattr(engines, 'build_vla_from_cfg', build)
    runner = make_runner(backend, Config(dict(model=dict(type='Tiny'))))
    runner.run_setup()
    expected = torch.rand(4, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(torch.rand(4), expected)


def robotwin_worker(tmp_path, monkeypatch, factory):
    runner = object.__new__(robotwin_eval_runner.RobotwinEvalRunner)
    BaseEvalRunner.__init__(runner, runtime_factory=factory)
    runner.seed, runner.device_id = 7, 1
    runner.rank, runner.world_size = 1, 2
    runner.run_dir = str(tmp_path / 'eval_runs')
    runner.ckpt_path = str(tmp_path / 'checkpoint.pt')
    (tmp_path / 'checkpoint.pt').touch()
    runner.robotwin_root = tmp_path / 'RoboTwin'
    script = runner.robotwin_root / 'script/eval_policy.py'
    script.parent.mkdir(parents=True)
    script.touch()
    runner.task_suite_name = 'clean'
    runner.task_list = runner.local_task_list = ['stack_blocks']
    runner.eval_chunk_size, runner.num_trials_per_task = 2, 5
    runner._warp_cache = None
    monkeypatch.setattr(runner, '_log_rank', lambda _: None)
    monkeypatch.setattr(runner, '_setup_vulkan_icd', lambda: None)
    monkeypatch.setattr(robotwin_eval_runner, 'set_seed_everywhere',
                        lambda _: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    return runner


def test_robotwin_failed_setup_restores_worker_cache_and_can_retry(
        tmp_path, monkeypatch):
    warp = SimpleNamespace(config=SimpleNamespace(kernel_cache_dir='original'))
    monkeypatch.setitem(sys.modules, 'warp', warp)
    monkeypatch.setenv('WARP_CACHE_PATH', 'original-env')
    cache_dirs = []
    predictor = Mock()

    def build(runner):
        cache_dirs.append(runner._warp_cache.name)
        assert warp.config.kernel_cache_dir == cache_dirs[-1]
        runner.vla = TinyVLA()
        if len(cache_dirs) == 1:
            raise RuntimeError('model loading failed')
        return predictor

    runner = robotwin_worker(tmp_path, monkeypatch, build)
    with pytest.raises(RuntimeError, match='model loading failed'):
        runner.run_setup()
    assert runner.vla is runner.predictor is runner._warp_cache is None
    assert not runner._eval_setup_done
    assert warp.config.kernel_cache_dir == 'original'
    assert not Path(cache_dirs[0]).exists()
    assert os.environ['WARP_CACHE_PATH'] == 'original-env'
    assert runner.require_predictor() is predictor
    assert len(cache_dirs) == 2
    runner.cleanup()
    assert warp.config.kernel_cache_dir == 'original'
    assert not Path(cache_dirs[1]).exists()
    assert os.environ['WARP_CACHE_PATH'] == 'original-env'
    predictor.close.assert_called_once()


def test_robotwin_rank_without_tasks_does_not_initialize_model_or_cache(
        tmp_path, monkeypatch):
    build = Mock()
    runner = robotwin_worker(tmp_path, monkeypatch, build)
    runner.local_task_list = []
    runner.run_setup()
    runner.run_setup()
    build.assert_not_called()
    assert runner.predictor is runner._warp_cache is None
    assert runner._eval_setup_done


@pytest.mark.parametrize('backend', [None, 'libero'])
def test_injected_predictor_is_reused_until_closed(monkeypatch,
                                                   component_builders,
                                                   backend):
    _, model, dataset, denormalize = component_builders
    first, second = Mock(), Mock()
    assemble = Mock(return_value=second)
    monkeypatch.setattr(evaluation_runtime, 'build_default_eval_predictor',
                        assemble)
    runner = (
        BaseEvalRunner(predictor=first) if backend is None else make_runner(
            backend, Config(dict()), predictor=first))
    assert runner.require_predictor() is first
    runner.run_setup()
    runner.run_setup()
    assemble.assert_not_called()
    model.assert_not_called()
    dataset.assert_not_called()
    denormalize.assert_not_called()
    runner.close_predictor()
    first.close.assert_called_once()
    assert runner.require_predictor() is second
    assert runner.require_predictor() is second
    assemble.assert_called_once_with(runner)


def test_eval_runner_rejects_policy_configs():
    for key in ('policy', 'observation_adapter'):
        with pytest.raises(TypeError, match='inject a predictor'):
            BaseEvalRunner(**{key: {}})


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('hierarchical', [False, True])
def test_robotwin_direct_and_builder_load_only_after_environment_setup(
        monkeypatch, tmp_path, direct, hierarchical):
    from fluxvla.engines.utils import build_runner_from_cfg

    module = robotwin_eval_runner
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: False)
    monkeypatch.setattr(module.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        module.overwatch, 'local_rank', lambda: 0, raising=False)
    events = []
    runtime = SimpleNamespace(
        close=Mock(),
        vla=object(),
        dataset=object(),
        denormalize_action=object())
    construct = Mock(
        side_effect=lambda *args: (events.append('model'), runtime)[1])
    monkeypatch.setattr(evaluation_runtime, 'build_robotwin_model', construct)
    policy = dict(type='HierarchicalPolicy') if hierarchical else None
    cfg = Config(dict(model=dict(type='Fake'), policy=policy))
    checkpoint = str(tmp_path / 'checkpoints/step-10.pt')
    Path(checkpoint).parent.mkdir(parents=True)
    Path(checkpoint).touch()
    root = tmp_path / 'RoboTwin'
    (root / 'script').mkdir(parents=True)
    (root / 'script/eval_policy.py').touch()
    previous = tmp_path / 'eval_runs/step-10/EVAL-robotwin-fake-old'
    previous.mkdir(parents=True)
    summary = previous / 'summary.json'
    payload = dict(
        ckpt=checkpoint,
        task_suite_name='clean',
        trials_per_task=100,
        max_episode_steps=None,
        seed=7,
        instruction_type='unseen',
        eval_chunk_size=2,
        task_list=['stack_blocks'],
        task_results={},
        overall=dict(completed_tasks=0, total_tasks=1))
    summary.write_text(json.dumps(payload))
    args = dict(
        cfg=cfg,
        seed=7,
        ckpt_path=checkpoint,
        model_family='fake',
        task_list=['stack_blocks'],
        dataset=dict(type='FakeDataset'),
        denormalize_action=dict(type='FakeDenormalizer'),
        result_output_dir=str(tmp_path),
        robotwin_root=str(root),
        resume=True,
        eval_chunk_size=2,
        mixed_precision_dtype='bf16',
        enable_mixed_precision_training=False)
    runner = (
        module.RobotwinEvalRunner(**args) if direct else build_runner_from_cfg(
            dict(type=module.RobotwinEvalRunner, **args)))
    # Resume compatibility is known before any model/planner is loaded.
    assert (runner.run_dir == str(previous)) is (not hierarchical)
    assert runner._policy_fingerprint() == predictor_fingerprint(
        resolve_policy_options(cfg, 'eval'))
    construct.assert_not_called()
    assert runner.predictor is None and runner.vla is None
    # Matching policy settings resume; changed settings must stay isolated.
    fingerprint = runner._policy_fingerprint()
    payload['policy_fingerprint'] = fingerprint
    summary.write_text(json.dumps(payload))
    assert runner._resolve_run_dir() == str(previous)
    changed_fingerprint = predictor_fingerprint(
        dict(policy=dict(type='HierarchicalPolicy', max_episode_chunks=2)))
    payload['policy_fingerprint'] = changed_fingerprint
    summary.write_text(json.dumps(payload))
    assert runner._resolve_run_dir() != str(previous)
    payload['policy_fingerprint'] = fingerprint
    summary.write_text(json.dumps(payload))
    monkeypatch.setattr(runner, '_setup_vulkan_icd',
                        lambda: events.append('environment'))
    predictor = runner.require_predictor()
    assert predictor is runtime
    assert events == ['environment', 'model']
    assert runner.require_predictor() is predictor
    assert runner._base_policy_args()['predictor'] is predictor
    assert module.get_model(runner._base_policy_args()) is runtime
    runner.run_setup()
    construct.assert_called_once()
    passed_cfg, settings, options = construct.call_args.args
    assert passed_cfg is cfg
    assert settings['device'] == 'cuda:0'
    assert settings['mixed_precision_dtype'] == 'bf16'
    assert settings['dataset'] == args['dataset']
    assert settings['denormalize_action'] == args['denormalize_action']
    assert options == resolve_policy_options(cfg, 'eval')
    assert runner._policy_fingerprint() == predictor_fingerprint(options)
    assert runner._resolve_run_dir() == str(previous)
    runner.close_predictor()
    runtime.close.assert_called_once()
    assert runner.predictor is None and runner.vla is None
    assert runner.require_predictor() is runtime
    assert construct.call_count == 2
    assert events == ['environment', 'model', 'environment', 'model']
    assert runner._resolve_run_dir() == str(previous)
    runtime.fingerprint = changed_fingerprint
    assert runner._resolve_run_dir() != str(previous)
    payload['policy_fingerprint'] = changed_fingerprint
    summary.write_text(json.dumps(payload))
    assert runner._resolve_run_dir() == str(previous)
