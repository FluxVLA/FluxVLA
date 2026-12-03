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
"""Compatibility with short model outputs and direct runner construction."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mmengine import Config

from fluxvla.engines import evaluation_runtime
from fluxvla.engines.runners.base_eval_runner import BaseEvalRunner
from fluxvla.engines.runners.robotwin_eval_runner import RobotwinEvalRunner
from fluxvla.models.vlas.minimax_vla import MiniMaxVLA
from fluxvla.models.vlas.openai_vla import OpenAIVLA
from fluxvla.policies.eval_io import LiberoInferenceIO
from fluxvla.policies.runtime import (build_action_predictor,
                                      predictor_fingerprint,
                                      resolve_policy_options)


@pytest.mark.parametrize('model_cls', [OpenAIVLA, MiniMaxVLA])
@pytest.mark.parametrize('targets,requested,expected', [
    ({
        'gripper': 0.0
    }, 10, 8),
    ({}, 10, 1),
    ({
        'x': 0.005
    }, 10, 2),
    ({
        'x': 0.025
    }, 10, 10),
    ({
        'gripper': 0.0
    }, 4, 4),
    ({
        'x': 0.1
    }, 4, 4),
])
def test_real_tool_vlas_accept_short_chunks_and_ack_actual_horizon(
        monkeypatch, model_cls, targets, requested, expected):
    """Real action generation and normalization; mock only the HTTP reply."""
    model = model_cls(embodiment='libero', action_horizon=10)
    monkeypatch.setattr(
        model._policy, '_post_json', lambda _: {
            'output':
            [{
                'type': 'function_call',
                'name': 'move_to',
                'call_id': 'move',
                'arguments': json.dumps(dict(targets=targets, note='move')),
            }]
        })
    normalized = model._policy._actions_from_targets(targets, np.zeros(3))
    calls, feedback = [], []
    model.after_eval_env_step = feedback.append

    def denormalize(data):
        calls.append(data)
        return data['action'] * 3 + 5

    def preprocess(data):
        return dict(
            images=[np.zeros((8, 8, 3), np.uint8)],
            task_description=data['task_description'],
            eef_position=np.zeros(3),
            eef_quaternion=np.array([0., 0., 0., 1.]),
            gripper_position=np.zeros(2),
            reset_history=data['is_new_episode'])

    io = LiberoInferenceIO(
        vla=model,
        dataset=preprocess,
        denormalize_action=denormalize,
        execute_horizon=requested,
        unnorm_key='libero_10',
        norm_stats_key='libero_10_no_noops',
        mixed_precision_dtype=torch.float32,
        enable_mixed_precision=False)
    predictor = build_action_predictor(io)
    predictor.reset('move the gripper')
    result = predictor.predict_action({}, 0)
    assert result.status == 'ready'
    assert len(result.actions) == len(calls) == expected
    assert model._llm_calls == 1
    np.testing.assert_allclose(result.actions,
                               normalized[0, :expected].numpy() * 3 + 5)
    for index in range(expected):
        predictor.observe({}, index + 1, action_index=index)
    np.testing.assert_array_equal(feedback, normalized[0, :expected].numpy())
    assert all(call['task_suite_name'] == 'libero_10'
               and call['norm_stats_key'] == 'libero_10_no_noops'
               for call in calls)
    assert predictor.backend._pending_horizon == expected
    if expected < requested:
        with pytest.raises(ValueError, match='acknowledgment'):
            predictor.acknowledge(requested)
    predictor.acknowledge(expected)
    assert predictor.backend._pending_horizon is None


def make_libero_io(horizon=10):
    return LiberoInferenceIO(
        vla=None,
        dataset=None,
        denormalize_action=Mock(side_effect=lambda data: data['action']),
        execute_horizon=horizon,
        unnorm_key='libero_10',
        norm_stats_key='libero_10_no_noops',
        mixed_precision_dtype=torch.float32,
        enable_mixed_precision=False)


def test_libero_single_step_tensor_retains_batch_contract():
    io = make_libero_io()
    native, _ = io.process_actions(torch.arange(7.0)[None])
    np.testing.assert_array_equal(native, np.arange(7.0)[None])
    np.testing.assert_array_equal(io.normalized_actions, native)
    io.denormalize_action.assert_called_once()


@pytest.mark.parametrize('actions,error', [
    (torch.zeros(2, 8, 7), ValueError),
    (torch.zeros(8, 7), ValueError),
    (torch.zeros(7), ValueError),
    (torch.zeros(1, 0, 7), ValueError),
    (torch.zeros(1, 1, 0), ValueError),
    (torch.full((1, 2, 7), float('nan')), ValueError),
    (torch.full((1, 2, 7), float('inf')), ValueError),
    (np.zeros((1, 8, 7)), TypeError),
])
def test_short_chunk_support_keeps_shape_and_finite_validation(actions, error):
    io = make_libero_io()
    with pytest.raises(error):
        io.process_actions(actions)
    io.denormalize_action.assert_not_called()
    assert io.normalized_actions is None


@pytest.mark.parametrize('horizon', [0, -1, True, 1.5])
def test_short_chunks_do_not_hide_invalid_execution_horizon(horizon):
    with pytest.raises(ValueError, match='positive integer'):
        make_libero_io(horizon).process_actions(torch.zeros(1, 1, 7))


def test_explicit_predictor_is_reused_and_lazy_reassembly_is_cached(
        monkeypatch):
    first, second = Mock(), Mock()
    assemble = Mock(return_value=second)
    monkeypatch.setattr(evaluation_runtime, 'build_default_eval_predictor',
                        assemble)
    runner = BaseEvalRunner(predictor=first)
    assert runner.require_predictor() is first
    assemble.assert_not_called()
    runner.close_predictor()
    first.close.assert_called_once()
    assert runner.require_predictor() is second
    assert runner.require_predictor() is second
    assemble.assert_called_once_with(runner)


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('hierarchical', [False, True])
def test_robotwin_direct_and_builder_load_only_after_environment_setup(
        monkeypatch, tmp_path, direct, hierarchical):
    from fluxvla.engines.runners import robotwin_eval_runner as module
    from fluxvla.engines.utils import build_runner_from_cfg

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
    (previous / 'summary.json').write_text(
        json.dumps(
            dict(
                ckpt=checkpoint,
                task_suite_name='clean',
                trials_per_task=100,
                max_episode_steps=None,
                seed=7,
                instruction_type='unseen',
                eval_chunk_size=2,
                task_list=['stack_blocks'],
                task_results={},
                overall=dict(completed_tasks=0, total_tasks=1))))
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
        RobotwinEvalRunner(**args) if direct else build_runner_from_cfg(
            dict(type=RobotwinEvalRunner, **args)))
    # Resume compatibility is known before any model/planner is loaded.
    assert (runner.run_dir == str(previous)) is (not hierarchical)
    assert runner._policy_fingerprint() == predictor_fingerprint(
        resolve_policy_options(cfg, 'eval'))
    construct.assert_not_called()
    assert runner.predictor is None and runner.vla is None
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
    runner.close_predictor()
    runtime.close.assert_called_once()
    assert runner.predictor is None and runner.vla is None
    assert runner.require_predictor() is runtime
    assert construct.call_count == 2
    assert events == ['environment', 'model', 'environment', 'model']
