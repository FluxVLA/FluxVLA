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

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from fluxvla.datasets.tool_calling_dataset import ToolCallingLiberoDataset
from fluxvla.engines.evaluation_runtime import build_eval_predictor
from fluxvla.engines.runners import libero_eval_runner as module
from fluxvla.engines.runners.libero_eval_runner import LiberoEvalRunner
from fluxvla.models.vlas.minimax_vla import MiniMaxVLA
from fluxvla.models.vlas.openai_vla import OpenAIVLA
from fluxvla.policies.eval_io import LiberoInferenceIO
from fluxvla.policies.runtime import build_action_predictor
from fluxvla.transforms.normalize import IdentityLiberoAction


@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('chunk_size', [8, 10])
@pytest.mark.parametrize('model_cls', [OpenAIVLA, MiniMaxVLA])
def test_existing_runner_delivers_rotation_without_special_handling(
        monkeypatch, tmp_path, axis, sign, chunk_size, model_cls):
    """Use the original run loop; fake only HTTP, physics and distribution."""
    observations = {
        'agentview_image': np.zeros((16, 16, 3), dtype=np.uint8),
        'robot0_eye_in_hand_image': np.zeros((16, 16, 3), dtype=np.uint8),
        'robot0_eef_pos': np.zeros(3),
        'robot0_eef_quat': np.array([0, 0, 0, 1]),
        'robot0_gripper_qpos': np.zeros(2),
        'robot0_joint_pos': np.zeros(7),
    }

    class FakeEnv:
        closed = False

        def reset(self):
            self.actions = []

        def set_init_state(self, _):
            return observations.copy()

        def step(self, action):
            self.actions.append(action)
            return observations.copy(), 0, len(self.actions) == 10, {}

        def close(self):
            self.closed = True

    env = FakeEnv()
    task = SimpleNamespace(language='align the wrist')
    suite = SimpleNamespace(
        n_tasks=1,
        get_task=lambda _: task,
        get_task_init_states=lambda _: [None])
    benchmark = SimpleNamespace(
        get_benchmark_dict=lambda: {'libero_10': lambda: suite})
    monkeypatch.setattr(module, '_get_libero_benchmark', lambda: benchmark)
    monkeypatch.setattr(module, 'get_libero_env', lambda *args, **kwargs:
                        (env, task.language))
    monkeypatch.setattr(module.overwatch, 'rank', lambda: 0)
    monkeypatch.setattr(module.overwatch, 'world_size', lambda: 1)
    monkeypatch.setattr(module.torch.cuda, 'current_device', lambda: 'cpu')
    for name in ('broadcast_object_list', 'all_reduce', 'barrier'):
        monkeypatch.setattr(module.dist, name, lambda *args, **kwargs: None)

    model = model_cls(embodiment='libero', action_horizon=8)
    rotation = np.eye(3)[axis] * sign * 0.2
    monkeypatch.setattr(
        model._policy, '_post_json', lambda _: {
            'output': [{
                'type':
                'function_call',
                'name':
                'move_to',
                'call_id':
                'rotate',
                'arguments':
                json.dumps({
                    'targets': {
                        'rotation_delta': rotation.tolist()
                    },
                    'note': 'rotate'
                }),
            }]
        })
    runner = object.__new__(LiberoEvalRunner)
    attributes = dict(
        cfg=SimpleNamespace(filename=None),
        ckpt_path=None,
        task_suite_name='libero_10',
        task_ids=None,
        model_family='test',
        num_trials_per_task=1,
        num_steps_wait=2,
        max_steps=8,
        seed=7,
        eval_chunk_size=chunk_size,
        resize_size=256,
        num_inference_steps=None,
        inference_seed=None,
        model_build_device='cpu',
        model_build_dtype=None,
        mixed_precision_dtype=torch.bfloat16,
        enable_mixed_precision_training=False,
        eval_shard_strategy='episode',
        run_id_suffix=None,
        output_dir=str(tmp_path),
        result_output_dir=None,
        result_gpu_id=0,
        norm_stats_key=None,
        preprocess_every_step=False,
        save_rollout_videos=False,
        save_failed_rollout_videos=False,
        save_multi_view_rollout_videos=False,
        rollout_dir=None,
        dataset=ToolCallingLiberoDataset(resize_size=16),
        denormalize_action=IdentityLiberoAction(),
        vla=model,
    )
    for name, value in attributes.items():
        setattr(runner, name, value)
    # Production runner construction now injects the assembled predictor.
    # Exercise that real composition boundary with the already loaded model.
    runner.predictor = build_eval_predictor(runner)
    runner.run()

    assert env.closed
    assert len(env.actions) == 10  # Two settling steps + eight native actions.
    assert model._llm_calls == 1
    expected = np.zeros(7)
    expected[3 + axis] = sign * 0.25
    expected[6] = -1
    np.testing.assert_allclose(env.actions[2:], np.tile(expected, (8, 1)))
    summary = json.loads((Path(runner.run_dir) / 'summary.json').read_text())
    assert summary['suite_stats']['libero_10']['total_successes'] == 1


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
