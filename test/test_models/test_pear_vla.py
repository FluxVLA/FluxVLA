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

from __future__ import annotations
import json

import numpy as np
import pytest

from fluxvla.models.vlas.pear_protocol import (InvalidPearActionError,
                                               parse_pear_response,
                                               round_pear_state)
from fluxvla.models.vlas.pear_vla import PearRoboLabPolicy


def _chat_completion(content: str,
                     reasoning: str | None = None,
                     finish_reason: str = 'stop') -> dict:
    msg: dict = {'role': 'assistant', 'content': content}
    if reasoning is not None:
        msg['reasoning'] = reasoning
    return {
        'id': 'chatcmpl-pear',
        'choices': [{
            'message': msg,
            'finish_reason': finish_reason,
        }],
    }


def test_pear_rejects_action_inside_unfinished_reasoning():
    from types import SimpleNamespace

    from fluxvla.models.vlas.pear_robolab_tokens import PearRoboLabTokenSession

    session = PearRoboLabTokenSession('test')
    tokenizer = SimpleNamespace(decode=lambda ids: '<think>```json\n{}\n```')
    with pytest.raises(InvalidPearActionError, match='Unclosed'):
        session.accept_response(None, tokenizer, [1], PearRoboLabPolicy.SCHEMA)
    assert not session.prompt_ids


def test_pear_state_rounding():
    rounded = round_pear_state(
        {
            'arm': {
                'x': -0.001,
                'y': 12.34,
                'z': 0.0,
                'roll': -0.001,
                'pitch': 0.0,
                'yaw': 1.574,
            },
            'gripper': {
                'width': -0.01,
            },
        },
        dict(x=1, y=1, z=1, roll=2, pitch=2, yaw=2, width=1),
    )
    dumped = json.dumps(rounded)
    assert '-0.0' not in dumped
    assert rounded['arm']['x'] == 0.0
    assert rounded['arm']['y'] == 12.3
    assert rounded['arm']['yaw'] == 1.57
    assert rounded['gripper']['width'] == 0.0


def test_parse_pear_response_handles_thinking_and_rejects_malformed():
    action, answer, reasoning = parse_pear_response(
        _chat_completion('<think>align above mug</think>\n```json\n'
                         '{"arm": {"x": 1.5, "y": -2.0, "z": 8.0, '
                         '"roll": 0, "pitch": 0, "yaw": 0.25}, '
                         '"gripper": {"width": -1}}\n```'),
        PearRoboLabPolicy.SCHEMA,
    )
    assert reasoning == 'align above mug'
    assert '```json' in answer
    assert action == {
        'arm': {
            'x': 1.5,
            'y': -2.0,
            'z': 8.0,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.25,
        },
        'gripper': {
            'width': -1.0,
        },
    }

    _, _, explicit_reasoning = parse_pear_response(
        _chat_completion(
            '```json\n'
            '{"arm": {"x": 0, "y": 0, "z": 5, "roll": 0, "pitch": 0, '
            '"yaw": 0}, "gripper": {"width": 1}}\n```',
            reasoning='from vllm qwen3 parser',
        ),
        PearRoboLabPolicy.SCHEMA,
    )
    assert explicit_reasoning == 'from vllm qwen3 parser'

    bad_responses = [
        _chat_completion(
            '{"arm": {"x": 0, "y": 0, "z": 5, "roll": 0, "pitch": 0, '
            '"yaw": 0}, "gripper": {"width": 1}}'),
        _chat_completion('```json\n{"arm": {}}\n```\nextra trailing text'),
        _chat_completion(
            '```json\n{"arm": {}}\n```\n```json\n{"arm": {}}\n```'),
        _chat_completion('```json\n[1, 2, 3]\n```'),
        _chat_completion(
            '```json\n{"arm": {"x": true, "y": 0, "z": 0, "roll": 0, '
            '"pitch": 0, "yaw": 0}, "gripper": {"width": 0}}\n```'),
        _chat_completion(
            '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, '
            '"pitch": 0, "yaw": 0}, "gripper": {"width": 0}, "extra": {}}\n```'
        ),
        _chat_completion(
            '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, '
            '"pitch": 0, "yaw": 0}, "gripper": {"width": 0}}\n```',
            finish_reason='length',
        ),
    ]
    for bad in bad_responses:
        with pytest.raises(InvalidPearActionError):
            parse_pear_response(bad, PearRoboLabPolicy.SCHEMA)


@pytest.mark.themis
def test_pear_robolab_controller_executes_absolute_ik_on_cpu(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch
    from fluxthemis.environments.sim.pear import (MotionController,
                                                  PearRoboLabController)

    world = ModuleType('robolab.core.world.world_state')
    world.WorldState = lambda env: SimpleNamespace(
        get_bbox=lambda name, env_id: ([(0, 0, 0.20)], None))
    monkeypatch.setitem(sys.modules, world.__name__, world)
    compat = ModuleType('robolab.core.utils.isaaclab_compat')
    compat.quat_isaaclab_to_wxyz = lambda value: value
    monkeypatch.setitem(sys.modules, compat.__name__, compat)

    class Native:
        num_envs = 1
        device = 'cpu'
        all_terminated = False

        def __init__(self):
            self.inputs = []
            pose = torch.tensor([[1., 0., 0., 0.]])
            self.raw = {
                'proprio_obs':
                dict(
                    ee_pos=torch.tensor([[0.4, 0., 0.25]]),
                    ee_quat=pose,
                    gripper_pos=torch.zeros((1, 1)))
            }
            self.robot = SimpleNamespace(
                data=SimpleNamespace(
                    body_names=MotionController.PAD_BODIES,
                    joint_names=[MotionController.ELBOW_JOINT],
                    joint_pos=torch.full((1, 1), -1.5),
                    root_pos_w=torch.tensor([[0., 0., 0.05]]),
                    body_pos_w=torch.zeros((1, 2, 3)),
                    body_quat_w=pose.repeat(1, 2, 1)))

            class Scene(dict):
                env_origins = torch.zeros((1, 3))

            self.scene = Scene(robot=self.robot)
            term = SimpleNamespace(
                cfg=SimpleNamespace(controller=SimpleNamespace(ik_params={})))
            self.unwrapped = self
            self.action_manager = SimpleNamespace(get_term=lambda name: term)

        def step(self, target):
            self.inputs.append(target.clone())
            # Follow the absolute target exactly, as a deterministic CPU
            # double.
            self.raw = {
                'proprio_obs':
                dict(
                    ee_pos=target[:, :3],
                    ee_quat=target[:, 3:7],
                    gripper_pos=target[:, 7:8])
            }
            return self.raw, 0.0, False, False, {}

    native = Native()
    controller = PearRoboLabController(native, native.raw)
    assert controller.observe()[2] == 10.0
    result, steps = controller.step([0, 0, 4, 0, 0, 0, 0])
    assert steps == len(native.inputs) == 2
    assert result[0] is native.raw
    for index, target in enumerate(native.inputs, 1):
        np.testing.assert_allclose(
            target, [[0.4, 0., 0.25 + 0.02 * index, 1., 0., 0., 0., 0.]],
            atol=1e-6)
    assert controller.observe()[2] == 14.0
    result, steps = controller.step([0, 0, 0, 0, 0, 0, -1])
    assert steps == 1
    assert result[0] is native.raw
    assert native.inputs[-1][0, -1] == 1.0
    with pytest.raises(ValueError, match='seven finite'):
        controller.step([0, 0, np.nan, 0, 0, 0, 0])
    for bad in (float('nan'), 0.):
        native.robot.data.body_quat_w[0, 0].fill_(bad)
        with pytest.raises(ValueError, match='body_quat_w'):
            PearRoboLabController(native, native.raw)
        assert not controller._motion._is_finite()
