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
"""ALOHA RTC prefixes must keep their absolute targets between chunks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mmengine import Config

from fluxvla.engines.runners import aloha_rtc_inference_runner as rtc_module
from fluxvla.transforms.transform_actions import OpenPIAlohaActionPostprocess

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/pi05/pi05_paligemma_aloha_rtc_kernel_inference.py'
ARM_DIMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


@pytest.mark.parametrize('use_delta_joint_actions', [True, False])
def test_rtc_prefix_keeps_absolute_targets(monkeypatch,
                                           use_delta_joint_actions):
    cfg = Config.fromfile(CONFIG).inference
    postprocess = OpenPIAlohaActionPostprocess(
        **cfg.denormalize_action,
        use_delta_joint_actions=use_delta_joint_actions)
    now, executed = 1000.0, 10
    monkeypatch.setattr(rtc_module, 'time', SimpleNamespace(time=lambda: now))
    calls = []

    def predict_action(**inputs):
        calls.append(inputs)
        return torch.zeros(1, 50, 32)

    rng = np.random.default_rng(0)
    raw_actions = rng.uniform(-0.5, 0.5, (1, 50, 32)).astype(np.float32)
    previous_state = np.linspace(0.1, 0.4, 14, dtype=np.float32)
    current_state = previous_state + np.linspace(
        -0.05, 0.08, 14, dtype=np.float32)
    runner = object.__new__(rtc_module.AlohaRTCInferenceRunner)
    runner.policy = None
    runner.publish_rate = cfg.publish_rate
    runner.dt = 1.0 / cfg.publish_rate
    runner.rtc_config = cfg.rtc_config
    runner.denormalize_action = postprocess
    runner.vla = SimpleNamespace(predict_action=predict_action)
    runner._rtc_action_scale = None
    runner._prev_ctx = SimpleNamespace(
        raw_actions=raw_actions,
        state=previous_state,
        action_timestamp=now - executed * runner.dt,
        inference_elapsed=0.03)
    runner._action_ctx = SimpleNamespace(state=current_state)

    runner._predict_action(dict(states=torch.zeros(1, 32)))

    prefix_len = calls[0]['prefix_len']
    prefix = calls[0]['prev_actions'][0, :prefix_len].numpy()
    planned = raw_actions[0, executed:executed + prefix_len]
    assert prefix_len == cfg.rtc_config.prefix_len
    np.testing.assert_allclose(
        postprocess(dict(action=prefix, state=current_state)),
        postprocess(dict(action=planned, state=previous_state)),
        atol=1e-5)
    unchanged = np.ones(32, dtype=bool)
    unchanged[ARM_DIMS] = not use_delta_joint_actions
    np.testing.assert_allclose(
        prefix[:, unchanged], planned[:, unchanged], atol=1e-5)
