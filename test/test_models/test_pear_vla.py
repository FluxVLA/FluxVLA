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
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from mmengine import Config

from fluxvla.datasets.tool_calling_dataset import (PearLiberoDataset,
                                                   PearRobodojoDataset)
from fluxvla.engines import build_dataset_from_cfg, build_vla_from_cfg
from fluxvla.models.vlas.pear_controllers import (PearLiberoMotionController,
                                                  PearRobodojoMotionController)
from fluxvla.models.vlas.pear_protocol import (InvalidPearActionError,
                                               parse_pear_response,
                                               round_pear_state,
                                               swap_libero_left_right)
from fluxvla.models.vlas.pear_vla import PearVLA

ROOT = Path(__file__).resolve().parents[2]
PEAR_EVAL_CONFIGS = (
    'configs/pear/qwen3_8_27b_pear_libero_inference.py',
    'configs/pear/qwen3_8_27b_pear_libero_spatial_inference.py',
    'configs/pear/qwen3_8_27b_pear_libero_object_inference.py',
    'configs/pear/qwen3_8_27b_pear_libero_goal_inference.py',
    'configs/pear/qwen3_8_27b_pear_libero_10_inference.py',
    'configs/pear/qwen3_8_27b_pear_fast_libero_10_inference.py',
    'configs/pear/qwen3_8_27b_pear_robodojo_inference.py',
)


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


@pytest.mark.parametrize('rel_cfg', PEAR_EVAL_CONFIGS)
def test_pear_eval_configs_load_and_build(rel_cfg: str):
    cfg = Config.fromfile(str(ROOT / rel_cfg))
    vla = build_vla_from_cfg(cfg['inference_model'])
    assert isinstance(vla, PearVLA)
    assert vla.requires_checkpoint is False
    assert vla.stateful_episode is True
    dataset = build_dataset_from_cfg(cfg['eval']['dataset'])
    assert isinstance(dataset, (PearLiberoDataset, PearRobodojoDataset))


def test_swap_libero_left_right_and_state_rounding():
    swapped = swap_libero_left_right(
        'put the mug to the left of the rightmost plate on the right')
    assert swapped == (
        'put the mug to the right of the rightmost plate on the left')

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
        PearLiberoMotionController.DECIMAL_N_BY_QUANTITY,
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
        PearLiberoMotionController.SCHEMA,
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
        PearLiberoMotionController.SCHEMA,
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
            parse_pear_response(bad, PearLiberoMotionController.SCHEMA)


def test_pear_libero_dataset_rotates_180_and_preserves_512():
    ds = PearLiberoDataset()
    img_small = np.zeros((16, 16, 3), dtype=np.uint8)
    img_small[:4, :4] = [255, 10, 20]
    out_small, preview = ds({
        'agentview_image': img_small,
        'robot0_eye_in_hand_image': img_small,
        'robot0_eef_pos': np.array([0.0, 0.0, 1.0]),
        'robot0_eef_quat': np.array([1.0, 0.0, 0.0, 0.0]),
        'robot0_gripper_qpos': np.array([0.04, -0.04]),
        'task_description': 'pick up the left bowl',
    })
    assert preview.shape == (512, 512, 3)
    assert out_small['images'][0].shape == (512, 512, 3)
    assert tuple(out_small['images'][0][-1, -1]) == (255, 10, 20)
    assert tuple(out_small['images'][0][0, 0]) == (0, 0, 0)

    img_512 = np.arange(512 * 512 * 3, dtype=np.uint8).reshape(512, 512, 3)
    out_512, _ = ds({
        'agentview_image': img_512,
        'robot0_eye_in_hand_image': img_512,
        'robot0_eef_pos': np.array([0.0, 0.0, 1.0]),
        'robot0_eef_quat': np.array([1.0, 0.0, 0.0, 0.0]),
        'robot0_gripper_qpos': np.array([0.04, -0.04]),
        'task_description': 'pick up the bowl',
    })
    np.testing.assert_array_equal(out_512['images'][0], img_512[::-1, ::-1])


def test_pear_libero_closed_loop_stepping_and_uuid_cache_miss_recovery(
        monkeypatch):
    vla = PearVLA(
        embodiment='libero',
        use_image_uuid_cache=True,
        max_retries=0,
        action_horizon=1,
    )
    captured_payloads: list[dict] = []
    attempt = {'count': 0}

    def fake_urlopen(request, timeout=None):
        body = json.loads(request.data.decode('utf-8'))
        captured_payloads.append(body)
        attempt['count'] += 1
        if attempt['count'] == 2:
            err_body = io.BytesIO(
                b'{"error": "Cache miss for image uuid: data is not provided"}'
            )
            raise urllib.error.HTTPError(request.full_url, 400, 'Bad Request',
                                         {}, err_body)
        reply = _chat_completion(
            '```json\n'
            '{"arm": {"x": 5.0, "y": 0.0, "z": 0.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"gripper": {"width": 0.0}}\n```',
            reasoning=f'turn-{attempt["count"]}',
        )
        raw = json.dumps(reply).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    same_img = np.full((32, 32, 3), 120, dtype=np.uint8)
    pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grip = np.array([0.04, -0.04], dtype=np.float64)

    # Frame 0: queries vLLM (turn 1), checks mirrored instruction, returns 7D
    act0 = vla.predict_action(
        images=[same_img, same_img],
        image_names=['agentview_image', 'robot0_eye_in_hand_image'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the left mug',
        episode_id='ep-1',
        reset_history=True,
    )
    assert act0.shape == (1, 1, 7)
    assert float(act0[0, 0, 0]) > 0.0
    assert len(captured_payloads) == 1
    assert 'pick up the right mug' in captured_payloads[0]['messages'][0][
        'content']

    # Frame 1 (mid-motion): closed-loop controller steps WITHOUT calling vLLM!
    pos_mid = np.array([0.02, 0.0, 1.0], dtype=np.float64)
    act_mid = vla.predict_action(
        images=[same_img, same_img],
        image_names=['agentview_image', 'robot0_eye_in_hand_image'],
        eef_pos=pos_mid,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the left mug',
        episode_id='ep-1',
        reset_history=False,
    )
    assert act_mid.shape == (1, 1, 7)
    assert len(captured_payloads) == 1

    # Frame 2 (reached target +0.05m and at rest on Frame 3): controller
    # finishes and queries vLLM for turn 2; first try sends image_url=None with
    # uuid, hits simulated HTTP 400 cache miss, and automatically resends data!
    pos_goal = np.array([0.05, 0.0, 1.0], dtype=np.float64)
    vla.predict_action(
        images=[same_img, same_img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos_goal,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the left mug',
        episode_id='ep-1',
        reset_history=False,
    )
    # Still 1 LLM call because velocity at first arrival was 0.03 / 0.05 > rest
    assert len(captured_payloads) == 1

    # Next frame at pos_goal has zero velocity -> at rest -> triggers Turn 2!
    act_turn2 = vla.predict_action(
        images=[same_img, same_img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos_goal,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the left mug',
        episode_id='ep-1',
        reset_history=False,
    )
    assert act_turn2.shape == (1, 1, 7)
    assert len(captured_payloads) == 3  # Turn 1 + cache-miss try + resend!
    prior_user_cached = captured_payloads[1]['messages'][1]['content']
    assert any(
        p.get('type') == 'image_url' and p['image_url'] is None and 'uuid' in p
        for p in prior_user_cached)
    prior_user_resent = captured_payloads[2]['messages'][1]['content']
    assert all(p['image_url']['url'].startswith('data:image/jpeg;base64,')
               for p in prior_user_resent if p.get('type') == 'image_url')


def test_pear_robodojo_kinematics_roundtrip_and_latching_gripper(
        monkeypatch, tmp_path):
    # Wrist-link -> TCP -> PEAR robot quantities -> world TCP -> wrist-link
    link_pose = np.array([-0.45, 0.10, 0.90, 1.0, 0.0, 0.0, 0.0],
                         dtype=np.float64)
    tcp_pose = PearRobodojoMotionController.tool_pose_of_link(link_pose)
    quantities = PearRobodojoMotionController.robot_quantities(tcp_pose)
    recovered_tcp = PearRobodojoMotionController.world_pose(quantities)
    recovered_link = PearRobodojoMotionController.link_pose_of_tool(
        recovered_tcp)
    np.testing.assert_allclose(recovered_link[:3], link_pose[:3], atol=1e-6)
    assert np.isclose(
        abs(float(np.dot(recovered_link[3:], link_pose[3:]))), 1.0, atol=1e-6)

    ds = PearRobodojoDataset()
    flat_obs = {
        'cam_high':
        np.zeros((480, 640, 3), dtype=np.uint8),
        'cam_left_wrist':
        np.zeros((480, 640, 3), dtype=np.uint8),
        'cam_right_wrist':
        np.zeros((480, 640, 3), dtype=np.uint8),
        'left_ee_pose':
        link_pose.copy(),
        'right_ee_pose':
        np.array([-0.45, -0.10, 0.90, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        'left_gripper_qpos':
        np.array([1.0], dtype=np.float64),
        'right_gripper_qpos':
        np.array([0.0], dtype=np.float64),
        'task':
        'align the two blocks',
        'is_new_episode':
        True,
    }
    prepared, preview = ds(flat_obs)
    assert preview.shape == (480, 640, 3)
    assert prepared['image_names'] == ['head', 'left_wrist', 'right_wrist']
    assert prepared['task_description'] == 'align the two blocks'
    assert prepared['reset_history'] is True

    trace_root = tmp_path / 'pear_trace'
    vla = PearVLA(
        embodiment='robodojo', max_retries=0, trace_dir=str(trace_root))
    replies = iter([
        _chat_completion(
            '```json\n'
            '{"left_arm": {"x": 6.0, "y": 0.0, "z": 0.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"left_gripper": {"width": -1.0}, '
            '"right_gripper": {"width": 0.0}}\n```',
            reasoning='move left arm +6cm and close left gripper',
        ),
        _chat_completion(
            '```json\n'
            '{"left_arm": {"x": 0.0, "y": 0.0, "z": 0.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"right_arm": {"x": 4.0, "y": 0.0, "z": 0.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"left_gripper": {"width": 0.0}, '
            '"right_gripper": {"width": 0.0}}\n```',
            reasoning='move right arm while keeping grippers latched',
        ),
    ])

    def fake_urlopen(request, timeout=None):
        raw = json.dumps(next(replies)).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)

    chunk0 = vla.predict_action(**prepared, episode_id='rb-1').numpy()[0]
    assert 16 <= chunk0.shape[0] <= 100
    assert chunk0.shape[1] == 16
    # Left gripper commanded -1.0 -> 0.0; right gripper 0.0 delta -> stays 0.0
    assert np.allclose(chunk0[:, 7], 0.0)
    assert np.allclose(chunk0[:, 15], 0.0)
    # Uncommanded right arm holds its exact wrist-link pose across chunk0
    np.testing.assert_allclose(
        chunk0[:, 8:15],
        np.broadcast_to(flat_obs['right_ee_pose'], (chunk0.shape[0], 7)),
        atol=1e-6)

    # Turn 2 has width=0.0 on left_gripper -> preserves latched 0.0 even though
    # flat_obs['left_gripper_qpos'] is still 1.0!
    flat_obs['is_new_episode'] = False
    prepared_next, _ = ds(flat_obs)
    chunk1 = vla.predict_action(**prepared_next, episode_id='rb-1').numpy()[0]
    assert 16 <= chunk1.shape[0] <= 100
    assert np.allclose(chunk1[:, 7], 0.0)
    assert np.allclose(chunk1[:, 15], 0.0)
    assert any(trace_root.rglob('trace.html'))
    assert len(list(trace_root.rglob('action_chunk.json'))) == 2
    # Chat Completions image_url attachments should be externalized cleanly.
    assert len(list(trace_root.rglob('image_00_*.jpg'))) >= 2


def test_pear_libero_episode_cot_and_success_video_artifacts(
        monkeypatch, tmp_path):
    run_dir = tmp_path / 'libero_run'
    rollout_dir = run_dir / 'rollouts' / '2026_12_03'
    rollout_dir.mkdir(parents=True)
    ok_mp4 = rollout_dir / 'ep_task0_trial0--success=True.mp4'
    fail_mp4 = rollout_dir / 'ep_task0_trial1--success=False.mp4'
    ok_mp4.write_bytes(b'fake-mp4-success')
    fail_mp4.write_bytes(b'fake-mp4-failure')

    vla = PearVLA(embodiment='libero', max_retries=0)
    dummy_env = object()
    assert vla.build_eval_predict_action_kwargs({}, env=dummy_env) == {
        '_libero_env': dummy_env
    }

    replies = iter([
        _chat_completion(
            '```json\n'
            '{"arm": {"x": 0.0, "y": 0.0, "z": -4.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"gripper": {"width": -8.0}}\n```',
            reasoning='First align over the mug handle and close gripper.',
        ),
        _chat_completion(
            '```json\n'
            '{"arm": {"x": 5.0, "y": 0.0, "z": 6.0, '
            '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
            '"gripper": {"width": 0.0}}\n```',
            reasoning='Attempted lift on trial 1 but slipped.',
        ),
    ])

    def fake_urlopen(request, timeout=None):
        raw = json.dumps(next(replies)).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    pos = np.array([0.05, -0.02, 0.25], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grip = np.array([0.03, -0.03], dtype=np.float64)

    # Trial 0: succeeds after 2 closed-loop steps on Turn 1.
    for reset_flag in (True, False):
        vla.predict_action(
            images=[img, img],
            image_names=['agentview', 'wrist'],
            eef_pos=pos,
            eef_quat=quat,
            gripper_qpos=grip,
            task_description='pick up the left mug',
            reset_history=reset_flag,
        )
    rec_ok = vla.on_eval_episode_end(
        task_id=0,
        trial_id=0,
        task_description='pick up the left mug',
        task_suite_name='libero_object',
        success=True,
        steps=2,
        duration_seconds=3.5,
        video_path=str(ok_mp4),
        run_dir=str(run_dir),
    )
    assert rec_ok is not None
    assert rec_ok['success'] is True
    assert rec_ok['prompt_instruction'] == 'pick up the right mug'
    assert rec_ok['num_turns'] == 1
    assert rec_ok['turns'][0]['sim_steps_executed'] == 2
    assert rec_ok['turns'][0]['controller_outcome'] == 'episode_done'
    assert 'mug handle' in rec_ok['turns'][0]['reasoning']
    assert rec_ok['success_video_path'] is not None
    assert (run_dir / rec_ok['success_video_path']).exists()

    # Trial 1: fails -> recorded in cot_traces & viewer, NOT in success_videos.
    vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the left mug',
        reset_history=True,
    )
    rec_fail = vla.on_eval_episode_end(
        task_id=0,
        trial_id=1,
        task_description='pick up the left mug',
        task_suite_name='libero_object',
        success=False,
        steps=1,
        duration_seconds=2.0,
        video_path=str(fail_mp4),
        run_dir=str(run_dir),
    )
    assert rec_fail is not None
    assert rec_fail['success'] is False
    assert rec_fail['success_video_path'] is None
    assert len(list((run_dir / 'success_videos').glob('*.mp4'))) == 1

    summary = json.loads(
        (run_dir / 'cot_traces' / 'summary.json').read_text(encoding='utf-8'))
    assert summary['total_episodes'] == 2
    assert summary['total_successes'] == 1
    assert summary['success_rate'] == 50.0
    viewer_html = (run_dir /
                   'pear_eval_viewer.html').read_text(encoding='utf-8')
    assert '50.0% (1/2)' in viewer_html
    assert 'First align over the mug handle' in viewer_html
    assert 'ep_task0_trial0--success=True.mp4' in viewer_html


def test_pear_multi_url_sharding_and_parse_exhausted_fallback(
        monkeypatch, tmp_path):
    monkeypatch.setenv('LOCAL_RANK', '3')
    vla = PearVLA(
        embodiment='libero',
        model='qwen3_8_27b',
        base_url='http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1',
        action_parse_retries=1,
        max_retries=0,
        save_cot_traces=True,
    )
    assert vla.base_url == 'http://127.0.0.1:8001/v1'

    calls = {'count': 0}

    def fake_urlopen(request, timeout=None):
        calls['count'] += 1
        reply = _chat_completion(
            '',
            reasoning='Runaway thinking truncated before json block...',
        )
        raw = json.dumps(reply).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    pos = np.array([0.05, -0.02, 0.25], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grip = np.array([0.03, -0.03], dtype=np.float64)

    act = vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the cream cheese',
        reset_history=True,
    )
    assert calls['count'] == 2  # initial + 1 action_parse_retries
    assert act.shape == (1, 1, 7)
    assert np.allclose(act.numpy(), 0.0)

    # Subsequent step in same episode holds position without extra HTTP calls.
    act2 = vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the cream cheese',
        reset_history=False,
    )
    assert calls['count'] == 2
    assert np.allclose(act2.numpy(), 0.0)

    rec = vla.on_eval_episode_end(
        task_id=1,
        trial_id=0,
        task_description='pick up the cream cheese',
        task_suite_name='libero_object',
        success=False,
        steps=2,
        duration_seconds=4.0,
        video_path=None,
        run_dir=str(tmp_path / 'run'),
    )
    assert rec is not None
    assert rec['turns'][0]['controller_outcome'] == 'parse_exhausted'
    assert 'Runaway thinking' in rec['turns'][0]['reasoning']


def test_pear_configs_remove_8192_truncation_and_fast_fail_greedy_length(
        monkeypatch):
    from mmengine.config import Config

    monkeypatch.delenv('PEAR_MAX_OUTPUT_TOKENS', raising=False)
    monkeypatch.delenv('PEAR_RESPONSE_BUDGET', raising=False)
    monkeypatch.delenv('PEAR_MAX_MODEL_LEN', raising=False)
    for cfg_rel, expected_budget in (
        ('configs/pear/qwen3_8_27b_pear_libero_inference.py', 65536),
        ('configs/pear/qwen3_8_27b_pear_fast_libero_10_inference.py', 65536),
        ('configs/pear/qwen3_8_27b_pear_robodojo_inference.py', 256000),
    ):
        cfg = Config.fromfile(cfg_rel)
        assert cfg.inference_model['max_output_tokens'] is None
        assert cfg.inference_model['response_budget'] == expected_budget
        assert cfg.inference_model['request_timeout'] == 1200.0
    rd_cfg = Config.fromfile(
        'configs/pear/qwen3_8_27b_pear_robodojo_inference.py')
    assert rd_cfg.inference_model['max_model_len'] == 260096

    monkeypatch.setenv('PEAR_MAX_OUTPUT_TOKENS', '32768')
    monkeypatch.setenv('PEAR_RESPONSE_BUDGET', '0')
    cfg_override = Config.fromfile(
        'configs/pear/qwen3_8_27b_pear_libero_inference.py')
    assert cfg_override.inference_model['max_output_tokens'] == 32768
    assert cfg_override.inference_model['response_budget'] == 0

    # max_output_tokens <= 0 normalizes to None, omits max_tokens in payload,
    # records finish_reason, and skips pointless retries on greedy length cap.
    vla = PearVLA(
        embodiment='libero',
        temperature=0.0,
        max_output_tokens=0,
        action_parse_retries=3,
        max_retries=0,
        save_cot_traces=False,
    )
    assert vla.max_output_tokens is None

    captured = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode('utf-8')))
        reply = _chat_completion(
            '',
            reasoning='Deterministic greedy decode hit server max_model_len',
        )
        reply['choices'][0]['finish_reason'] = 'length'
        raw = json.dumps(reply).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    pos = np.array([0.05, -0.02, 0.25], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grip = np.array([0.03, -0.03], dtype=np.float64)

    act = vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the alphabet soup',
        reset_history=True,
    )
    assert len(captured) == 1
    assert 'max_tokens' not in captured[0]
    assert 'max_completion_tokens' not in captured[0]
    assert vla.last_response_metadata['finish_reason'] == 'length'
    assert np.allclose(act.numpy(), 0.0)


def test_pear_mtp_draft_builder_and_vllm_serve_launcher(tmp_path):
    import torch
    from safetensors.torch import save_file

    from fluxvla.models.vlas.pear_vllm_kernels import (
        WORKER_EXTENSION_CLS, build_pear_vllm_serve_command,
        build_pear_vllm_serve_env, prepare_pear_mtp_draft,
        validate_pear_mtp_draft_dir)

    target_dir = tmp_path / 'Qwen3.8-27B-PEAR'
    target_dir.mkdir()
    embed_shard = 'model-00001-of-00018.safetensors'
    lm_head_shard = 'model-00018-of-00018.safetensors'
    save_file(
        {'model.language_model.embed_tokens.weight': torch.zeros((4, 8))},
        str(target_dir / embed_shard),
    )
    save_file(
        {'lm_head.weight': torch.zeros((4, 8))},
        str(target_dir / lm_head_shard),
    )
    (target_dir / 'config.json').write_text(
        json.dumps({
            'architectures': ['Qwen3_5ForConditionalGeneration'],
            'text_config': {
                'hidden_size': 8,
                'mtp_num_hidden_layers': 0,
            },
        }),
        encoding='utf-8',
    )
    (target_dir / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
    (target_dir / 'model.safetensors.index.json').write_text(
        json.dumps({
            'metadata': {},
            'weight_map': {
                'model.language_model.embed_tokens.weight': embed_shard,
                'lm_head.weight': lm_head_shard,
            },
        }),
        encoding='utf-8',
    )

    base_mtp_shard = tmp_path / 'base-model-00018-of-00018.safetensors'
    mtp_tensors = {
        'lm_head.weight':
        torch.ones((4, 8)),
        'mtp.fc.weight':
        torch.zeros((8, 16), dtype=torch.bfloat16),
        'mtp.norm.weight':
        torch.ones((8, ), dtype=torch.bfloat16),
        'mtp.pre_fc_norm_embedding.weight':
        torch.ones((8, ), dtype=torch.bfloat16),
        'mtp.pre_fc_norm_hidden.weight':
        torch.ones((8, ), dtype=torch.bfloat16),
        'mtp.layers.0.input_layernorm.weight':
        torch.ones((8, ), dtype=torch.bfloat16),
        'mtp.layers.0.post_attention_layernorm.weight':
        torch.ones((8, ), dtype=torch.bfloat16),
        'mtp.layers.0.mlp.down_proj.weight':
        torch.zeros((8, 16), dtype=torch.bfloat16),
        'mtp.layers.0.mlp.gate_proj.weight':
        torch.zeros((16, 8), dtype=torch.bfloat16),
        'mtp.layers.0.mlp.up_proj.weight':
        torch.zeros((16, 8), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.k_norm.weight':
        torch.ones((4, ), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.k_proj.weight':
        torch.zeros((4, 8), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.o_proj.weight':
        torch.zeros((8, 8), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.q_norm.weight':
        torch.ones((4, ), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.q_proj.weight':
        torch.zeros((16, 8), dtype=torch.bfloat16),
        'mtp.layers.0.self_attn.v_proj.weight':
        torch.zeros((4, 8), dtype=torch.bfloat16),
    }
    assert sum(k.startswith('mtp.') for k in mtp_tensors) == 15
    save_file(mtp_tensors, str(base_mtp_shard))

    draft_dir = prepare_pear_mtp_draft(
        target_model=target_dir,
        output_dir=tmp_path / 'Qwen3.8-27B-PEAR-mtp-draft',
        mtp_source=base_mtp_shard,
    )
    assert validate_pear_mtp_draft_dir(draft_dir) is True
    draft_cfg = json.loads(
        (draft_dir / 'config.json').read_text(encoding='utf-8'))
    assert draft_cfg['text_config']['mtp_num_hidden_layers'] == 1
    assert draft_cfg['head_dtype'] == 'float32'
    draft_index = json.loads(
        (draft_dir /
         'model.safetensors.index.json').read_text(encoding='utf-8'))
    assert (draft_index['weight_map']['mtp.fc.weight'] == 'mtp.safetensors')
    assert set(draft_index['weight_map'].values()) == {'mtp.safetensors'}

    env = build_pear_vllm_serve_env({})
    assert env['VLLM_USE_V2_MODEL_RUNNER'] == '1'
    assert env['VLLM_GDN_DECODE_KERNEL'] == 'cuda'
    assert env['VLLM_ALLREDUCE_USE_FLASHINFER'] == '0'

    cmd = build_pear_vllm_serve_command(
        model=str(target_dir),
        mtp_draft_dir=str(draft_dir),
        num_speculative_tokens=3,
        enable_custom_kernels=True,
    )
    assert '--worker-extension-cls' in cmd
    assert cmd[cmd.index('--worker-extension-cls') + 1] == WORKER_EXTENSION_CLS
    spec_cfg = json.loads(cmd[cmd.index('--speculative-config') + 1])
    assert spec_cfg == {
        'method': 'mtp',
        'model': str(draft_dir),
        'num_speculative_tokens': 3,
        'use_local_argmax_reduction': True,
    }
    comp_cfg = json.loads(cmd[cmd.index('--compilation-config') + 1])
    assert comp_cfg == {'cudagraph_mode': 'FULL_AND_PIECEWISE'}


def test_pear_episode_response_budget_and_non_retrying_timeout(monkeypatch):
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    grip = np.array([0.04, -0.04], dtype=np.float64)

    # 1) Episode response_budget deducts completion_tokens across turns and
    # stops immediately without action_parse_retries when length hits budget.
    vla = PearVLA(
        embodiment='libero',
        temperature=1.0,
        max_output_tokens=None,
        response_budget=1000,
        action_parse_retries=2,
        max_retries=3,
        save_cot_traces=False,
    )
    payloads = []
    replies = iter([
        {
            'id':
            'turn-1',
            'model':
            'qwen3_8_27b',
            'choices': [{
                'index': 0,
                'finish_reason': 'stop',
                'message': {
                    'role':
                    'assistant',
                    'reasoning':
                    'short thought',
                    'content': ('```json\n'
                                '{"arm": {"x": 5.0, "y": 0.0, "z": 0.0, '
                                '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
                                '"gripper": {"width": 0.0}}\n```'),
                },
            }],
            'usage': {
                'prompt_tokens': 600,
                'completion_tokens': 350,
            },
        },
        {
            'id':
            'turn-2-budget-exhausted',
            'model':
            'qwen3_8_27b',
            'choices': [{
                'index': 0,
                'finish_reason': 'length',
                'message': {
                    'role': 'assistant',
                    'reasoning': 'cyclic thought hitting remaining 650 budget',
                    'content': '',
                },
            }],
            'usage': {
                'prompt_tokens': 950,
                'completion_tokens': 650,
            },
        },
    ])

    def fake_urlopen(request, timeout=None):
        payloads.append(json.loads(request.data.decode('utf-8')))
        raw = json.dumps(next(replies)).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the alphabet soup',
        episode_id='ep-budget',
        reset_history=True,
    )
    assert payloads[0]['max_tokens'] == 1000

    # Reach +5cm goal and settle to trigger Turn 2.
    goal_pos = np.array([0.05, 0.0, 1.0], dtype=np.float64)
    for _ in range(2):
        act_t2 = vla.predict_action(
            images=[img, img],
            image_names=['agentview', 'wrist'],
            eef_pos=goal_pos,
            eef_quat=quat,
            gripper_qpos=grip,
            task_description='pick up the alphabet soup',
            episode_id='ep-budget',
            reset_history=False,
        )
    # Turn 2 gets remaining budget (1000 - 350 = 650) and does NOT retry!
    assert len(payloads) == 2
    assert payloads[1]['max_tokens'] == 650
    assert np.allclose(act_t2.numpy(), 0.0)

    # 2) Read TimeoutError never retries max_retries times and cleanly marks
    # only the timed-out episode as parse_exhausted instead of crashing eval.
    timeout_calls = {'count': 0}

    def timeout_urlopen(request, timeout=None):
        timeout_calls['count'] += 1
        raise urllib.error.URLError(TimeoutError('timed out'))

    monkeypatch.setattr(urllib.request, 'urlopen', timeout_urlopen)
    act_to = vla.predict_action(
        images=[img, img],
        image_names=['agentview', 'wrist'],
        eef_pos=pos,
        eef_quat=quat,
        gripper_qpos=grip,
        task_description='pick up the alphabet soup',
        episode_id='ep-timeout',
        reset_history=True,
    )
    assert timeout_calls['count'] == 1
    assert vla.last_response_metadata['finish_reason'] == 'timeout'
    assert np.allclose(act_to.numpy(), 0.0)


def test_pear_robodojo_closed_loop_controller_and_eval_runner(tmp_path):
    import importlib.util
    import types

    import torch

    from fluxvla.models.vlas.pear_controllers import (
        PearRobodojoClosedLoopController, PearRobodojoMotionController)

    spec = importlib.util.spec_from_file_location(
        'eval_pear_robodojo_mod',
        str(
            Path(__file__).resolve().parents[2] / 'scripts' /
            'eval_pear_robodojo.py'),
    )
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    # 1) Manifest loading & result aggregation across pickup + align splits
    manifest = tmp_path / 'pickup_align_sample.json'
    manifest.write_text(
        json.dumps([
            {
                'env_args': {
                    'task_name': 'general_pickup',
                    'config_name': 'arx_x5',
                    'layout_set': 0,
                    'layout_id': 3,
                    'random_seed': 0,
                }
            },
            {
                'env_args': {
                    'task_name': 'align_blocks',
                    'config_name': 'arx_x5',
                    'layout_set': 2,
                    'layout_id': 7,
                    'random_seed': 0,
                }
            },
        ]),
        encoding='utf-8',
    )
    loaded = eval_mod.load_robodojo_episodes(manifest)
    assert len(loaded) == 2
    assert loaded[0]['task_group_id'] == 0
    assert loaded[1]['task_group_id'] == 5

    # Official PEAR Cartesian-product range schema (pickup_align_all.json =
    # 328)
    official_manifest = tmp_path / 'pickup_align_all.json'
    official_manifest.write_text(
        json.dumps({
            'env_class':
            'pear.envs.robodojo.env.RoboDojoEnv',
            'data_source':
            'task_name',
            'env': [
                {
                    'task_name': ['general_pickup'],
                    'layout_set': [0],
                    'layout_id': '0-28,30-54',
                    'config_name': ['arx_x5'],
                    'random_seed': [0],
                },
                {
                    'task_name': ['general_pickup'],
                    'layout_set': [1],
                    'layout_id': '0-4,6-54',
                    'config_name': ['arx_x5'],
                    'random_seed': [0],
                },
                {
                    'task_name': ['general_pickup'],
                    'layout_set': [2],
                    'layout_id': '0-54',
                    'config_name': ['arx_x5'],
                    'random_seed': [0],
                },
                {
                    'task_name': ['align_blocks'],
                    'layout_set': [0, 1, 2],
                    'layout_id': '0-54',
                    'config_name': ['arx_x5'],
                    'random_seed': [0],
                },
            ],
        }),
        encoding='utf-8',
    )
    loaded_328 = eval_mod.load_robodojo_episodes(official_manifest)
    assert len(loaded_328) == 328
    assert sum(1 for x in loaded_328
               if x['env_args']['task_name'] == 'general_pickup') == 163
    assert sum(1 for x in loaded_328
               if x['env_args']['task_name'] == 'align_blocks') == 165

    agg = eval_mod.aggregate_robodojo_results(
        [
            {
                'env_args': loaded[0]['env_args'],
                'success': True,
                'end_reason': 'env',
                'num_turns': 8,
                'executed_steps': 64,
                'output_tokens': 2400,
            },
            {
                'env_args': loaded[1]['env_args'],
                'success': False,
                'end_reason': 'env',
                'num_turns': 12,
                'executed_steps': 96,
                'output_tokens': 3600,
            },
        ],
        expected_total=2,
        model='qwen3_8_27b',
    )
    assert agg['overall_episode_success_rate'] == 50.0
    assert agg['mean_task_success_rate'] == 50.0
    assert agg['by_task']['general_pickup']['success_rate'] == 100.0
    assert agg['by_task']['align_blocks']['success_rate'] == 0.0

    triptych = eval_mod.compose_robodojo_triptych({
        'cam_head': {
            'color': np.zeros((481, 641, 3), dtype=np.uint8)
        },
        'cam_left_wrist': {
            'color': np.ones((481, 641, 4), dtype=np.uint8)
        },
        'cam_right_wrist': {
            'color': np.zeros((481, 641, 3), dtype=np.uint8)
        },
    })
    assert triptych.shape[0] % 2 == 0 and triptych.shape[1] % 2 == 0
    assert triptych.shape[2] == 3

    # 2) Closed-loop controller: 32-seed IK filter (2*pi unwrap, elbow bounds,
    # 1.0 rad jump filter, 0.3 rad step clamp) + gripper contact-still stop.
    init_left_tool = PearRobodojoMotionController.world_pose({
        'x': 20.0,
        'y': 15.0,
        'z': 12.0,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 1.57,
    })
    init_right_tool = PearRobodojoMotionController.world_pose({
        'x': 20.0,
        'y': -15.0,
        'z': 12.0,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 1.57,
    })

    class FakePlanner:

        def __init__(self, seeds_fn):
            self.robot_origin_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            self.frame_bias = [0.0, 0.0, 0.0]
            self.active_joints_name = [f'j{i}' for i in range(6)]
            self._seeds_fn = seeds_fn
            self.ik_solver = types.SimpleNamespace(solve_pose=self._solve)

        def _trans_from_world_to_base(self, origin, target):
            return target[:3], target[3:]

        def _build_goal_pose(self, pos, quat):
            return (pos, quat)

        def _build_joint_state(self, cur):
            return cur

        def _solve(self, goal_tool_poses, current_state, return_seeds):
            assert return_seeds == 32
            pos_arr, ok_arr = self._seeds_fn(goal_tool_poses, current_state)
            return types.SimpleNamespace(
                success=torch.tensor(ok_arr),
                js_solution=types.SimpleNamespace(
                    joint_names=self.active_joints_name,
                    position=torch.tensor(pos_arr, dtype=torch.float32),
                ),
            )

    def make_seeds(_goal, cur):
        # Seed 0: inverted elbow (-1.5 rad -> rejected by ELBOW_RANGE_RAD)
        # Seed 1: huge shoulder flip (+1.8 rad -> rejected by IK_JUMP_RAD)
        # Seed 2: valid elbow (0.6 rad) + 2*pi wrap + 0.6 rad jump -> clamped
        # to 0.3
        s0 = cur.copy()
        s0[2] = -1.5
        s1 = cur.copy()
        s1[0] += 1.8
        s2 = cur.copy() + 2.0 * np.pi
        s2[0] += 0.6
        s2[2] = 0.6
        arr = np.zeros((32, 6), dtype=np.float32)
        arr[0], arr[1], arr[2] = s0, s1, s2
        ok = np.zeros(32, dtype=bool)
        ok[:3] = True
        return arr, ok

    class FakeEnv:

        def __init__(self):
            self.end_flag = [False]
            self.unstable_envs = set()
            self.left_robot = types.SimpleNamespace(
                type='target',
                robot_name='left_x5',
                arm_name='left_arm',
                gripper_name='left_gripper',
                entity_origin_pose=[0, 0, 0, 1, 0, 0, 0],
                gripper_scale=(0.0, 0.044),
            )
            self.right_robot = types.SimpleNamespace(
                type='target',
                robot_name='right_x5',
                arm_name='right_arm',
                gripper_name='right_gripper',
                entity_origin_pose=[0, 0, 0, 1, 0, 0, 0],
                gripper_scale=(0.0, 0.044),
            )
            self.joints = {
                'left_x5':
                np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float32),
                'right_x5':
                np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float32),
            }
            self.link_poses = {
                'left_x5':
                PearRobodojoMotionController.link_pose_of_tool(init_left_tool),
                'right_x5':
                PearRobodojoMotionController.link_pose_of_tool(
                    init_right_tool),
            }
            # Left fingers blocked on object at 0.021 m each (= 4.2 cm gap)
            self.fingers = {
                'left_x5': np.array([0.021, 0.021], dtype=np.float32),
                'right_x5': np.array([0.044, 0.044], dtype=np.float32),
            }
            self.actions_taken = []
            self.robot_manager = types.SimpleNamespace(
                robot_list=[self.left_robot, self.right_robot],
                ik_solver={
                    'left_x5': FakePlanner(make_seeds),
                    'right_x5': FakePlanner(make_seeds),
                },
                get_joint=lambda r, idx: [self.joints[r.robot_name].copy()],
                get_real_endpose=lambda r, idx:
                [self.link_poses[r.robot_name].copy()],
                get_end_effector_real_val=lambda r, idx:
                [self.fingers[r.robot_name].copy()],
                process_name=lambda n: n,
            )

        def take_action(self, native_action):
            self.actions_taken.append(native_action)
            self.joints['left_x5'] = native_action['left_arm'].copy()
            # Move left TCP immediately to target (+1 cm x) after step 1
            goal_tool = PearRobodojoMotionController.world_pose({
                'x': 21.0,
                'y': 15.0,
                'z': 12.0,
                'roll': 0.0,
                'pitch': 0.0,
                'yaw': 1.57,
            })
            self.link_poses['left_x5'] = (
                PearRobodojoMotionController.link_pose_of_tool(goal_tool))

        def is_episode_end(self):
            return self.end_flag[0]

    fenv = FakeEnv()
    init_obs = {
        'state': {
            'left_ee_joint_state': [1.0],
            'right_ee_joint_state': [1.0],
        }
    }
    ctrl = PearRobodojoClosedLoopController(
        fenv,
        init_obs,
        target_pose_fn=lambda _eo, _ro, lp: lp,
    )
    # Real measured finger gap: 0.021 + 0.021 m = 4.2 cm
    assert ctrl.state()['left_gripper']['width'] == 4.2
    assert ctrl.state()['right_gripper']['width'] == 8.8

    outcome = ctrl.move({
        'left_arm': {
            'x': 1.0,
            'y': 0.0,
            'z': 0.0,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
        },
        'right_arm': {
            'x': 0.0,
            'y': 0.0,
            'z': 0.0,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
        },
        'left_gripper': {
            'width': -1.0
        },
        'right_gripper': {
            'width': 0.0
        },
    })
    assert outcome == 'reached'
    # Step 1 picked Seed 2 (unwrapped 2*pi) and clamped 0.6 rad jump to 0.3
    # rad!
    assert np.isclose(fenv.actions_taken[0]['left_arm'][0], 0.3, atol=1e-4)
    assert fenv.actions_taken[0]['left_gripper'] == [0.0]
    # Left fingers stayed blocked at 0.021 m -> stopped after
    # GRIP_STILL_STEP_N=3
    assert ctrl.last_steps_executed == 3

    # 3) _PearVLLMHttpClient.query_turn + PearEpisodeSession + PearCotRecorder
    # end-to-end (including parse retry, image UUID cache, and token
    # accounting)
    from PIL import Image

    sys_prompt = eval_mod.pear_protocol.render_pear_system_prompt(
        'Pick up the red cube.',
        environment_prompt=eval_mod.pear_protocol.
        DEFAULT_PEAR_ROBODOJO_ENV_PROMPT,
    )
    session = eval_mod.pear_protocol.PearEpisodeSession(
        system_prompt=sys_prompt)
    http_client = eval_mod._PearVLLMHttpClient(
        base_url='http://127.0.0.1:8000/v1',
        model='qwen3_8_27b',
        response_budget=10000,
        action_parse_retries=1,
        max_retries=0,
    )
    valid_json_block = ('```json\n'
                        '{"left_arm": {"x": 1.0, "y": 0.0, "z": -2.0, '
                        '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
                        '"right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, '
                        '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
                        '"left_gripper": {"width": -1.0}, '
                        '"right_gripper": {"width": 0.0}}\n```')
    sent_bodies = []
    mock_replies = iter([
        # Turn 1 attempt 0: malformed response -> triggers action_parse_retries
        {
            'choices': [{
                'finish_reason': 'stop',
                'message': {
                    'role': 'assistant',
                    'reasoning': 'broken block',
                    'content': 'not json',
                },
            }],
            'usage': {
                'prompt_tokens': 400,
                'completion_tokens': 50
            },
        },
        # Turn 1 attempt 1: valid response
        {
            'choices': [{
                'finish_reason': 'stop',
                'message': {
                    'role': 'assistant',
                    'reasoning': 'Align left gripper over the red cube.',
                    'content': valid_json_block,
                },
            }],
            'usage': {
                'prompt_tokens': 400,
                'completion_tokens': 120,
                'prompt_tokens_details': {
                    'cached_tokens': 100
                },
            },
        },
        # Turn 2: verifies history uses cached UUID (image_url=None on Turn 1)
        {
            'choices': [{
                'finish_reason': 'stop',
                'message': {
                    'role': 'assistant',
                    'reasoning': 'Lift the red cube straight up.',
                    'content': valid_json_block,
                },
            }],
            'usage': {
                'prompt_tokens': 700,
                'completion_tokens': 90,
                'prompt_tokens_details': {
                    'cached_tokens': 520
                },
            },
        },
    ])

    def fake_send(sess, pending_user, *, max_tokens, resend_cached_images):
        msgs = sess.build_messages(
            pending_user,
            image_horizon=None,
            use_image_uuid_cache=True,
            resend_cached_images=resend_cached_images,
            reasoning_field='reasoning',
        )
        sent_bodies.append((max_tokens, msgs))
        return next(mock_replies)

    http_client._send = fake_send
    pil_imgs = [
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        for _ in range(3)
    ]
    t1 = http_client.query_turn(
        session, state=ctrl.state(), images=pil_imgs, schema=ctrl.SCHEMA)
    assert t1['action']['left_arm']['z'] == -2.0
    assert t1['reasoning'] == 'Align left gripper over the red cube.'
    assert session.used_output_tokens == 170
    assert session.used_input_tokens == 800

    t2 = http_client.query_turn(
        session, state=ctrl.state(), images=pil_imgs, schema=ctrl.SCHEMA)
    assert t2['cached_tokens'] == 520
    assert session.used_output_tokens == 260
    assert session.used_input_tokens == 1500
    # Turn 2 request deducted Turn 1's 170 output tokens -> max_tokens == 9830
    assert sent_bodies[-1][0] == 9830
    # Turn 1's historical user turn omits image_url payload via UUID cache
    hist_user_parts = sent_bodies[-1][1][1]['content']
    hist_imgs = [p for p in hist_user_parts if p.get('type') == 'image_url']
    assert len(hist_imgs) == 3 and all(p['image_url'] is None
                                       for p in hist_imgs)

    rd_out = tmp_path / 'rd_out'
    video_name = 'ep000--general_pickup--set0--id0--success=True.mp4'
    mp4 = rd_out / 'rollout_videos' / video_name
    mp4.parent.mkdir(parents=True, exist_ok=True)
    mp4.write_bytes(b'fake-mp4')
    trace = eval_mod.pear_cot_recorder.PearTurnTrace(
        turn_index=1,
        sim_step_start=0,
        state=ctrl.state(),
        reasoning=t1['reasoning'],
        answer=t1['answer'],
        action=t1['action'],
        latency_seconds=t1['latency_seconds'],
        input_tokens=t1['input_tokens'],
        output_tokens=t1['output_tokens'],
        cached_tokens=t1['cached_tokens'],
        sim_steps_executed=3,
        controller_outcome='done',
    )
    eval_mod.pear_cot_recorder.write_pear_episode_artifacts(
        run_dir=str(rd_out),
        cot_subdir='cot_traces',
        link_success_videos=True,
        rebuild_gallery=True,
        task_suite_name='robodojo_pickup_align',
        task_id=0,
        trial_id=0,
        task_description='general_pickup (set 0: In-Distribution)',
        prompt_instruction='Pick up the red cube.',
        system_prompt=sys_prompt,
        model='qwen3_8_27b',
        success=True,
        steps=3,
        duration_seconds=4.2,
        turns=[trace],
        video_path=str(mp4),
        rank=0,
    )
    assert (rd_out / 'pear_eval_viewer.html').is_file()
    assert len(list((rd_out / 'success_videos').glob('*.mp4'))) == 1


def test_pear_multiturn_turn18_context_budget_and_http400_clamp(
        monkeypatch, tmp_path):
    """Regression test for the Turn-18 (num_turns=17) context_length bug."""
    import importlib.util
    import io

    from PIL import Image

    from fluxvla.models.vlas.pear_protocol import (
        PearAssistantTurn, PearEpisodeSession, PearUserTurn,
        parse_vllm_context_length_error)

    # 1) Exact vLLM HTTP 400 error message parser
    real_400 = (
        '{"error":{"message":"This model\'s maximum context length is '
        '260096 tokens. However, you requested 141649 output tokens and '
        'your prompt contains at least 118448 input tokens, for a total '
        'of at least 260097 tokens.","type":"BadRequestError","code":400}}')
    assert parse_vllm_context_length_error(real_400) == (260096, 118448)

    # 2) Simulate a 30-turn RoboDojo episode (P1=820, ~205 user tokens/turn,
    # ~3500 output tokens/turn) with response_budget=256000 &
    # max_model_len=260096.
    # Previously, Turn 18 requested max_tokens = 256000 - 17*3500 = 196500
    # while
    # prompt_tokens = 820 + 17*3500 + 17*205 = 63805 -> 63805 + 196500 = 260305
    # > 260096!
    sess = PearEpisodeSession(system_prompt='robodojo system prompt')
    cur_prompt = 820
    for turn_idx in range(1, 31):
        max_tok, reason = sess.compute_turn_max_tokens(
            response_budget=256000,
            max_output_tokens=None,
            max_model_len=260096,
        )
        assert reason == ''
        assert max_tok is not None and max_tok > 0
        assert cur_prompt + max_tok <= 260096, (
            f'Turn {turn_idx} overflowed: {cur_prompt} + {max_tok} > 260096')
        out_tok = 3500
        sess.record_attempt_usage(cur_prompt, out_tok)
        sess.append_completed_turn(
            PearUserTurn(text='{}', frames=()),
            PearAssistantTurn(content='{}', reasoning='ok'),
            prompt_tokens=cur_prompt,
            completion_tokens=out_tok,
        )
        cur_prompt = cur_prompt + out_tok + 205

    # 3) Reactive HTTP-400 context clamp + replica failover in
    # eval_pear_robodojo
    spec = importlib.util.spec_from_file_location(
        'eval_pear_robodojo_ctx_mod',
        str(
            Path(__file__).resolve().parents[2] / 'scripts' /
            'eval_pear_robodojo.py'),
    )
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    # Global episode_indices filter preserves original episode_index (e.g.
    # ep=23)
    manifest = tmp_path / 'pickup_align_all.json'
    manifest.write_text(
        json.dumps({
            'env_class':
            'pear.envs.robodojo.env.RoboDojoEnv',
            'env': [{
                'task_name': ['general_pickup'],
                'layout_set': [0],
                'layout_id': '0-28,30-54',
                'config_name': ['arx_x5'],
                'random_seed': [0],
            }],
        }),
        encoding='utf-8',
    )
    filtered = eval_mod.load_robodojo_episodes(
        manifest, episode_indices=[5, 23])
    assert [e['episode_index'] for e in filtered] == [5, 23]
    assert filtered[1]['env_args']['layout_id'] == 23

    client = eval_mod._PearVLLMHttpClient(
        base_url='http://127.0.0.1:18000/v1,http://127.0.0.1:18001/v1',
        model='qwen3_8_27b',
        response_budget=256000,
        max_model_len=None,  # force reactive HTTP 400 clamp path
        max_retries=1,
        action_parse_retries=0,
    )
    monkeypatch.setattr(eval_mod.time, 'sleep', lambda _s: None)

    valid_json_block = ('```json\n'
                        '{"left_arm": {"x": 0.0, "y": 0.0, "z": 1.0, '
                        '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
                        '"right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, '
                        '"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
                        '"left_gripper": {"width": 0.0}, '
                        '"right_gripper": {"width": 0.0}}\n```')
    seen_calls = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode('utf-8'))
        seen_calls.append((req.full_url, body['max_tokens']))
        if len(seen_calls) == 1:
            # Primary replica connection refused -> fail over to second replica
            raise urllib.error.URLError('Connection refused')
        if len(seen_calls) == 2:
            # Second replica returns HTTP 400 context overflow -> reactive
            # clamp
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                'Bad Request',
                hdrs=None,
                fp=io.BytesIO(real_400.encode('utf-8')),
            )
        raw = json.dumps({
            'choices': [{
                'finish_reason': 'stop',
                'message': {
                    'role': 'assistant',
                    'reasoning': 'Recovered via clamp.',
                    'content': valid_json_block,
                },
            }],
            'usage': {
                'prompt_tokens': 118448,
                'completion_tokens': 250
            },
        }).encode('utf-8')

        class _Resp:

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw

        return _Resp()

    monkeypatch.setattr(eval_mod.urllib.request, 'urlopen', fake_urlopen)
    schema = {
        'left_arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'right_arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'left_gripper': ('width', ),
        'right_gripper': ('width', ),
    }
    state = {p: {k: 0.0 for k in ks} for p, ks in schema.items()}
    pil_imgs = [
        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        for _ in range(3)
    ]
    sess_http = eval_mod.pear_protocol.PearEpisodeSession(system_prompt='sys')
    out = client.query_turn(
        sess_http, state=state, images=pil_imgs, schema=schema)
    assert out['action']['left_arm']['z'] == 1.0
    assert seen_calls[0][0].startswith('http://127.0.0.1:18000/v1')
    assert seen_calls[1][0].startswith('http://127.0.0.1:18001/v1')
    assert seen_calls[2][1] == 260096 - 118448 - 16


def test_pear_native_policy_executes_one_decision_or_stops(monkeypatch):
    config = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robodojo_inference.py'))
    model = build_vla_from_cfg(config.inference_model)
    dataset = build_dataset_from_cfg(config.eval.dataset)
    state = np.arange(14, dtype=np.float64)
    source = {
        k: np.full((8, 10, 3), i, dtype=np.uint8)
        for i, k in enumerate(config.themis.transport.image_keys)
    }
    batch, _ = dataset(
        dict(source, task_description='pick up the block', pear_state=state))
    batch['episode_id'] = 'case:1'
    values = iter(range(-6, 8))
    action = {
        p: {k: next(values)
            for k in keys}
        for p, keys in PearRobodojoMotionController.SCHEMA.items()
    }
    answer = _chat_completion('```json\n' + json.dumps(action) + '\n```')
    answer['usage'] = dict(prompt_tokens=256, completion_tokens=30)
    calls = []

    def complete(body, *, session):
        calls.append(body['messages'])
        return answer

    monkeypatch.setattr(model._policy, '_post_json', complete)
    predicted = model.predict_action(**batch)
    np.testing.assert_equal(predicted.numpy()[0], [np.arange(-6, 8)])
    content = calls[0][-1]['content']
    assert [c['text'] for c in content if c['type'] == 'text'
            ][1:] == ['[head]', '[left_wrist]', '[right_wrist]']
    assert all(c['image_url']['url'].startswith('data:image/png;base64,')
               for c in content if c['type'] == 'image_url')
    assert json.loads(content[0]['text'].split('\n')[0])['left_gripper'] == {
        'width': 12.0
    }
    model._policy.max_llm_calls = 1
    assert model.predict_action(**batch).reason == 'pear_turn_limit'
    assert len(calls) == 1

    batch['reset_history'] = True
    model._policy.response_budget = 30
    assert model.predict_action(**batch).reason == 'pear_response_budget'
    model._policy.response_budget = 1000
    answer['choices'][0]['message']['content'] = 'unparseable'
    assert model.predict_action(**batch).reason == 'pear_invalid_action'

    # Losing a model endpoint is an infrastructure error, without an action
    # or a scored policy stop.
    monkeypatch.undo()

    def timeout(*args, **kwargs):
        raise TimeoutError('test endpoint timed out')

    monkeypatch.setattr(urllib.request, 'urlopen', timeout)
    with pytest.raises(TimeoutError, match='inference deadline'):
        model.predict_action(**batch)
