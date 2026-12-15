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
"""Exercise HandsOn E2 inference, camera-frame actions and reporting."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch
from mmengine import Config

from fluxvla.datasets.handson_openwam import (DenormalizeHandsOnOpenWAM,
                                              HandsOnOpenWAMInputs)
from fluxvla.engines import build_vla_from_cfg
from fluxvla.engines.runners.serving.evaluation_report_writer import \
    FluxVLAEvaluationReportWriter
from fluxvla.models.third_party_models.fastwam.modules.action_dit import \
    ActionDiT
from fluxvla.models.third_party_models.fastwam.modules.mot import MoT
from fluxvla.models.third_party_models.fastwam.modules.wan_video_dit import \
    WanVideoDiT
from fluxvla.models.vlas.handson_openwam import (HandsOnOpenWAM,
                                                 HandsOnOpenWAMHead)


def test_native_e2_recipe_builds_before_weights_are_loaded(
        tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    recipe = root / 'configs/openwam/handson_inference.py'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('FLUXVLA_WAM_DIR', str(tmp_path))
    monkeypatch.setenv('OPENWAM_FOUNDATION_DIR', str(tmp_path))
    monkeypatch.delenv('FLUXVLA_WAM_TOKENIZER', raising=False)
    legacy_vocab = tmp_path / 'tokenizer/google/umt5-xxl/spiece.model'
    assert Config.fromfile(recipe).eval.dataset.tokenizer_path == str(
        legacy_vocab)
    monkeypatch.setenv('FLUXVLA_WAM_TOKENIZER', str(tmp_path / 'spiece.model'))
    cfg = Config.fromfile(recipe)
    assert cfg.themis.server.ckpt_path == str(tmp_path / 'model.safetensors')
    assert cfg.eval.dataset.tokenizer_path == str(tmp_path / 'spiece.model')
    assert cfg.inference_model.scheduler_shift == 5.0
    cfg.inference_model.scheduler_shift = 3.0
    vla = build_vla_from_cfg(cfg.inference_model)
    assert isinstance(vla, HandsOnOpenWAM)
    head = vla.vla_head
    assert head.action_expert.action_dim == head.proprio_dim == 80
    assert len(head.video_expert.blocks) == len(
        head.action_expert.blocks) == 30
    assert (vla.action_horizon, vla.frame_window_size,
            vla.num_inference_steps) == (32, 9, 10)
    assert head.video_inference_scheduler.shift == 3.0
    assert all(p.is_meta for p in vla.parameters())
    assert head.action_expert.freqs.device.type == 'cpu'
    assert all(s.device.type == 'cpu' for s in vla.vlm_backbone.vae.scale)


def test_camera_io_uses_distinct_state_and_action_ranges(tmp_path):
    corpus = tmp_path / 'corpus'
    corpus.write_text('pick up the ball\nplace it in the bowl\n' * 10)
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / 'tiny'),
        vocab_size=32,
        hard_vocab_limit=False,
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1)

    def bounds(lo, hi):
        return dict(min=[lo] * 58, max=[hi] * 58)

    stats = tmp_path / 'norm_stats.json'
    stats.write_text(
        json.dumps(dict(state=bounds(-2, 2), actions=bounds(-4, 4))))
    prepare = HandsOnOpenWAMInputs(stats, tmp_path / 'tiny.model')
    views = {
        key: np.full((16, 20, 3), fill, np.uint8)
        for key, fill in [('front', 0), ('wrist_left',
                                         128), ('wrist_right', 255)]
    }
    batch = prepare(
        dict(
            **views,
            state=np.ones(58, np.float32),
            task_description='pick  up the ball'))
    image = batch['image'][0]
    torch.testing.assert_close(image[0, 16, 160], torch.tensor(-1.))
    torch.testing.assert_close(image[0, 300, 80],
                               torch.tensor(128 / 255 * 2 - 1))
    torch.testing.assert_close(image[0, 300, 240], torch.tensor(1.))
    assert batch['lang_tokens'][batch['lang_masks']][-1].item() == 1
    state = batch['proprio'][0]
    active = batch['active_mask']
    assert active.sum() == 58 and state[~active].count_nonzero() == 0
    assert state[0] == 0.5 and state[3] == 1 and state[34] == 0.5
    action = state.repeat(2, 1).numpy()
    action[1, 0] = 1.5
    out = DenormalizeHandsOnOpenWAM(stats)(dict(action=action))
    assert out.shape == (2, 58)
    np.testing.assert_array_equal(out[:, 0], [2., 6.])
    np.testing.assert_array_equal(out[:, 3:9], np.ones((2, 6)))
    assert out[0, 29] == 2. and out[0, 32] == 1.


def test_mutual_flow_scales_unused_slots_with_the_e2_sigmas():
    torch.manual_seed(12)
    common = dict(
        ffn_dim=128,
        text_dim=32,
        freq_dim=16,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=32,
        num_layers=2)
    video = WanVideoDiT(
        hidden_dim=64,
        in_dim=4,
        out_dim=4,
        patch_size=(1, 2, 2),
        has_image_input=False,
        seperated_timestep=True,
        video_attention_mask_mode='first_frame_causal',
        **common)
    action = ActionDiT(hidden_dim=48, action_dim=8, **common)
    head = HandsOnOpenWAMHead(
        video,
        action,
        MoT(dict(video=video, action=action), mot_checkpoint_mixed_attn=False),
        text_dim=32,
        proprio_dim=8,
        video_inference_shift=1.5).eval()
    mask = head._build_mot_attention_mask(12, 4, 4, torch.device('cpu'))
    assert not mask[:4,
                    12:].any() and mask[4:12,
                                        12:].all() and mask[12:, :12].all()
    frame = torch.randn(1, 4, 1, 4, 4)
    ctx = torch.randn(1, 5, 32)
    ctx_mask = torch.tensor([[True, True, False, False, False]])
    active = torch.tensor([True, True, False, True, False, False, True, True])
    proprio = torch.randn(1, 8)
    padding = []

    def capture_padding(module, inputs):
        padding.append(inputs[0][..., ~active].clone())

    with torch.no_grad():
        options = dict(
            action_horizon=4,
            video_latent_shape=(4, 3, 4, 4),
            num_inference_steps=5,
            active_mask=active,
            seed=71)
        with action.action_encoder.register_forward_pre_hook(capture_padding):
            pred = head.predict_action(
                frame, ctx, ctx_mask, proprio=proprio, **options)
        altered = head.predict_action(
            frame, ctx, ctx_mask, proprio=-proprio, **options)
    assert pred.shape == (1, 4, 8) and torch.isfinite(pred).all()
    # At the third call, the five-step grid is at u=0.6 with shift 1.5.
    u = torch.tensor(0.6)
    sigma = 1.5 * u / (1 + 0.5 * u)
    torch.testing.assert_close(padding[2], padding[0] * sigma, rtol=0, atol=0)
    assert pred[..., ~active].count_nonzero() == 0
    assert not torch.allclose(pred[..., active], altered[..., active])


@pytest.mark.parametrize('completed,with_metrics,expected_rate',
                         [(3, True, 50.0), (3, False, 50.0), (1, False, 25.0)])
def test_handson_reports_planned_task_rates(tmp_path, completed, with_metrics,
                                            expected_rate):
    writer = FluxVLAEvaluationReportWriter(
        result_root=tmp_path,
        config_path=tmp_path / 'handson_inference.py',
        ckpt_path=tmp_path / 'model.safetensors',
        eval_config=dict(
            task_suite_name='handson',
            model_family='openwam_e2',
            num_trials_per_task=2),
        report_kind='handson',
        logger=lambda message: None)
    sequence = 0

    def send(event, **payload):
        nonlocal sequence
        sequence += 1
        response = writer.process_event(event, str(sequence), 'session',
                                        sequence, payload)
        assert response['accepted'], response['error']
        return response

    quotas = dict(core=2, transfer=1)
    send(
        'run_start',
        schema_version='1.0',
        run_name='test',
        base_seed=7,
        max_episode_steps=32,
        execute_horizon=16,
        episodes_per_task=2,
        episodes_per_task_by_task=quotas,
        total_tasks=2,
        total_episodes=3,
        tasks=[
            dict(task_id=task, task_index=i) for i, task in enumerate(quotas)
        ])
    episodes = [('core', 0, True), ('core', 1, True), ('transfer', 0, False)]
    for number, (task, index, success) in enumerate(episodes[:completed], 1):
        identity = dict(
            task_id=task,
            episode_index=index,
            episode_id=f'session:{number}',
            policy_seed=7,
            environment_seed=number,
            environment_case_index=index)
        send(
            'episode_start',
            **identity,
            started_at='2026-10-10T00:00:00+00:00')
        send(
            'episode_end',
            **identity,
            success=success,
            episode_return=0,
            steps=21,
            duration_s=1,
            termination_reason='terminated',
            model_calls=2,
            completed_episodes=number,
            total_episodes=3)
    official = dict(
        overall=dict(percent=50.0),
        suites=dict(core=dict(percent=100.0), transfer=dict(percent=0.0)))
    response = send(
        'run_end',
        status='finished' if completed == 3 else 'interrupted',
        completed_episodes=completed,
        total_episodes=3,
        finished_at='2026-10-10T00:00:03+00:00',
        duration_s=3,
        **(dict(metrics=dict(handson=official)) if with_metrics else {}))
    run_dir = Path(response['run_dir'])
    summary = json.loads((run_dir / 'summary.json').read_text())
    assert summary['overall']['average_success_rate'] == expected_rate
    assert summary['task_results']['handson_0']['success_rate'] == (
        100 * min(completed, 2) / quotas['core'])
    if with_metrics:
        assert summary['handson'] == official
    text = (run_dir / 'summary.txt').read_text()
    assert f'Task-macro success rate: {expected_rate:.2f}%' in text
    with (run_dir / 'summary.csv').open() as stream:
        assert [
            'Success Rate (%)', f'{expected_rate:.2f}', f'{expected_rate:.2f}'
        ] in list(csv.reader(stream))
