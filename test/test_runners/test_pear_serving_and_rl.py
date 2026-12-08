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
import importlib.util
import json
from collections import OrderedDict, deque
from pathlib import Path

import pytest
import torch
from mmengine import Config

from fluxvla.engines import build_runner_from_cfg
from fluxvla.engines.runners.pear_rl_train_runner import (
    PearRLTrainRunner, apply_pear_length_penalty, compute_pear_grpo_advantages,
    compute_pear_image_tokens, should_dapo_keep_group)
from fluxvla.engines.runners.serving.distributed_server import (
    FluxVLAInferenceServer, _ModelWorker, _PendingPrediction)
from fluxvla.engines.runners.serving.evaluation_report_writer import \
    FluxVLAEvaluationReportWriter
from fluxvla.engines.runners.serving.serving_runner import (
    FluxVLAServingRunner, build_serving_runner_from_config)

ROOT = Path(__file__).resolve().parents[2]
PEAR_RL_CONFIGS = (
    'configs/pear/rl/default.py',
    'configs/pear/rl/stage1_libero.py',
    'configs/pear/rl/stage2_libero.py',
    'configs/pear/rl/stage3_libero_robodojo.py',
    'configs/pear/rl/length_penalty_fast.py',
)

_train_spec = importlib.util.spec_from_file_location(
    'pear_rl_train', ROOT / 'scripts/pear_rl_train.py')
_train_mod = importlib.util.module_from_spec(_train_spec)
_train_spec.loader.exec_module(_train_mod)

_export_spec = importlib.util.spec_from_file_location(
    'pear_rl_export', ROOT / 'scripts/pear_rl_export.py')
_export_mod = importlib.util.module_from_spec(_export_spec)
_export_spec.loader.exec_module(_export_mod)


class _DummyStatefulHostedVLA(torch.nn.Module):
    requires_checkpoint = False
    stateful_episode = True

    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []

    def predict_action(self, **kwargs):
        self.calls.append(dict(kwargs))
        return torch.ones((1, 4, 16), dtype=torch.float32)


def test_serving_runner_checkpoint_free_and_episode_forwarding():
    dummy_vla = _DummyStatefulHostedVLA()
    runner = FluxVLAServingRunner(
        vla=dummy_vla,
        dataset=lambda obs: {'task_description': obs.get('task', '')},
        device='cpu',
        enable_mixed_precision=False,
        model_outputs_environment_actions=True,
        preserve_episode_history=True,
    )
    actions0, _ = runner.predict_action(
        {'task': 'align blocks'},
        unnorm_key='',
        policy_seed=0,
        episode_id='ep-42',
        sequence=1,
    )
    actions1, _ = runner.predict_action(
        {'task': 'align blocks'},
        unnorm_key='',
        policy_seed=0,
        episode_id='ep-42',
        sequence=2,
    )
    assert actions0.shape == (4, 16)
    assert actions1.shape == (4, 16)
    assert dummy_vla.calls[0]['episode_id'] == 'ep-42'
    assert dummy_vla.calls[0]['reset_history'] is True
    assert dummy_vla.calls[1]['episode_id'] == 'ep-42'
    assert dummy_vla.calls[1]['reset_history'] is False

    # Checkpoint-free RoboDojo config builds cleanly without ckpt_path!
    cfg = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robodojo_inference.py'))
    built = build_serving_runner_from_config(cfg, ckpt_path=None, device='cpu')
    assert isinstance(built, FluxVLAServingRunner)
    assert built.preserve_episode_history is True


def test_report_writer_allows_empty_ckpt_path(tmp_path):
    cfg = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robodojo_inference.py'))
    writer = FluxVLAEvaluationReportWriter(
        result_root=tmp_path,
        config_path=str(ROOT /
                        'configs/pear/qwen3_8_27b_pear_robodojo_inference.py'),
        ckpt_path=None,
        eval_config=cfg['eval'],
    )
    assert writer.ckpt_path == ''
    assert writer._ckpt_stem == 'qwen3_8_27b_pear_robodojo_inference'
    assert writer._ckpt_name == 'qwen3_8_27b_pear_robodojo_inference'


def test_sticky_episode_routing_pins_same_episode_without_head_of_line_block():
    server = FluxVLAInferenceServer.__new__(FluxVLAInferenceServer)
    server.sticky_episodes = True
    w_a = _ModelWorker(
        identity=b'w0',
        worker_id='w0',
        node_id='n0',
        device='cpu',
        is_ready=True)
    w_b = _ModelWorker(
        identity=b'w1',
        worker_id='w1',
        node_id='n0',
        device='cpu',
        is_ready=True)
    server._workers = {b'w0': w_a, b'w1': w_b}
    server._idle_workers = deque([b'w0', b'w1'])
    server._episode_worker_affinity = OrderedDict()

    p_a1 = _PendingPrediction(
        route=(b'c', b''),
        request_id='r1',
        policy_seed=0,
        unnorm_key='',
        payload=b'',
        deadline=999.0,
        episode_id='ep-a',
        sequence=1,
    )
    chosen_a1 = server._select_worker_for_prediction(p_a1)
    assert chosen_a1 is w_a
    w_a.prediction = p_a1  # w_a is now busy

    # If ep-a sends turn 2 while w_a is busy, it waits for w_a (returns None),
    # while ep-b turn 1 still routes to idle w_b immediately!
    p_a2 = _PendingPrediction(
        route=(b'c', b''),
        request_id='r2',
        policy_seed=0,
        unnorm_key='',
        payload=b'',
        deadline=999.0,
        episode_id='ep-a',
        sequence=2,
    )
    assert server._select_worker_for_prediction(p_a2) is None

    p_b1 = _PendingPrediction(
        route=(b'c', b''),
        request_id='r3',
        policy_seed=0,
        unnorm_key='',
        payload=b'',
        deadline=999.0,
        episode_id='ep-b',
        sequence=1,
    )
    chosen_b1 = server._select_worker_for_prediction(p_b1)
    assert chosen_b1 is w_b

    # Once w_a finishes, ep-a turn 2 routes back to w_a!
    w_a.prediction = None
    server._idle_workers.append(b'w0')
    assert server._select_worker_for_prediction(p_a2) is w_a


@pytest.mark.parametrize('seed', [0, 17, 2026])
def test_pear_grpo_and_length_penalty_advantages(seed: int):
    torch.manual_seed(seed)
    assert compute_pear_image_tokens(512, 512) == 256
    assert compute_pear_image_tokens(640, 480) == 300

    # Mixed group: 2 successes (lengths 100 vs 400) and 2 failures
    rewards_1d = torch.tensor([1.0, 1.0, 0.0, 0.0])
    lengths_1d = torch.tensor([100.0, 400.0, 200.0, 300.0])
    shaped = apply_pear_length_penalty(rewards_1d, lengths_1d, coeff=0.5)
    torch.testing.assert_close(shaped, torch.tensor([1.0, 0.5, 0.0, 0.0]))

    mask = torch.zeros((4, 8), dtype=torch.float32)
    mask[0, :2] = 1.0  # length 2 (shortest)
    mask[1, :8] = 1.0  # length 8 -> (8/2)**-0.5 = 0.5
    mask[2, :4] = 1.0
    mask[3, :6] = 1.0
    tok_rewards = torch.zeros_like(mask)
    tok_rewards[:, 0] = torch.tensor([1.0, 1.0, 1.0, 1.0])

    # All-success group with varying lengths:
    # standard GRPO zeroes advantages and DAPO drops the group;
    # grpo_length_penalty centers WITHOUT dividing by std and DAPO keeps it!
    adv_grpo, _ = compute_pear_grpo_advantages(
        tok_rewards, mask, index=['g0'] * 4, adv_estimator='grpo')
    assert torch.all(adv_grpo == 0.0)
    assert should_dapo_keep_group(
        [1.0, 1.0, 1.0, 1.0], mask, adv_estimator='grpo') is False

    adv_lp, _ = compute_pear_grpo_advantages(
        tok_rewards,
        mask,
        index=['g0'] * 4,
        adv_estimator='grpo_length_penalty',
        length_penalty_coeff=0.5,
    )
    expected_shaped = torch.tensor(
        [1.0, 0.5, (4.0 / 2.0)**(-0.5), (6.0 / 2.0)**(-0.5)])
    expected_centered = expected_shaped - expected_shaped.mean()
    torch.testing.assert_close(
        adv_lp[:, 0], expected_centered, atol=1e-6, rtol=1e-6)
    assert should_dapo_keep_group(
        [1.0, 1.0, 1.0, 1.0],
        mask,
        adv_estimator='grpo_length_penalty',
        length_penalty_coeff=0.5,
    ) is True


def test_pear_grpo_single_trajectory_keeps_reward():
    reward = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[True, False]])
    advantage, _ = compute_pear_grpo_advantages(
        reward, mask, index=['one'], epsilon=0.1)
    torch.testing.assert_close(advantage, reward / 1.1)


def test_pear_local_checkpoints_survive_launcher_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config.fromfile(str(ROOT / 'configs/pear/rl/length_penalty_fast.py'))
    cfg.model.path = 'actor'
    cfg.model.draft_model = 'draft'
    cfg.runner.resume_from_path = 'resume'
    for folder in ('actor', 'draft', 'resume'):
        (tmp_path / folder).mkdir()
    runner = PearRLTrainRunner(cfg, pear_root=str(tmp_path / 'upstream'))
    overrides = runner.run(dry_run=True)['overrides']
    assert f'actor_rollout_ref.model.path={tmp_path}/actor' in overrides
    assert any(f'speculative_config={{model: {tmp_path}/draft}}' in override
               for override in overrides)
    assert f'trainer.resume_from_path={tmp_path}/resume' in overrides


@pytest.mark.parametrize('rel_cfg', PEAR_RL_CONFIGS)
def test_pear_rl_configs_and_dry_run(rel_cfg: str):
    cfg = Config.fromfile(str(ROOT / rel_cfg))
    runner = build_runner_from_cfg({
        'type': cfg['runner']['type'],
        'cfg': cfg,
        'pear_root': '/opt/pear',
    })
    assert isinstance(runner, PearRLTrainRunner)
    spec = runner.run(dry_run=True)
    sizes = spec['derived_sizes']
    if cfg['stage'] in ('base', 'stage1_libero_gso'):
        assert sizes['max_model_len'] == 164096
        assert sizes['limit_images'] == 641
    else:
        assert sizes['max_model_len'] == 260096
        assert sizes['limit_images'] == 1016
    if cfg['stage'] in ('stage3_libero_robodojo',
                        'stage4_length_penalty_fast'):
        train_arg = next(item for item in spec['overrides']
                         if item.startswith('data.train_files='))
        assert train_arg.count('pickup_align_all.json') == 6
        assert train_arg.count('libero_all.json') == 1


def test_pear_rl_validation_rejects_broken_invariants():
    cfg = Config.fromfile(str(ROOT / 'configs/pear/rl/stage1_libero.py'))
    bad_top_p = cfg.to_dict()
    bad_top_p['rollout']['top_p'] = 0.95
    with pytest.raises(ValueError, match='top_p=1.0'):
        PearRLTrainRunner.validate_cfg(bad_top_p)

    bad_fp32 = cfg.to_dict()
    bad_fp32['rollout']['fp32_modules'] = ['visual']
    with pytest.raises(ValueError, match='A_log'):
        PearRLTrainRunner.validate_cfg(bad_fp32)

    bad_lp = Config.fromfile(
        str(ROOT / 'configs/pear/rl/length_penalty_fast.py')).to_dict()
    bad_lp['algorithm']['length_penalty_coeff'] = None
    with pytest.raises(ValueError, match='length_penalty_coeff'):
        PearRLTrainRunner.validate_cfg(bad_lp)


def test_pear_rl_train_cli_and_consolidated_export(tmp_path, capsys):
    rc = _train_mod.main([
        '--config',
        str(ROOT / 'configs/pear/rl/length_penalty_fast.py'),
        '--pear-root',
        '/opt/pear',
        '--cfg-options',
        'hardware.gpu_arch=gb300',
        '--dry-run',
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out['derived_sizes']['gpu_arch'] == 'gb300'
    assert out['derived_sizes']['tensor_model_parallel_size'] == 2
    assert out['derived_sizes']['tok_per_gpu'] == 69632
    assert '+algorithm.length_penalty_coeff=0.5' in out['overrides']

    # Consolidated export: preserve visual & A_log in float32, cast backbone
    # to bfloat16, strip value_head & mtp, and copy HF metadata
    step_dir = tmp_path / 'global_step_50'
    ckpt_file = step_dir / 'actor/model_state_dict/full_weights.pt'
    ckpt_file.parent.mkdir(parents=True)
    raw_state = {
        'model.language_model.layers.0.linear_attn.A_log':
        torch.randn(4, dtype=torch.float32),
        'model.visual.blocks.0.attn.qkv.weight':
        torch.randn(4, 4, dtype=torch.float32),
        'model.language_model.layers.0.mlp.down_proj.weight':
        torch.randn(4, 4, dtype=torch.float32),
        'model.mtp.head.weight':
        torch.randn(4, 4, dtype=torch.float32),
        'value_head.weight':
        torch.randn(2, 4, dtype=torch.float32),
    }
    torch.save({'model': raw_state}, ckpt_file)

    base_hf = tmp_path / 'base_hf'
    base_hf.mkdir()
    (base_hf / 'config.json').write_text(
        '{"model_type": "qwen3_5"}\n', encoding='utf-8')
    (base_hf / 'chat_template.jinja').write_text(
        '{{ messages }}', encoding='utf-8')

    target_dir = tmp_path / 'exported_hf'
    stats = _export_mod.export_consolidated_pear_checkpoint(
        step_dir, target_dir, base_model_dir=base_hf)
    assert stats == {
        'total_exported': 3,
        'fp32_tensors': 2,
        'cast_tensors': 1,
        'removed_auxiliary': 2,
        'copied_metadata_files': 2,
    }
    from safetensors.torch import load_file
    exported = load_file(str(target_dir / 'model.safetensors'))
    assert exported[
        'model.language_model.layers.0.linear_attn.A_log'].dtype == (
            torch.float32)
    assert exported['model.visual.blocks.0.attn.qkv.weight'].dtype == (
        torch.float32)
    assert exported[
        'model.language_model.layers.0.mlp.down_proj.weight'].dtype == (
            torch.bfloat16)
    assert (target_dir / 'config.json').is_file()
    assert (target_dir / 'chat_template.jinja').is_file()
    with pytest.raises(FileExistsError):
        _export_mod.export_consolidated_pear_checkpoint(step_dir, target_dir)


def test_pear_partial_report_uses_the_scheduled_inventory(tmp_path):
    cfg = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robodojo_inference.py'))
    writer = FluxVLAEvaluationReportWriter(
        result_root=tmp_path,
        config_path=cfg.filename,
        ckpt_path=None,
        eval_config=cfg['eval'])
    writer.process_event(
        'run_start',
        request_id='start',
        run_session_id='partial',
        sequence=1,
        payload=dict(
            schema_version='1.0',
            run_name='partial',
            base_seed=0,
            episodes_per_task=1,
            max_episode_steps=20,
            total_tasks=1,
            total_episodes=2,
            episodes_per_task_by_task={'general_pickup': 2},
            tasks=[
                dict(
                    task_id='general_pickup',
                    task_index=0,
                    metadata=dict(benchmark='pear'))
            ]))
    response = writer.process_event(
        'run_end',
        request_id='end',
        run_session_id='partial',
        sequence=2,
        payload=dict(
            status='interrupted',
            completed_episodes=0,
            total_episodes=2,
            finished_at='2026-10-10T00:00:00+00:00',
            duration_s=0.0))
    report = json.loads(
        (Path(response['run_dir']) / 'summary.json').read_text())
    assert report['completed_episodes'] == 0
    assert report['expected_episodes'] == 2
    assert report['success_rate'] is None
    assert report['tasks']['general_pickup']['expected_episodes'] == 2
