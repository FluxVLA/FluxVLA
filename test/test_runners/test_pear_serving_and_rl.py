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
import base64
import importlib.util
import json
import math
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from mmengine import Config
from PIL import Image

from fluxvla.engines import build_runner_from_cfg
from fluxvla.engines.runners.pear_rl_train_runner import (
    _SUPPORTED_ADV_ESTIMATORS, PearRLTrainRunner, compute_pear_image_tokens)
from fluxvla.engines.runners.serving.distributed_server import (
    FluxVLAInferenceServer, _ModelWorker, _PendingPrediction,
    build_evaluation_report_writer_from_config)
from fluxvla.engines.runners.serving.serving_runner import (
    FluxVLAServingRunner, build_serving_runner_from_config)
from fluxvla.models.vlas.pear_vla import PearVLA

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

    cfg = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py'))
    built = build_serving_runner_from_config(cfg, ckpt_path=None, device='cpu')
    assert isinstance(built, FluxVLAServingRunner)
    assert isinstance(built.vla, PearVLA)
    assert built.preserve_episode_history is True


def test_report_writer_allows_empty_ckpt_path(tmp_path):
    cfg = Config.fromfile(
        str(ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py'))
    cfg.themis.server.evaluation_reporting.result_output_dir = str(tmp_path)
    writer = build_evaluation_report_writer_from_config(
        cfg, None, cfg.filename)
    assert cfg.themis.evaluation.episodes_per_task == 1
    assert writer.num_trials_per_task == 1
    assert writer.ckpt_path == ''
    assert writer._ckpt_stem == 'qwen3_8_27b_pear_robolab_inference'
    assert writer._ckpt_name == 'qwen3_8_27b_pear_robolab_inference'


@pytest.mark.parametrize(
    'key',
    ['sticky_episodes', 'checkpoint_required', 'preserve_episode_history'])
def test_pear_rejects_string_flags_before_launch(key):
    from fluxvla.engines.runners.serving.serving_runner import \
        get_server_config

    with pytest.raises(TypeError, match=key):
        get_server_config(dict(server={key: 'False'}))


def test_sticky_routing_requires_episode_identity():
    server = FluxVLAInferenceServer(
        'tcp://127.0.0.1:5555', 'tcp://127.0.0.1:5556', sticky_episodes=True)
    header = dict(request_id='test', policy_seed=0)
    with pytest.raises(ValueError, match='episode_id'):
        server._queue_prediction((), header, b'')
    with pytest.raises(ValueError, match='sequence'):
        server._queue_prediction(
            (), dict(header, episode_id='test', sequence=0), b'')
    assert not server._pending_predictions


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
    server._release_worker(w_a)
    for turn in range(2, 102):
        p_a2.sequence = turn
        assert server._select_worker_for_prediction(p_a2) is w_a
        assert not server._idle_workers
        w_a.prediction = p_a2
        server._release_worker(w_a)
        assert list(server._idle_workers) == [b'w0']
    server._episode_worker_affinity.clear()
    server._idle_workers.append(b'w1')
    with pytest.raises(LookupError, match='Lost worker'):
        server._select_worker_for_prediction(p_a2)
    assert not server._episode_worker_affinity


def apply_pear_length_penalty(rewards: torch.Tensor, lengths: torch.Tensor,
                              coeff: float) -> torch.Tensor:
    """Compute the pinned recipe's success bonus for CPU checks."""
    if coeff is None or not (math.isfinite(float(coeff))
                             and float(coeff) >= 0.0):
        raise ValueError(
            'length_penalty_coeff must be finite and non-negative, got '
            f'{coeff!r}.')
    successes = rewards == 1.0
    if bool((lengths[successes] <= 0).any()):
        raise ValueError(
            'Generated token lengths for successful episodes must be > 0.')
    return torch.where(successes, 1.0 + float(coeff) / lengths.to(rewards),
                       rewards)


def compute_pear_grpo_advantages(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Sequence[Any],
    *,
    adv_estimator: str = 'grpo',
    length_penalty_coeff: float | None = None,
    norm_adv_by_std: bool | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check token advantages with the selected recipe's normalization."""
    if norm_adv_by_std is None:
        norm_adv_by_std = adv_estimator == 'grpo'
    if adv_estimator not in _SUPPORTED_ADV_ESTIMATORS:
        raise ValueError(
            f'Unsupported PEAR adv_estimator {adv_estimator!r}; expected one '
            f'of {_SUPPORTED_ADV_ESTIMATORS}.')
    if token_level_rewards.ndim != 2 or response_mask.ndim != 2:
        raise ValueError(
            'token_level_rewards and response_mask must have shape [B, T].')
    if token_level_rewards.shape != response_mask.shape:
        raise ValueError(
            'token_level_rewards and response_mask shapes must match.')
    bsz = token_level_rewards.shape[0]
    if len(index) != bsz:
        raise ValueError('index length must match batch dimension B.')

    coeff = 0.0
    if adv_estimator == 'grpo_length_penalty':
        if length_penalty_coeff is None:
            raise ValueError(
                'grpo_length_penalty requires length_penalty_coeff.')
        coeff = float(length_penalty_coeff)
        if not (math.isfinite(coeff) and coeff >= 0.0):
            raise ValueError(
                'length_penalty_coeff must be finite and non-negative.')

    rewards = token_level_rewards.float().sum(dim=-1)
    lengths = response_mask.float().sum(dim=-1)
    scores = torch.zeros_like(rewards)

    groups: dict[Any, list[int]] = defaultdict(list)
    for row_idx, group_id in enumerate(index):
        groups[group_id].append(row_idx)

    with torch.no_grad():
        for row_indices in groups.values():
            rows = torch.tensor(
                row_indices, device=rewards.device, dtype=torch.long)
            raw_group = rewards[rows]
            if adv_estimator == 'grpo_length_penalty':
                shaped = apply_pear_length_penalty(raw_group, lengths[rows],
                                                   coeff)
            else:
                shaped = raw_group

            if len(row_indices) == 1:
                # verl uses mean 0 and std 1 for a singleton GRPO group.
                if adv_estimator == 'grpo' and norm_adv_by_std:
                    shaped = shaped / (1.0 + epsilon)
                scores[rows] = shaped
                continue

            centered = shaped - shaped.mean()
            all_succeeded = (
                adv_estimator == 'grpo_length_penalty' and bool(
                    (raw_group == 1.0).all()))
            if norm_adv_by_std and not all_succeeded:
                std = shaped.std()
                if float(std.item()) == 0.0:
                    centered = torch.zeros_like(centered)
                else:
                    centered = centered / (std + float(epsilon))
            scores[rows] = centered

        advantages = scores.unsqueeze(-1) * response_mask.to(scores.dtype)
    return advantages, advantages.clone()


def should_dapo_keep_group(
    rewards: Sequence[float],
    response_mask: torch.Tensor | None = None,
    *,
    adv_estimator: str = 'grpo',
    length_penalty_coeff: float | None = None,
) -> bool:
    """Return True if PEAR's DAPO group filter keeps a finished group."""
    values = [float(v) for v in rewards]
    if len(values) <= 1:
        return True
    if float(np.std(values)) > 0.0:
        return True
    if adv_estimator != 'grpo_length_penalty':
        return False
    if response_mask is None:
        return False
    reward_tensor = torch.tensor(
        values, dtype=torch.float32, device=response_mask.device).unsqueeze(-1)
    pad_rewards = torch.zeros_like(response_mask, dtype=torch.float32)
    pad_rewards[:, :1] = reward_tensor
    advantages, _ = compute_pear_grpo_advantages(
        pad_rewards,
        response_mask,
        index=['group'] * len(values),
        adv_estimator='grpo_length_penalty',
        length_penalty_coeff=length_penalty_coeff,
    )
    return bool(advantages.ne(0).any())


@pytest.mark.parametrize('seed', [0, 17, 2026])
def test_pear_grpo_and_length_penalty_advantages(seed: int):
    torch.manual_seed(seed)
    assert compute_pear_image_tokens(512, 512) == 256
    assert compute_pear_image_tokens(640, 480) == 300

    # Mixed group: 2 successes (lengths 100 vs 400) and 2 failures
    rewards_1d = torch.tensor([1.0, 1.0, 0.0, 0.0])
    lengths_1d = torch.tensor([100.0, 400.0, 200.0, 300.0])
    shaped = apply_pear_length_penalty(rewards_1d, lengths_1d, coeff=5000)
    torch.testing.assert_close(shaped, torch.tensor([51.0, 13.5, 0.0, 0.0]))

    mask = torch.zeros((4, 8), dtype=torch.float32)
    mask[0, :2] = 1.0  # length 2 (shortest)
    mask[1, :8] = 1.0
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
    expected_shaped = 1.0 + 0.5 / mask.sum(dim=1)
    expected_centered = expected_shaped - expected_shaped.mean()
    torch.testing.assert_close(
        adv_lp[:, 0], expected_centered, atol=1e-6, rtol=1e-6)
    assert should_dapo_keep_group(
        [1.0, 1.0, 1.0, 1.0],
        mask,
        adv_estimator='grpo_length_penalty',
        length_penalty_coeff=0.5,
    ) is True
    tok_rewards[2:, 0] = 0.0
    mixed, _ = compute_pear_grpo_advantages(
        tok_rewards,
        mask,
        index=['g0'] * 4,
        adv_estimator='grpo_length_penalty',
        length_penalty_coeff=0.5)
    expected_shaped[2:] = 0.0
    torch.testing.assert_close(mixed[:, 0],
                               expected_shaped - expected_shaped.mean())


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
    checker = tmp_path / 'upstream/3rdparty/verl/scripts/checkout_verl.sh'
    checker.parent.mkdir(parents=True)
    checker.touch()
    runner.cfg['model']['draft_model'] = 'missing'
    with pytest.raises(FileNotFoundError, match='Draft model directory'):
        runner.validate_cfg(runner.cfg, check_paths=True)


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
    assert 'trainer_backend=veomni' in spec['overrides']
    assert 'actor_rollout_ref.actor.veomni.fsdp_size=1' in spec['overrides']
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


def test_pear_robolab_replica_hardware_presets():
    from tools.pear.serve_pear import replica_overrides

    overrides = replica_overrides('custom', 2)
    assert 'actor_rollout_ref.rollout.kernels=null' in overrides
    assert ('actor_rollout_ref.rollout.tensor_model_p'
            'arallel_size=2') in overrides
    assert ('+actor_rollout_ref.rollout.custom.lmcach'
            'e={enable: false}') in overrides
    assert not any('attn_implementation' in item or 'attention_config' in item
                   or 'enforce_eager' in item for item in overrides)
    for gpu, count in [('h100', 4), ('gb300', 2)]:
        overrides = replica_overrides(gpu, count)
        assert any('attn_implementation' in item for item in overrides)
        assert not any('kernels=null' in item for item in overrides)
        assert 'run_sizes.sessions_per_replica=32' in overrides
        assert ('actor_rollout_ref.rollout.standalone_gpu'
                '_memory_utilization=0.85') in overrides
    with pytest.raises(ValueError, match='requires 4'):
        replica_overrides('h100', 2)
    train = Config.fromfile(ROOT / 'configs/pear/rl/stage1_libero.py')
    train.hardware.gpu_arch = 'custom'
    with pytest.raises(ValueError, match='gpu_arch'):
        PearRLTrainRunner(train).run(dry_run=True)


def test_pear_custom_replica_engine_options(monkeypatch):
    from tools.pear.serve_pear import replica_overrides

    options = replica_overrides(
        'custom',
        1,
        sessions=12,
        memory=0.7,
        attention_backend='EXAMPLE',
        enforce_eager=True)
    assert 'run_sizes.sessions_per_replica=12' in options
    assert ('actor_rollout_ref.rollout.standalone_gpu'
            '_memory_utilization=0.7') in options
    assert 'actor_rollout_ref.rollout.enforce_eager=true' in options
    assert any('attention_config={backend: EXAMPLE}' in item
               for item in options)
    with pytest.raises(ValueError, match='custom'):
        replica_overrides('gb300', 2, enforce_eager=True)
    for invalid in (dict(memory=1.1), dict(sessions=0),
                    dict(attention_backend='x,y')):
        with pytest.raises(ValueError):
            replica_overrides('custom', 1, **invalid)
    monkeypatch.setenv('PEAR_RESPONSE_BUDGET', '4096')
    monkeypatch.setenv('PEAR_MAX_MODEL_LEN', '8192')
    options = replica_overrides('h100', 4)
    assert 'data.max_response_length=4096' in options
    assert 'actor_rollout_ref.rollout.max_model_len=8192' in options
    count = 8192 // compute_pear_image_tokens(640, 360)
    assert f'+actor_rollout_ref.rollout.limit_images={count}' in options
    monkeypatch.setenv('PEAR_MAX_MODEL_LEN', '8191')
    with pytest.raises(ValueError, match='budget'):
        replica_overrides('h100', 4)


@pytest.mark.parametrize('command', ['serve', 'rl', 'direct'])
def test_pear_entry_without_cuda(command, tmp_path):
    import os
    import subprocess
    import sys

    if command == 'direct':
        args = [
            str(ROOT / 'scripts/pear_rl_train.py'), '--mode', 'train',
            '--dry-run', '--config',
            str(ROOT / PEAR_RL_CONFIGS[1]), '--pear-root',
            str(tmp_path)
        ]
    else:
        args = [str(ROOT / 'scripts/pear_entry.py'), command, '--help']
    result = subprocess.run([sys.executable, *args],
                            cwd=tmp_path,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                            capture_output=True,
                            text=True,
                            timeout=60)
    assert result.returncode == 0, result.stderr
    if command == 'direct':
        assert json.loads(result.stdout)['derived_sizes']['gpu_arch'] == 'h100'
    else:
        assert '--config' in result.stdout


def test_pear_requires_patched_verl_check_before_launch(tmp_path):
    cfg = Config.fromfile(ROOT / 'configs/pear/rl/stage1_libero.py')
    runner = PearRLTrainRunner(
        cfg, pear_root=str(tmp_path), work_dir=str(tmp_path / 'run'))
    with pytest.raises(FileNotFoundError, match='checkout_verl.sh'):
        runner.run()
    assert not (tmp_path / 'run').exists()


def test_pear_rl_validation_rejects_broken_invariants():
    cfg = Config.fromfile(str(ROOT / 'configs/pear/rl/stage1_libero.py'))
    for section, key, value in [('actor', 'fp32_residual', False),
                                ('algorithm', 'filter_groups', {}),
                                ('rollout', 'topk_log_probs', 16)]:
        invalid = cfg.to_dict()
        invalid[section][key] = value
        with pytest.raises(ValueError, match=key):
            PearRLTrainRunner.validate_cfg(invalid)
    cfg.rollout.seqs_per_session = 3
    cfg.rollout.seqs_per_agent_worker = 4
    spec = PearRLTrainRunner(cfg, pear_root='/opt/pear').run(dry_run=True)
    assert spec['derived_sizes']['max_num_seqs'] == 192
    assert 'run_sizes.seqs_per_session=3' in spec['overrides']
    assert 'run_sizes.seqs_per_agent_worker=4' in spec['overrides']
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


@pytest.mark.parametrize('use_actor_dir', [False, True])
def test_pear_export_uses_run_strategy(tmp_path, monkeypatch, use_actor_dir):
    step = tmp_path / 'ckpt' / 'global_step_1'
    actor = step / 'actor'
    base = tmp_path / 'base'
    target = tmp_path / 'export'
    config = tmp_path / 'hydra' / 'launch' / '.hydra' / 'config.yaml'
    actor.mkdir(parents=True)
    base.mkdir()
    config.parent.mkdir(parents=True)
    config.touch()
    calls = []
    monkeypatch.setattr(_export_mod.subprocess, 'run',
                        lambda cmd, **kwargs: calls.append((cmd, kwargs)))
    args = [
        str(actor if use_actor_dir else step),
        str(target), '--pear-root',
        str(tmp_path), '--verl-python', 'verl-python'
    ]
    if use_actor_dir:
        args.extend(['--base-model-dir', str(base)])
    assert _export_mod.main(args) == 0
    command, options = calls.pop()
    assert options['check'] is True
    assert command == [
        'verl-python', '-m', 'pear.utils.model_merger', '--config',
        str(config), *(['--base-model', str(base)] if use_actor_dir else []),
        'merge', '--trust-remote-code', '--local_dir',
        str(actor), '--target_dir',
        str(target)
    ]
    target.mkdir()
    (target / 'config.json').touch()
    with pytest.raises(FileExistsError):
        _export_mod.main(args)
    assert not calls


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
    assert '+algorithm.length_penalty_coeff=5000.0' in out['overrides']
    assert 'algorithm.norm_adv_by_std_in_grpo=false' in out['overrides']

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


@pytest.mark.parametrize('embodiment,benchmark,task', [
    ('robolab', 'robolab', 'BananaInBowlTask'),
])
def test_pear_partial_report_uses_the_scheduled_inventory(
        tmp_path, embodiment, benchmark, task):
    cfg = Config.fromfile(
        str(ROOT / f'configs/pear/qwen3_8_27b_pear_{embodiment}_inference.py'))
    cfg.themis.server.evaluation_reporting.result_output_dir = str(tmp_path)
    writer = build_evaluation_report_writer_from_config(
        cfg, None, cfg.filename)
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
            episodes_per_task_by_task={task: 2},
            tasks=[
                dict(
                    task_id=task,
                    task_index=0,
                    metadata=dict(benchmark=benchmark))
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
    assert report['suite_stats'][benchmark]['total_trials'] == 0
    assert report['overall']['unscored_episodes'] == 0
    assert not report['task_results']
    journal = Path(response['run_dir']) / 'events.jsonl'
    start, end = map(json.loads, journal.read_text().splitlines())
    assert start['payload']['episodes_per_task_by_task'] == {task: 2}
    assert end['payload']['status'] == 'interrupted'


@pytest.mark.parametrize('with_success', [True, False])
def test_pear_counts_protocol_and_control_failures(tmp_path, with_success):
    cfg = Config.fromfile(ROOT /
                          'configs/pear/qwen3_8_27b_pear_robolab_inference.py')
    cfg.themis.server.evaluation_reporting.result_output_dir = str(tmp_path)
    writer = build_evaluation_report_writer_from_config(
        cfg, None, cfg.filename)
    timestamp = '2026-10-10T00:00:00+00:00'
    outcomes = [
        ('policy_blocked',
         dict(policy_stop=dict(status='blocked', reason='budget'))),
        ('policy_failed',
         dict(
             policy_stop=dict(status='failed', reason='pear_invalid_action'))),
        ('terminated', dict(env_end_reason='physics_diverged')),
    ]
    if with_success:
        outcomes.append(('success',
                         dict(
                             native_frozen=True,
                             native_result=dict(success=True, step=1))))
    count = len(outcomes)

    def send(seq, kind, **payload):
        reply = writer.process_event(kind, str(seq), 'test', seq, payload)
        assert reply['accepted'], reply
        return Path(reply['run_dir'])

    send(
        1,
        'run_start',
        schema_version='1.0',
        run_name='test',
        base_seed=0,
        episodes_per_task=count,
        max_episode_steps=20,
        total_tasks=1,
        total_episodes=count,
        tasks=[dict(task_id='pick', task_index=0)])
    for index, (reason, info) in enumerate(outcomes):
        identity = dict(
            task_id='pick',
            episode_index=index,
            policy_seed=0,
            environment_seed=None,
            environment_case_index=None)
        send(2 + 2 * index, 'episode_start', started_at=timestamp, **identity)
        send(
            3 + 2 * index,
            'episode_end',
            success=reason == 'success',
            episode_return=0.,
            steps=1,
            duration_s=1.,
            model_calls=1,
            completed_episodes=index + 1,
            total_episodes=count,
            termination_reason=reason,
            info=info,
            **identity)
    root = send(
        2 + 2 * count,
        'run_end',
        status='finished',
        duration_s=1.,
        completed_episodes=count,
        total_episodes=count,
        finished_at=timestamp)
    report = json.loads((root / 'summary.json').read_text())
    progress = json.loads((root / 'rank_progress/rank0.json').read_text())
    assert progress['unscored_episodes'] == 0
    assert report['overall']['unscored_episodes'] == 0
    assert report['suite_stats']['robolab']['total_trials'] == count
    assert report['overall']['average_success_rate'] == (25 if with_success
                                                         else 0)


def test_pear_robolab_chat_compatibility_isolates_episodes(monkeypatch):
    config = Config.fromfile(
        ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py')
    assert config.inference_model.use_official_rollout
    assert config.inference_model.reasoning_effort is None
    assert not config.themis.evaluation.environment.reuse_task_environment
    config.inference_model.use_official_rollout = False
    runner = build_serving_runner_from_config(
        config, ckpt_path=None, device='cpu')
    left = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    right = 255 - left
    task = 'Pick up the banana and place it in the bowl'
    state = np.array([11.3, -2.2, 3.6, 0.01, -0.02, 1.25, 7.6])
    obs = dict(
        over_shoulder_left_camera=left,
        wrist_cam=right,
        task_description=task,
        states=state)
    expected_state = dict(
        arm=dict(zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), state[:6])),
        gripper={'width': 7.6})
    response = dict(
        arm=dict(x=0, y=0, z=2, roll=0, pitch=0, yaw=0),
        gripper=dict(width=-1))
    requests = []

    def complete(body, *, session):
        requests.append(body['messages'])
        return dict(choices=[
            dict(
                message=dict(content='```json\n' + json.dumps(response) +
                             '\n```'),
                finish_reason='stop')
        ])

    monkeypatch.setattr(runner.vla._policy, '_post_json', complete)
    for episode, index in [('a', 1), ('b', 1), ('a', 2)]:
        row, _ = runner.predict_action(
            obs,
            unnorm_key='robolab_pear',
            policy_seed=0,
            episode_id=episode,
            sequence=index)
        np.testing.assert_array_equal(row, [[0, 0, 2, 0, 0, 0, -1]])
    assert [[message['role'] for message in call]
            for call in requests] == [['system', 'user'], ['system', 'user'],
                                      ['system', 'user', 'assistant', 'user']]
    assert task in requests[0][0]['content']
    content = requests[0][1]['content']
    texts = [item['text'] for item in content if item['type'] == 'text']
    assert json.loads(texts[0].splitlines()[0]) == expected_state
    assert texts[1:] == ['[over_shoulder]', '[wrist]']
    images = [
        item['image_url']['url'] for item in content
        if item['type'] == 'image_url'
    ]
    assert len(images) == 2
    for encoded, raw in zip(images, (left, right)):
        decoded = Image.open(BytesIO(base64.b64decode(encoded.split(',')[1])))
        expected = Image.fromarray(raw).resize((640, 360),
                                               Image.Resampling.BILINEAR)
        np.testing.assert_array_equal(decoded, expected)
    with pytest.raises(RuntimeError, match='history is missing'):
        runner.predict_action(
            obs,
            unnorm_key='robolab_pear',
            policy_seed=0,
            episode_id='lost',
            sequence=2)


def test_pear_robolab_zmq_launch_without_local_weights(monkeypatch):
    from fluxvla.engines.runners.serving import distributed_server

    entry = importlib.util.spec_from_file_location(
        'distributed_zmq_server', ROOT / 'scripts/distributed_zmq_server.py')
    launcher = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(launcher)
    launched = {}
    monkeypatch.setattr(distributed_server, 'launch_server_task',
                        launched.update)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR'):
        monkeypatch.delenv(key, raising=False)
    config = ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py'
    assert launcher.main(
        ['--config', str(config), '--request-timeout-s', '1500']) == 0
    assert launched['ckpt_path'] is None
    assert launched['device'] == 'cpu'
    assert launched['request_timeout_s'] == 1500


def test_pear_robolab_checks_served_model(tmp_path):
    from fluxvla.models.vlas.pear_robolab_tokens import PearRoboLabTokenRuntime

    check = PearRoboLabTokenRuntime.check_identity
    identity = dict(
        model=str(tmp_path), load_format='auto', max_model_len=260096)
    check(identity, tmp_path, 260096)
    for change in [
            dict(model=str(tmp_path / 'other')),
            dict(load_format='dummy'),
            dict(max_model_len=164096)
    ]:
        with pytest.raises(RuntimeError, match='Unexpected PEAR rollout'):
            check({**identity, **change}, tmp_path, 260096)


def test_pear_robolab_official_rollout_uses_raw_tokens(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from fluxvla.models.vlas import pear_vla

    config = Config.fromfile(
        ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py')
    config.inference_model.response_budget = 9
    config.inference_model.repetition_penalty = 1.2
    config.inference_model.trace_dir = str(tmp_path)
    config.inference_model.rollout_actor = 'test-replica'
    runner = build_serving_runner_from_config(
        config, ckpt_path=None, device='cpu')
    action = dict(
        arm=dict(x=0, y=0, z=2, roll=0, pitch=0, yaw=0),
        gripper=dict(width=-1))
    token_calls = []

    class TokenRuntime:

        def __init__(self, **kwargs):
            assert kwargs['actor_name'] == 'test-replica'
            self.builder = self
            self.tokenizer = self

        def build_initial_tokens(self, messages, *, tools, images):
            assert len(images) == 2
            assert len(messages) == 2 and not tools
            return [1, 2, 3]

        def merge_context_tokens(self, previous, messages, ids, *, tools):
            assert messages[-1]['role'] == 'user'
            assert previous[-1]['role'] == 'assistant'
            return SimpleNamespace(token_ids=[*ids, 6, 7, 8])

        def merge_assistant_tokens(self, ids, output):
            return SimpleNamespace(token_ids=[*ids, *output])

        def decode(self, ids):
            fence = chr(96) * 3
            return f'</think>\n{fence}json\n{json.dumps(action)}\n{fence}\nend'

        def generate(self, ids, images, params):
            assert params['repetition_penalty'] == 1.2
            token_calls.append(
                (ids.copy(), [image.getpixel((0, 0))[0]
                              for image in images], dict(params)))
            return [4, 5], 'length' if len(token_calls) == 4 else 'completed'

    monkeypatch.setattr(pear_vla, 'PearRoboLabTokenRuntime', TokenRuntime)

    def predict(episode, sequence, value):
        obs = dict(
            over_shoulder_left_camera=np.full((4, 6, 3), value, np.uint8),
            wrist_cam=np.full((4, 6, 3), value + 1, np.uint8),
            task_description='Pick up the banana and place it in the bowl',
            states=np.array([1., 2., 3., 0., 0., 0., 8.]),
        )
        return runner.predict_action(
            obs,
            unnorm_key='robolab_pear',
            policy_seed=0,
            episode_id=episode,
            sequence=sequence)[0]

    for episode, index, value in [('a', 1, 10), ('b', 1, 20), ('a', 2, 30)]:
        np.testing.assert_array_equal(
            predict(episode, index, value), [[0, 0, 2, 0, 0, 0, -1]])
    assert [(ids, images, params['max_tokens'])
            for ids, images, params in token_calls] == [
                ([1, 2, 3], [10, 11], 9),
                ([1, 2, 3], [20, 21], 9),
                ([1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 30, 31], 4),
            ]
    assert predict('a', 3, 40).reason == 'budget'
    assert len(token_calls) == 3
    stop = predict('c', 1, 50)
    assert (stop.status, stop.reason) == ('blocked', 'context_length')
    call_dir, = tmp_path.glob('*/call_0001')
    saved = json.loads((call_dir / 'request.json').read_text())
    assert saved['messages'][0]['role'] == 'system'
    assert saved['messages'][0]['content']
    assert pear_vla.OpenAITraceWriter._observation_text(saved).startswith(
        '{"arm":')
    for index, name in enumerate(('over_shoulder', 'wrist')):
        with Image.open(call_dir / f'image_{index:02d}_{name}.png') as frame:
            assert frame.getpixel((0, 0))[0] == 10 + index


@pytest.mark.themis
def test_pear_robolab_themis_wire_roundtrip(monkeypatch):
    from fluxthemis.engines.runners.config import \
        load_distributed_evaluation_config
    from fluxthemis.engines.utils import (build_environment_from_cfg,
                                          build_policy_client_from_cfg)
    from fluxthemis.environments.sim.robolab import load_control_backend
    from fluxthemis.structures import PolicyStop, TaskSpec

    from fluxvla.engines.runners.serving.distributed_server import \
        _encode_prediction_payload
    from fluxvla.engines.runners.serving.zmq_protocol import (decode_frame,
                                                              decode_header)

    path = ROOT / 'configs/pear/qwen3_8_27b_pear_robolab_inference.py'
    evaluation = load_distributed_evaluation_config(str(path))
    env = build_environment_from_cfg(evaluation['environment'])
    assert env.control_mode == 'abs_ik' and env.num_envs == 1
    assert load_control_backend(
        env.control_backend).__name__ == ('PearRoboLabController')
    client = build_policy_client_from_cfg(evaluation['policy_client'])
    config = Config.fromfile(path)
    config.inference_model.use_official_rollout = False
    runner = build_serving_runner_from_config(
        config, ckpt_path=None, device='cpu')
    action = dict(
        arm=dict(x=1, y=-2, z=3, roll=0, pitch=0, yaw=0),
        gripper=dict(width=-1))
    replies = iter(['```json\n' + json.dumps(action) + '\n```', 'invalid'])

    def complete(body, *, session):
        return dict(choices=[
            dict(message=dict(content=next(replies)), finish_reason='stop')
        ])

    def request(header, payload):
        header = decode_header(header)
        prediction, elapsed = runner.predict_action(
            decode_frame(payload),
            unnorm_key=header['unnorm_key'],
            policy_seed=header['policy_seed'],
            episode_id=header['episode_id'],
            sequence=header['sequence'])
        return (dict(
            type='predict_response',
            ok=True,
            request_id=header['request_id'],
            inference_time_s=elapsed),
                _encode_prediction_payload(prediction, {}))

    monkeypatch.setattr(runner.vla._policy, '_post_json', complete)
    monkeypatch.setattr(client.transport, 'request', request)
    monkeypatch.setattr(client.transport, '_server_deployment_id', 'cpu')
    client.reset(TaskSpec('BananaInBowlTask'), episode_index=0, policy_seed=0)
    obs = dict(
        over_shoulder_left_camera=np.zeros((8, 8, 3), np.uint8),
        wrist_cam=np.ones((8, 8, 3), np.uint8),
        states=np.zeros(7))
    context = dict(task_description='Put the banana in the bowl')
    first = client.predict_action(obs, context)
    np.testing.assert_array_equal(first.actions, [[1, -2, 3, 0, 0, 0, -1]])
    second = client.predict_action(obs, context)
    assert isinstance(second, PolicyStop)
    assert second.reason == 'pear_invalid_action'
