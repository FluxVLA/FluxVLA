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
# Origin: Modified from mit-han-lab/pear
# Upstream-Ref: 88675f7f3bea834d474fe33d41bb294b1798a1bc
# SPDX-License-Identifier: Apache-2.0
# See fluxvla/models/third_party_models/pear/ for the LICENSE and NOTICE.
"""FluxVLA-native runner and GRPO/DAPO utilities for MIT PEAR Agentic RL."""

from __future__ import annotations
import copy
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..utils.root import RUNNERS

_REQUIRED_FP32_MODULES = ('visual', 'A_log')
_SUPPORTED_ADV_ESTIMATORS = ('grpo', 'grpo_length_penalty')
_SUPPORTED_GPU_ARCHS = ('h100', 'gb300')


def compute_pear_image_tokens(width: int,
                              height: int,
                              patch_size: int = 16,
                              merge_size: int = 2) -> int:
    """Compute Qwen3.x-VL merged visual token count for ``width x height``."""
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError('Image width and height must be positive integers.')
    token_px = int(patch_size) * int(merge_size)
    if token_px <= 0:
        raise ValueError('patch_size * merge_size must be positive.')
    cols = (int(width) + token_px // 2) // token_px
    rows = (int(height) + token_px // 2) // token_px
    return cols * rows


def apply_pear_length_penalty(rewards: torch.Tensor, lengths: torch.Tensor,
                              coeff: float) -> torch.Tensor:
    """Shape group outcome rewards by PEAR's length penalty.

    Matches ``mit-han-lab/pear``'s ``apply_length_penalty``: exact successes
    (``reward == 1.0``) become ``max(1, L / L_min_success) ** -coeff`` while
    non-success rewards remain unchanged.
    """
    if coeff is None or not (math.isfinite(float(coeff))
                             and float(coeff) >= 0.0):
        raise ValueError(
            'length_penalty_coeff must be finite and non-negative, got '
            f'{coeff!r}.')
    coeff_val = float(coeff)
    successes = rewards == 1.0
    if not bool(successes.any()):
        return rewards.clone()
    lengths_f = lengths.to(rewards.dtype)
    shortest = lengths_f[successes].min()
    if float(shortest.item()) <= 0.0:
        raise ValueError(
            'Generated token lengths for successful episodes must be > 0.')
    scaled = (lengths_f / shortest).clamp(min=1.0)**(-coeff_val)
    return torch.where(successes, scaled, rewards)


def compute_pear_grpo_advantages(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Sequence[Any],
    *,
    adv_estimator: str = 'grpo',
    length_penalty_coeff: float | None = None,
    norm_adv_by_std: bool = True,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PEAR GRPO or ``grpo_length_penalty`` token advantages.

    Under ``grpo_length_penalty``, groups with at least one failure are
    normalized by group std, whereas all-success groups (differing by length
    alone) are centered on their mean without dividing by std.
    """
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


def _as_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, 'to_dict'):
        return copy.deepcopy(cfg.to_dict())
    if isinstance(cfg, Mapping):
        return {
            str(k): _as_dict(v) if isinstance(v, Mapping) else copy.deepcopy(v)
            for k, v in cfg.items()
        }
    raise TypeError(f'Expected mapping or MMEngine Config, got {type(cfg)}')


@RUNNERS.register_module()
class PearRLTrainRunner:
    """Validate, size, and launch MIT PEAR Agentic RL post-training stages."""

    def __init__(self,
                 cfg: Mapping[str, Any],
                 mode: str = 'train',
                 work_dir: str | None = None,
                 pear_root: str | None = None) -> None:
        if mode not in ('train', 'eval'):
            raise ValueError(f'Unsupported PearRLTrainRunner mode: {mode!r}')
        self.cfg = _as_dict(cfg)
        self.mode = mode
        if work_dir is not None:
            self.cfg.setdefault('runner', {})['run_dir'] = str(work_dir)
        if pear_root is not None:
            self.cfg.setdefault('cluster', {})['pear_root'] = str(pear_root)

    @staticmethod
    def validate_cfg(cfg_in: Mapping[str, Any],
                     *,
                     mode: str = 'train',
                     check_paths: bool = False) -> None:
        """Validate PEAR GRPO/DAPO/FSDP2/vLLM configuration invariants."""
        cfg = _as_dict(cfg_in)
        for section in ('stage', 'cluster', 'hardware', 'model', 'data',
                        'algorithm', 'actor', 'rollout', 'runner'):
            if section not in cfg:
                raise KeyError(f'PEAR RL config missing section {section!r}.')

        algo = cfg['algorithm']
        adv_estimator = algo.get('adv_estimator')
        if adv_estimator not in _SUPPORTED_ADV_ESTIMATORS:
            raise ValueError(
                f'PEAR RL requires adv_estimator in '
                f'{_SUPPORTED_ADV_ESTIMATORS}, got {adv_estimator!r}.')
        if bool(algo.get('use_kl_in_reward', False)):
            raise ValueError('PEAR RL requires use_kl_in_reward=False.')
        if adv_estimator == 'grpo_length_penalty':
            coeff = algo.get('length_penalty_coeff')
            if coeff is None or not (math.isfinite(float(coeff))
                                     and float(coeff) >= 0.0):
                raise ValueError(
                    'grpo_length_penalty requires a finite non-negative '
                    'algorithm.length_penalty_coeff.')

        rc = algo.get('rollout_correction', {})
        if (not rc.get('bypass_mode', False)
                or rc.get('loss_type') != 'reinforce'
                or not rc.get('score_centering', False)):
            raise ValueError('PEAR RL requires bypass_mode REINFORCE with '
                             'score_centering=True.')

        actor = cfg['actor']
        if actor.get('strategy') != 'fsdp2':
            raise ValueError("PEAR RL requires actor.strategy='fsdp2'.")
        if bool(actor.get('use_kl_loss', False)):
            raise ValueError('PEAR RL requires actor.use_kl_loss=False.')
        if actor.get('loss_agg_mode') != 'token-mean':
            raise ValueError(
                "PEAR RL requires actor.loss_agg_mode='token-mean'.")
        if float(actor.get('entropy_coeff', 0.0)) != 0.0:
            raise ValueError('PEAR RL requires actor.entropy_coeff=0.0.')

        rollout = cfg['rollout']
        if bool(rollout.get('hybrid_engine', False)):
            raise ValueError('PEAR RL uses standalone async vLLM replicas '
                             '(rollout.hybrid_engine=False).')
        if mode == 'train':
            if (float(rollout.get('temperature', 0.0)) != 1.0
                    or float(rollout.get('top_p', 0.0)) != 1.0
                    or int(rollout.get('top_k', 0)) != -1):
                raise ValueError(
                    'PEAR RL training requires untempered full-vocabulary '
                    'rollout sampling: temperature=1.0, top_p=1.0, top_k=-1.')
        fp32_modules = tuple(str(m) for m in rollout.get('fp32_modules', ()))
        for required_mod in _REQUIRED_FP32_MODULES:
            if required_mod not in fp32_modules:
                raise ValueError(
                    f'PEAR RL rollout.fp32_modules must preserve '
                    f'{required_mod!r} in FP32, got {fp32_modules}.')

        hw = cfg['hardware']
        gpu_arch = str(hw.get('gpu_arch', '')).lower()
        if gpu_arch not in _SUPPORTED_GPU_ARCHS:
            raise ValueError(
                f'Unsupported hardware.gpu_arch={gpu_arch!r}; expected one '
                f'of {_SUPPORTED_GPU_ARCHS}.')

        data = cfg['data']
        if int(data.get('max_prompt_length', 0)) <= 0:
            raise ValueError('data.max_prompt_length must be positive.')
        if int(data.get('max_response_length', 0)) <= 0:
            raise ValueError('data.max_response_length must be positive.')
        if int(data.get('train_batch_size', 0)) <= 0:
            raise ValueError('data.train_batch_size must be positive.')
        if int(rollout.get('n_samples_per_prompt', 0)) <= 0:
            raise ValueError('rollout.n_samples_per_prompt must be positive.')
        if not data.get('train_episodes'):
            raise ValueError('data.train_episodes must be non-empty.')

        if check_paths:
            pear_root = PearRLTrainRunner._resolve_pear_root(cfg, strict=True)
            model_path = Path(str(cfg['model']['path'])).expanduser()
            if not model_path.exists():
                raise FileNotFoundError(
                    f'Model directory does not exist: {model_path}')
            resume_from = cfg['runner'].get('resume_from_path')
            if resume_from and not Path(
                    str(resume_from)).expanduser().exists():
                raise FileNotFoundError(
                    f'Resume checkpoint does not exist: {resume_from}')
            if not (pear_root / 'pear' / 'trainer' / 'main.py').is_file():
                raise FileNotFoundError(
                    f'Invalid PEAR_ROOT (missing pear/trainer/main.py): '
                    f'{pear_root}')

    @staticmethod
    def _resolve_pear_root(cfg: Mapping[str, Any],
                           *,
                           strict: bool = False) -> Path:
        raw = (
            cfg.get('cluster', {}).get('pear_root')
            or os.environ.get('PEAR_ROOT') or '')
        if not str(raw).strip():
            if strict:
                raise ValueError(
                    'PEAR_ROOT must be set via --pear-root, '
                    'cluster.pear_root, or environment variable PEAR_ROOT.')
            return Path('${PEAR_ROOT}')
        path = Path(str(raw)).expanduser().resolve()
        if strict and not path.is_dir():
            raise FileNotFoundError(f'PEAR_ROOT directory not found: {path}')
        return path

    def compute_derived_sizes(self) -> dict[str, Any]:
        """Compute PEAR's cluster, token-budget, and session-cap sizes."""
        self.validate_cfg(self.cfg, mode=self.mode, check_paths=False)
        hw = self.cfg['hardware']
        cluster = self.cfg['cluster']
        data = self.cfg['data']
        rollout = self.cfg['rollout']

        gpu_arch = str(hw['gpu_arch']).lower()
        if gpu_arch == 'gb300':
            gpus_per_node = int(hw.get('gpus_per_node') or 4)
            tp = int(hw.get('tensor_model_parallel_size') or 2)
            sp = int(hw.get('ulysses_sequence_parallel_size') or 4)
            fsdp_size = int(hw.get('fsdp_size') or 4)
            attn_impl = hw.get('attn_implementation') or 'flash_attention_4'
            retain_attn = (True if hw.get('retain_attention') is None else
                           bool(hw['retain_attention']))
            activation_offload = (False if hw.get('activation_offload') is None
                                  else bool(hw['activation_offload']))
            lmcache_enable = (False if hw.get('lmcache_enable') is None else
                              bool(hw['lmcache_enable']))
            tq_resource = str(hw.get('tq_node_resource') or 'rollout')
        else:
            gpus_per_node = int(hw.get('gpus_per_node') or 8)
            tp = int(hw.get('tensor_model_parallel_size') or 4)
            sp = int(hw.get('ulysses_sequence_parallel_size') or 8)
            fsdp_size = int(hw.get('fsdp_size') or 8)
            attn_impl = (
                hw.get('attn_implementation')
                or '{text_config: flash_attention_3, '
                'vision_config: flash_attention_2}')
            retain_attn = (False if hw.get('retain_attention') is None else
                           bool(hw['retain_attention']))
            activation_offload = (True if hw.get('activation_offload') is None
                                  else bool(hw['activation_offload']))
            lmcache_enable = (True if hw.get('lmcache_enable') is None else
                              bool(hw['lmcache_enable']))
            tq_resource = str(hw.get('tq_node_resource') or 'trainer')

        max_prompt = int(data['max_prompt_length'])
        max_response = int(data['max_response_length'])
        max_model_len = max_prompt + max_response
        if max_model_len > 262144:
            raise ValueError(
                f'max_model_len ({max_model_len}) exceeds Qwen3.8-27B '
                '262144 context window.')

        min_frame = data.get('min_image_resolution', (512, 512))
        image_tokens = compute_pear_image_tokens(
            int(min_frame[0]), int(min_frame[1]))
        limit_images = max_model_len // image_tokens

        if gpu_arch == 'gb300' and hw.get('tok_per_gpu') is None:
            tok_per_gpu = 69632
        elif hw.get('tok_per_gpu') is not None:
            tok_per_gpu = int(hw['tok_per_gpu'])
        else:
            tok_per_gpu = (max_model_len + sp - 1) // sp

        trainer_nnodes = int(cluster['trainer_nnodes'])
        rollout_nnodes = int(cluster['rollout_nnodes'])
        sim_nnodes = int(cluster.get('sim_nnodes', 0))
        if (rollout_nnodes * gpus_per_node) % tp != 0:
            raise ValueError(
                f'rollout GPUs ({rollout_nnodes * gpus_per_node}) must be '
                f'divisible by tensor_model_parallel_size ({tp}).')
        replica_n = (rollout_nnodes * gpus_per_node) // tp
        sessions_per_replica = int(rollout.get('sessions_per_replica', 32))
        seqs_per_session = int(rollout.get('seqs_per_session', 2))
        seqs_per_agent_worker = int(rollout.get('seqs_per_agent_worker', 8))
        max_num_seqs = seqs_per_session * sessions_per_replica
        agent_num_workers = max(1, (replica_n * max_num_seqs) //
                                seqs_per_agent_worker)
        max_inflight_sessions = replica_n * sessions_per_replica
        robodojo_server_n = sim_nnodes * gpus_per_node

        return {
            'gpu_arch':
            gpu_arch,
            'gpus_per_node':
            gpus_per_node,
            'tensor_model_parallel_size':
            tp,
            'ulysses_sequence_parallel_size':
            sp,
            'fsdp_size':
            fsdp_size,
            'attn_implementation':
            attn_impl,
            'retain_attention':
            retain_attn,
            'activation_offload':
            activation_offload,
            'lmcache_enable':
            lmcache_enable,
            'lmcache_l1_size_gb':
            int(hw.get('lmcache_l1_size_gb', 700)),
            'tq_node_resource':
            tq_resource,
            'max_prompt_length':
            max_prompt,
            'max_response_length':
            max_response,
            'max_model_len':
            max_model_len,
            'image_tokens':
            image_tokens,
            'limit_images':
            limit_images,
            'tok_per_gpu':
            tok_per_gpu,
            'trainer_nnodes':
            trainer_nnodes,
            'rollout_nnodes':
            rollout_nnodes,
            'sim_nnodes':
            sim_nnodes,
            'replica_n':
            replica_n,
            'sessions_per_replica':
            sessions_per_replica,
            'max_num_seqs':
            max_num_seqs,
            'agent_num_workers':
            agent_num_workers,
            'max_inflight_sessions':
            max_inflight_sessions,
            'robodojo_server_n':
            robodojo_server_n,
            'trajectories_per_step': (int(data['train_batch_size']) *
                                      int(rollout['n_samples_per_prompt'])),
        }

    def _expand_episode_paths(self, entries: Sequence[Any],
                              pear_root: Path) -> list[str]:
        resolved: list[str] = []
        for item in entries:
            if isinstance(item, Mapping):
                raw_path = str(item['path'])
                repeat = int(item.get('repeat', 1))
            else:
                raw_path = str(item)
                repeat = 1
            if repeat <= 0:
                raise ValueError(f'Episode repeat count must be >= 1: {item}')
            p = Path(raw_path)
            full = str(p if p.is_absolute() else pear_root / p)
            resolved.extend([full] * repeat)
        return resolved

    def build_hydra_overrides(self,
                              extra_overrides: Sequence[str] | None = None
                              ) -> list[str]:
        """Build exact Hydra overrides for ``pear.trainer.main``."""
        sizes = self.compute_derived_sizes()
        pear_root = self._resolve_pear_root(self.cfg, strict=False)
        run_dir = str(
            Path(str(self.cfg['runner']['run_dir'])).expanduser().resolve())
        start_stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')

        data = self.cfg['data']
        model = self.cfg['model']
        # The child runs in PEAR_ROOT. Resolve checkpoints in the same
        # working directory that validate_cfg checked before changing cwd.
        model_path = Path(model['path']).expanduser().resolve()
        algo = self.cfg['algorithm']
        actor = self.cfg['actor']
        rollout = self.cfg['rollout']
        runner = self.cfg['runner']

        train_files = self._expand_episode_paths(data['train_episodes'],
                                                 pear_root)
        val_files = self._expand_episode_paths(
            data.get('val_episodes', ()), pear_root)
        tool_cfg_raw = Path(str(rollout['tool_config_path']))
        tool_cfg = str(
            tool_cfg_raw if tool_cfg_raw.is_absolute() else pear_root /
            tool_cfg_raw)
        ppo_mini_bsz = int(
            actor.get('ppo_mini_batch_size', data['train_batch_size']))

        overrides = [
            f'+{model.get("family_config", "qwen3_5=config")}',
            f'actor_rollout_ref.model.path={model_path}',
            f'actor_rollout_ref.model.trust_remote_code='
            f'{bool(model.get("trust_remote_code", True))}',
            f'+actor_rollout_ref.model.override_config.attn_implementation='
            f'{sizes["attn_implementation"]}',
            f'+data.apply_chat_template_kwargs.enable_thinking='
            f'{str(bool(model.get("enable_thinking", True))).lower()}',
            f'data.train_files=[{",".join(train_files)}]',
            f'data.val_files=[{",".join(val_files)}]',
            f'data.max_prompt_length={sizes["max_prompt_length"]}',
            f'data.max_response_length={sizes["max_response_length"]}',
            f'data.train_batch_size={int(data["train_batch_size"])}',
            f'actor_rollout_ref.rollout.nnodes={sizes["rollout_nnodes"]}',
            f'actor_rollout_ref.rollout.n_gpus_per_node='
            f'{sizes["gpus_per_node"]}',
            f'actor_rollout_ref.rollout.n='
            f'{int(rollout["n_samples_per_prompt"])}',
            f'actor_rollout_ref.rollout.max_model_len='
            f'{sizes["max_model_len"]}',
            f'+actor_rollout_ref.rollout.limit_images='
            f'{sizes["limit_images"]}',
            f'actor_rollout_ref.rollout.multi_turn.tool_config_path='
            f'{tool_cfg}',
            f'actor_rollout_ref.rollout.tensor_model_parallel_size='
            f'{sizes["tensor_model_parallel_size"]}',
            f'actor_rollout_ref.rollout.standalone_gpu_memory_utilization='
            f'{float(rollout.get("standalone_gpu_memory_utilization", 0.85))}',
            f'actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini_bsz}',
            f'actor_rollout_ref.actor.optim.lr={float(actor["lr"])}',
            f'actor_rollout_ref.model.gradient_checkpointing_retain_attention='
            f'{str(sizes["retain_attention"]).lower()}',
            f'actor_rollout_ref.model.use_liger='
            f'{str(bool(model.get("use_liger", True))).lower()}',
            f'actor_rollout_ref.actor.fsdp_config.'
            f'ulysses_sequence_parallel_size='
            f'{sizes["ulysses_sequence_parallel_size"]}',
            f'actor_rollout_ref.actor.fsdp_config.fsdp_size='
            f'{sizes["fsdp_size"]}',
            f'actor_rollout_ref.actor.ppo_max_token_len_per_gpu='
            f'{sizes["tok_per_gpu"]}',
            f'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu='
            f'{sizes["tok_per_gpu"]}',
            'actor_rollout_ref.actor.fsdp_config.param_offload=False',
            'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True',
            'actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=True',
            f'+transfer_queue.backend.SimpleStorage.required_node_resource='
            f'{sizes["tq_node_resource"]}',
            f'algorithm.adv_estimator={algo["adv_estimator"]}',
            f'run_dir={run_dir}',
            f'trainer.n_gpus_per_node={sizes["gpus_per_node"]}',
            f'trainer.nnodes={sizes["trainer_nnodes"]}',
            f'trainer.validation_data_dir={run_dir}/val_dumps',
            f'trainer.total_training_steps='
            f'{int(runner["total_training_steps"])}',
            f'trainer.total_epochs={int(runner["total_epochs"])}',
            f'trainer.save_freq={int(runner.get("save_freq", 1))}',
            f'trainer.max_actor_ckpt_to_keep='
            f'{int(runner.get("max_actor_ckpt_to_keep", 2))}',
            f'trainer.logger={json.dumps(list(runner["logger"]))}',
            f'trainer.experiment_name='
            f'{runner.get("experiment_name") or Path(run_dir).name}',
            f'trainer.default_local_dir={run_dir}/ckpt',
            f'hydra.run.dir={run_dir}/hydra/{start_stamp}',
            f'run_sizes.sessions_per_replica={sizes["sessions_per_replica"]}',
        ]

        if sizes['gpu_arch'] == 'gb300':
            overrides.extend([
                '+actor_rollout_ref.rollout.engine_kwargs.vllm.'
                'attention_config={use_trtllm_attention: true}',
                '+actor_rollout_ref.rollout.custom.lmcache={enable: false}',
            ])
        elif sizes['lmcache_enable']:
            overrides.append(f'+actor_rollout_ref.rollout.custom.lmcache='
                             f'{{enable: true, log_dir: {run_dir}/lmcache, '
                             f'l1_size_gb: {sizes["lmcache_l1_size_gb"]}}}')
        else:
            overrides.append(
                '+actor_rollout_ref.rollout.custom.lmcache={enable: false}')

        if sizes['activation_offload']:
            overrides.append(
                'actor_rollout_ref.model.enable_activation_offload=True')

        spec_tokens = int(rollout.get('speculative_tokens', 0))
        if spec_tokens > 0:
            draft_model = rollout.get('draft_model') or model.get(
                'draft_model') or model_path
            draft_path = Path(draft_model).expanduser()
            if draft_path.exists():
                draft_model = draft_path.resolve()
            overrides.extend([
                'actor_rollout_ref.model.mtp.enable_rollout=true',
                'actor_rollout_ref.model.mtp.method=pear_mtp',
                f'actor_rollout_ref.model.mtp.num_speculative_tokens='
                f'{spec_tokens}',
                f'+actor_rollout_ref.rollout.engine_kwargs.vllm.'
                f'speculative_config={{model: {draft_model}}}',
            ])

        if algo['adv_estimator'] == 'grpo_length_penalty':
            overrides.append(f'+algorithm.length_penalty_coeff='
                             f'{float(algo["length_penalty_coeff"])}')

        resume_from = runner.get('resume_from_path')
        latest_marker = Path(run_dir) / 'ckpt' / (
            'latest_checkpointed_iteration.txt')
        if resume_from and not latest_marker.exists():
            resume_path = Path(resume_from).expanduser().resolve()
            overrides.extend([
                'trainer.resume_mode=resume_path',
                f'trainer.resume_from_path={resume_path}',
            ])

        env_prefix = '+ray_kwargs.ray_init.runtime_env.env_vars'
        external_modules = str(
            model.get('external_modules',
                      'pear.rollout.server,pear.models.qwen3_5.tool_parser'))
        verl_src = f'{pear_root}/3rdparty/verl/src'
        py_path = (
            f'{pear_root}/pear/utils/sitecustomize:{pear_root}:{verl_src}')
        overrides.extend([
            f"{env_prefix}.VERL_USE_EXTERNAL_MODULES='{external_modules}'",
            f"{env_prefix}.PYTHONPATH='{py_path}'",
            f'{env_prefix}.VERL_FILE_LOGGER_PATH='
            f'{run_dir}/metrics_{start_stamp}.jsonl',
        ])

        sim_env = self.cfg.get('sim_env', {})
        if sim_env.get('libero_config_path'):
            overrides.append(f'{env_prefix}.LIBERO_CONFIG_PATH='
                             f'{sim_env["libero_config_path"]}')
        if sim_env.get('libero_python'):
            overrides.append(
                f'{env_prefix}.LIBERO_PYTHON={sim_env["libero_python"]}')
        if sim_env.get('libero_mesa_dir'):
            overrides.append(
                f'{env_prefix}.LIBERO_MESA_DIR={sim_env["libero_mesa_dir"]}')
        if sizes['robodojo_server_n'] > 0:
            overrides.append(f'{env_prefix}.ROBODOJO_SERVER_N='
                             f"'{sizes['robodojo_server_n']}'")
        if sim_env.get('robodojo_response_budget') is not None:
            overrides.append(f'{env_prefix}.ROBODOJO_RESPONSE_BUDGET='
                             f"'{int(sim_env['robodojo_response_budget'])}'")
        if sim_env.get('robodojo_apps_per_gpu') is not None:
            overrides.append(f'{env_prefix}.ROBODOJO_APPS_PER_GPU='
                             f"'{int(sim_env['robodojo_apps_per_gpu'])}'")

        if extra_overrides:
            overrides.extend(str(item) for item in extra_overrides)
        return overrides

    def build_launch_env(self) -> dict[str, str]:
        """Build environment variables for launching ``pear.trainer.main``."""
        pear_root = self._resolve_pear_root(self.cfg, strict=False)
        run_dir = str(
            Path(str(self.cfg['runner']['run_dir'])).expanduser().resolve())
        verl_src = f'{pear_root}/3rdparty/verl/src'
        py_entries = [
            f'{pear_root}/pear/utils/sitecustomize',
            str(pear_root),
            verl_src,
        ]
        existing_py = os.environ.get('PYTHONPATH', '')
        if existing_py:
            py_entries.append(existing_py)
        env = {
            'RAY_ADDRESS':
            str(self.cfg['cluster'].get('ray_address')
                or os.environ.get('RAY_ADDRESS', 'auto')),
            'PEAR_LOG_DIR':
            f'{run_dir}/sim',
            'WANDB_DIR':
            run_dir,
            'VERL_USE_EXTERNAL_MODULES':
            str(self.cfg['model'].get(
                'external_modules',
                'pear.rollout.server,pear.models.qwen3_5.tool_parser')),
            'PYTHONPATH':
            ':'.join(py_entries),
            'NCCL_LAUNCH_ORDER_IMPLICIT':
            '1',
            'NCCL_MNNVL_ENABLE':
            '0',
            'VLLM_ALLREDUCE_USE_FLASHINFER':
            '0',
            'TOKENIZERS_PARALLELISM':
            'false',
        }
        sim_env = self.cfg.get('sim_env', {})
        if sim_env.get('robodojo_response_budget') is not None:
            env['ROBODOJO_RESPONSE_BUDGET'] = str(
                int(sim_env['robodojo_response_budget']))
        return env

    def build_launch_spec(
            self,
            extra_overrides: Sequence[str] | None = None) -> dict[str, Any]:
        """Assemble the validated PEAR RL command, env, and derived sizing."""
        derived = self.compute_derived_sizes()
        overrides = self.build_hydra_overrides(extra_overrides=extra_overrides)
        env = self.build_launch_env()
        python_bin = str(self.cfg['cluster'].get('verl_python')
                         or os.environ.get('VERL_PYTHON') or sys.executable)
        entry_module = ('pear.eval.embodied'
                        if self.mode == 'eval' else 'pear.trainer.main')
        command = [python_bin, '-m', entry_module, *overrides]
        return {
            'stage': self.cfg['stage'],
            'mode': self.mode,
            'command': command,
            'overrides': overrides,
            'env': env,
            'derived_sizes': derived,
        }

    def run(self,
            *,
            dry_run: bool = False,
            extra_overrides: Sequence[str] | None = None) -> dict[str, Any]:
        """Validate config and either return the launch plan or execute it."""
        if dry_run:
            return self.build_launch_spec(extra_overrides=extra_overrides)

        self.validate_cfg(self.cfg, mode=self.mode, check_paths=True)
        pear_root = self._resolve_pear_root(self.cfg, strict=True)
        spec = self.build_launch_spec(extra_overrides=extra_overrides)
        run_dir = Path(str(
            self.cfg['runner']['run_dir'])).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'fluxvla_pear_rl_plan.json').write_text(
            json.dumps(spec, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8')

        check_script = (
            pear_root / '3rdparty' / 'verl' / 'scripts' / 'checkout_verl.sh')
        merged_env = dict(os.environ)
        merged_env.update(spec['env'])
        if check_script.is_file():
            subprocess.run(
                ['bash', str(check_script), '--check'],
                cwd=str(pear_root),
                env=merged_env,
                check=True,
            )
        subprocess.run(
            spec['command'],
            cwd=str(pear_root),
            env=merged_env,
            check=True,
        )
        return spec
