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
"""MIT PEAR Agentic RL adapter. Use the runtime pinned in docs/pear.md."""

from __future__ import annotations
import copy
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
        if mode != 'train':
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
                     check_paths: bool = False) -> None:
        """Validate PEAR training backend and rollout invariants."""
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
        if actor.get('strategy') != 'veomni':
            raise ValueError("PEAR requires actor.strategy='veomni'.")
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
        if cfg['data'].get('eval_episodes'):
            raise ValueError('Training does not accept data.eval_episodes.')
        if algo.get('filter_groups') != dict(
                enable=True, metric='reward', max_num_gen_batches=0):
            raise ValueError('PEAR requires the default filter_groups.')
        if (actor.get('fp32_residual') is not True
                or actor.get('fp32_modules') != ['model.visual']):
            raise ValueError('PEAR requires fp32_residual and FP32 vision.')
        if rollout.get('topk_log_probs') != 32:
            raise ValueError('PEAR requires topk_log_probs=32.')
        if (float(rollout.get('temperature', 0.0)) != 1.0
                or float(rollout.get('top_p', 0.0)) != 1.0
                or int(rollout.get('top_k', 0)) != -1):
            raise ValueError(
                'PEAR RL training requires untempered full-vocabulary '
                'rollout sampling: temperature=1.0, top_p=1.0, top_k=-1.')
        fp32_modules = tuple(str(m) for m in rollout.get('fp32_modules', ()))
        if fp32_modules != _REQUIRED_FP32_MODULES:
            raise ValueError('PEAR requires rollout.fp32_modules to be '
                             f'{_REQUIRED_FP32_MODULES}, got {fp32_modules}.')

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
            checker = pear_root / '3rdparty/verl/scripts/checkout_verl.sh'
            if not checker.is_file():
                raise FileNotFoundError(f'Missing PEAR verl check: {checker}')
            model_path = Path(str(cfg['model']['path'])).expanduser()
            if not model_path.is_dir():
                raise FileNotFoundError(
                    f'Model directory does not exist: {model_path}')
            if int(rollout.get('speculative_tokens', 0)) > 0:
                draft = PearRLTrainRunner._draft_path(cfg)
                if not draft.is_dir():
                    raise FileNotFoundError(
                        f'Draft model directory does not exist: {draft}')
            resume_from = cfg['runner'].get('resume_from_path')
            if resume_from and not Path(
                    str(resume_from)).expanduser().exists():
                raise FileNotFoundError(
                    f'Resume checkpoint does not exist: {resume_from}')
            entry = 'trainer/main.py'
            for source in (entry, 'agent_loop/config.yaml',
                           'agent_loop/dataset.py'):
                required = pear_root / 'pear' / source
                if not required.is_file():
                    raise FileNotFoundError(f'Missing PEAR input: {required}')

    @staticmethod
    def _draft_path(cfg):
        model = cfg['model']
        path = (
            cfg['rollout'].get('draft_model') or model.get('draft_model')
            or model['path'])
        return Path(path).expanduser().resolve()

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
        self.validate_cfg(self.cfg, check_paths=False)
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
        for key in ('sessions_per_replica', 'seqs_per_session',
                    'seqs_per_agent_worker'):
            if type(rollout[key]) is not int or rollout[key] <= 0:
                raise ValueError(f'rollout.{key} must be a positive integer.')
        sessions_per_replica = rollout['sessions_per_replica']
        max_num_seqs = rollout['seqs_per_session'] * sessions_per_replica
        agent_num_workers = (
            replica_n * max_num_seqs // rollout['seqs_per_agent_worker'])
        if not agent_num_workers:
            raise ValueError('PEAR session sizes produce zero agent workers.')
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

        engine_config = 'actor_rollout_ref.actor.veomni'
        sequence_parallel_size = sizes['ulysses_sequence_parallel_size']
        fsdp_size = sizes['fsdp_size']
        overrides = []
        if not 0 < sequence_parallel_size <= fsdp_size:
            raise ValueError('VeOmni requires a positive sequence parallel '
                             'size no greater than hardware.fsdp_size.')
        # The FluxVLA layout counts all ranks in the FSDP group.
        # PEAR's VeOmni layout counts only its non-sequence-parallel ranks.
        fsdp_size, remainder = divmod(fsdp_size, sequence_parallel_size)
        if remainder:
            raise ValueError('VeOmni requires hardware.fsdp_size to be a '
                             'multiple of the sequence parallel size.')
        overrides.append('trainer_backend=veomni')

        overrides.extend([
            f'+{model.get("family_config", "qwen3_5=config")}',
            f'actor_rollout_ref.model.path={model_path}',
            f'actor_rollout_ref.model.trust_remote_code='
            f'{bool(model.get("trust_remote_code", True))}',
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
            f'data.custom_cls.path={pear_root}/pear/agent_loop/dataset.py',
            f'actor_rollout_ref.rollout.agent.agent_loop_config_path='
            f'{pear_root}/pear/agent_loop/config.yaml',
            f'run_dir={run_dir}',
            f'trainer.validation_data_dir={run_dir}/val_dumps',
            f'trainer.logger={json.dumps(list(runner["logger"]))}',
            f'trainer.experiment_name='
            f'{runner.get("experiment_name") or Path(run_dir).name}',
            f'hydra.run.dir={run_dir}/hydra/{start_stamp}',
            f'run_sizes.sessions_per_replica={sizes["sessions_per_replica"]}',
            f'run_sizes.seqs_per_session={rollout["seqs_per_session"]}',
            'run_sizes.seqs_per_agent_worker='
            f'{rollout["seqs_per_agent_worker"]}',
        ])
        overrides.extend([
            f'actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini_bsz}',
            f'actor_rollout_ref.actor.optim.lr={float(actor["lr"])}',
            'actor_rollout_ref.model.'
            'gradient_checkpointing_retain_attention='
            f'{str(sizes["retain_attention"]).lower()}',
            f'actor_rollout_ref.model.use_liger='
            f'{str(bool(model.get("use_liger", True))).lower()}',
            f'{engine_config}.ulysses_parallel_size='
            f'{sequence_parallel_size}',
            f'{engine_config}.fsdp_size={fsdp_size}',
            f'actor_rollout_ref.actor.ppo_max_token_len_per_gpu='
            f'{sizes["tok_per_gpu"]}',
            f'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu='
            f'{sizes["tok_per_gpu"]}',
            f'{engine_config}.param_offload=False',
            f'{engine_config}.optimizer_offload=True',
            f'{engine_config}.optimizer_offload_step=True',
            '+transfer_queue.backend.SimpleStorage.required_node_resource='
            f'{sizes["tq_node_resource"]}',
            f'algorithm.adv_estimator={algo["adv_estimator"]}',
            f'trainer.n_gpus_per_node={sizes["gpus_per_node"]}',
            f'trainer.nnodes={sizes["trainer_nnodes"]}',
            ('trainer.total_training_steps='
             f'{int(runner["total_training_steps"])}'),
            f'trainer.total_epochs={int(runner["total_epochs"])}',
            f'trainer.save_freq={int(runner.get("save_freq", 1))}',
            f'trainer.max_actor_ckpt_to_keep='
            f'{int(runner.get("max_actor_ckpt_to_keep", 2))}',
            f'trainer.default_local_dir={run_dir}/ckpt',
        ])

        overrides.append('+actor_rollout_ref.model.override_config.'
                         'attn_implementation='
                         f'{sizes["attn_implementation"]}')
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
            draft_model = self._draft_path(self.cfg)
            overrides.extend([
                'actor_rollout_ref.model.mtp.enable_rollout=true',
                'actor_rollout_ref.model.mtp.method=pear_mtp',
                f'actor_rollout_ref.model.mtp.num_speculative_tokens='
                f'{spec_tokens}',
                f'+actor_rollout_ref.rollout.engine_kwargs.vllm.'
                f'speculative_config={{model: {draft_model}}}',
            ])

        if algo['adv_estimator'] == 'grpo_length_penalty':
            overrides.extend([
                f'+algorithm.length_penalty_coeff='
                f'{float(algo["length_penalty_coeff"])}',
                'algorithm.norm_adv_by_std_in_grpo=false',
            ])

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
        py_path = os.pathsep.join([
            f'{pear_root}/pear/utils/sitecustomize',
            str(pear_root),
            verl_src,
        ])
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
        command = [python_bin, '-m', 'pear.trainer.main', *overrides]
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

        self.validate_cfg(self.cfg, check_paths=True)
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
