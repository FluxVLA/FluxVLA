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
"""Backend component loaders used only during evaluation setup.

Checkpoint, preprocessing and placement behavior is retained from the native
runners. Policy configuration and simulator initialization do not belong here.
"""

import copy
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict

import torch
from safetensors.torch import load_file

from fluxvla.engines.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def load_libero_components(runner):
    """Load one LIBERO model and its original preprocessing components."""
    from fluxvla.engines import (build_dataset_from_cfg,
                                 build_transform_from_cfg, build_vla_from_cfg)

    cfg = runner.cfg
    ckpt_path = runner.ckpt_path
    model_build_device = runner.model_build_device
    model_build_dtype = runner.model_build_dtype
    dataset = copy.deepcopy(runner.dataset_cfg)
    denormalize_action = copy.deepcopy(runner.denormalize_action_cfg)
    norm_stats_path = runner.norm_stats_path
    requires_dataset_stats = runner.requires_dataset_stats
    norm_stats_key = runner.norm_stats_key
    task_suite_name = runner.task_suite_name
    allowed_missing_key_prefixes = runner.allowed_missing_key_prefixes
    model_cfg = runner.prepare_eval_model_cfg(
        cfg,
        model_build_device=model_build_device,
        model_build_dtype=model_build_dtype)
    runner.vla = build_vla_from_cfg(model_cfg).eval()
    # Load checkpoint weights if ckpt_path is provided
    if ckpt_path is not None:
        assert Path.exists(Path(ckpt_path)), \
            f'Checkpoint path {ckpt_path} does not exist!'

        if ckpt_path.endswith('.safetensors'):
            state_dict = load_file(ckpt_path, device='cpu')
        else:
            # A sibling .safetensors is preferred when available because
            # the .pt file also contains the optimizer/scheduler state
            # which is unnecessary for inference and quickly exhausts
            # CPU RAM when loaded on every rank (SIGKILL / exit -9).
            sf_candidate = (
                ckpt_path[:-len('.pt')] +
                '.safetensors' if ckpt_path.endswith('.pt') else None)
            if sf_candidate is not None and os.path.exists(sf_candidate):
                state_dict = load_file(sf_candidate, device='cpu')
            else:
                # mmap=True avoids copying the whole checkpoint into RAM
                # on every rank.
                try:
                    checkpoint = torch.load(
                        ckpt_path, map_location='cpu', mmap=True)
                except TypeError:
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                if isinstance(checkpoint, dict) and 'model' in checkpoint:
                    state_dict = checkpoint['model']
                    # Drop optimizer/scheduler state ASAP to reclaim RAM.
                    checkpoint.pop('optimizer_state_dict', None)
                    checkpoint.pop('scheduler_state_dict', None)
                    checkpoint.pop('optimizer_state_index_to_name', None)
                else:
                    state_dict = checkpoint
                del checkpoint
                gc.collect()
        runner.load_eval_state_dict(state_dict, allowed_missing_key_prefixes)
        del state_dict
        gc.collect()
    data_stat_path = norm_stats_path
    if data_stat_path is None and runner.ckpt_path is not None:
        data_stat_path = runner.default_stats_path(runner.ckpt_path)
    if requires_dataset_stats:
        assert data_stat_path is not None, (
            'norm_stats_path or ckpt_path is required for this '
            'LIBERO evaluation config.')
    if data_stat_path is not None:
        assert os.path.exists(data_stat_path), \
            f'Dataset statistics file not found at {data_stat_path}!'
    # Load dataset and denormalization action
    denormalize_action['norm_stats'] = data_stat_path
    runner.norm_stats_key = norm_stats_key or f'{task_suite_name}_no_noops'
    dataset['task_suite_name'] = task_suite_name
    dataset['norm_stats_key'] = runner.norm_stats_key
    dataset['norm_stats'] = data_stat_path
    runner._inject_checkpoint_tokenizer(dataset, ckpt_path)
    runner.dataset = build_dataset_from_cfg(dataset)
    runner.denormalize_action = build_transform_from_cfg(denormalize_action)
    if data_stat_path is not None and os.path.isfile(data_stat_path):
        with open(data_stat_path, 'r') as f:
            norm_stats = json.load(f)
        runner.update_model_norm_stats(norm_stats)
    elif requires_dataset_stats:
        overwatch.warning(
            'WARNING: No local dataset_statistics.json file found for current checkpoint.\n'  # noqa: E501
            'You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint.'  # noqa: E501
            'Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`.'  # noqa: E501
        )


def place_libero_model(runner):
    """Preserve LIBERO device/dtype placement before policy assembly."""
    runner.vla.eval()
    runner.vla.freeze_vision_backbone = True
    runner.vla.freeze_llm_backbone = True
    runner.vla.freeze_projector = True
    runner.vla.freeze_vlm_backbone = True
    if runner.model_build_device == 'cpu':
        runner.vla.to(device='cpu')
        return

    if runner.enable_mixed_precision_training:
        runner.vla.to(
            device=runner.device_id, dtype=runner.mixed_precision_dtype)
    else:
        runner.vla.cuda(runner.device_id)


def load_robocasa_components(runner):
    """Load RoboCasa components with the original checkpoint/stat rules."""
    from fluxvla.engines import (build_dataset_from_cfg,
                                 build_transform_from_cfg, build_vla_from_cfg)

    cfg = runner.cfg
    ckpt_path = runner.ckpt_path
    model_build_device = runner.model_build_device
    model_build_dtype = runner.model_build_dtype
    dataset = copy.deepcopy(runner.dataset_cfg)
    denormalize_action = copy.deepcopy(runner.denormalize_action_cfg)
    norm_stats_path = runner.norm_stats_path
    unnorm_key = runner.unnorm_key
    task_list = runner.task_list
    model_family = runner.model_family
    # Build model.
    model_cfg = runner.prepare_eval_model_cfg(
        cfg,
        model_build_device=model_build_device,
        model_build_dtype=model_build_dtype)
    runner.vla = build_vla_from_cfg(model_cfg).eval()

    # Load checkpoint weights.
    if ckpt_path is not None:
        assert Path(ckpt_path).exists(), \
            f'Checkpoint not found: {ckpt_path}'

        # Support checkpoint directories, single safetensors, and .pt
        # files.
        if os.path.isdir(ckpt_path):
            # Directory path: merge all sharded safetensors files.
            overwatch.info(f'Loading checkpoint from directory: {ckpt_path}')
            state_dict = dict()
            safetensors_files = sorted([
                f for f in os.listdir(ckpt_path)
                if f.endswith('.safetensors') and f.startswith('model-')
            ])
            if not safetensors_files:
                raise FileNotFoundError(
                    f'No model-*.safetensors files found in {ckpt_path}')
            for file in safetensors_files:
                file_path = os.path.join(ckpt_path, file)
                overwatch.info(f'  Loading {file}...')
                state_dict.update(load_file(file_path, device='cpu'))
            overwatch.info(
                f'Loaded {len(safetensors_files)} safetensors files')
        elif ckpt_path.endswith('.safetensors'):
            # Single safetensors file.
            state_dict = load_file(ckpt_path, device='cpu')
        else:
            # PyTorch checkpoint.
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            state_dict = checkpoint.get('model', checkpoint)

        # Apply name_mapping only when the checkpoint uses source prefixes.
        # This is needed for official checkpoints such as GR00T-N1.5-3B.
        # name_mapping is usually defined in cfg.model, not
        # cfg.inference_model.
        #
        # Detection rules:
        # - official GR00T-N1.5-3B uses source prefixes and needs mapping
        # - FluxVLA-trained checkpoints already use model-native prefixes
        # This keeps PI0.5, LIBERO, and fine-tuned GR00T paths compatible.
        checkpoint_model_cfg = (
            cfg.model if hasattr(cfg, 'model') else cfg.inference_model)
        if ('name_mapping' in checkpoint_model_cfg
                and checkpoint_model_cfg['name_mapping']):
            # model_cfg.name_mapping keys are model-native prefixes, while
            # values are external checkpoint source prefixes. Fine-tuned
            # checkpoints are already native and must not be remapped.
            def _has_prefix(key: str, prefix: str) -> bool:
                return key == prefix or key.startswith(f'{prefix}.')

            model_prefixes = list(checkpoint_model_cfg['name_mapping'].keys())
            ckpt_prefixes = list(checkpoint_model_cfg['name_mapping'].values())
            has_native_keys = any(
                any(_has_prefix(k, p) for k in state_dict.keys())
                for p in model_prefixes)
            needs_mapping = any(
                any(_has_prefix(k, p) for k in state_dict.keys())
                for p in ckpt_prefixes) and not has_native_keys

            if needs_mapping:
                overwatch.info('Detected checkpoint with external key format, '
                               'applying name_mapping...')
                mapped_state_dict = {}
                for model_key, ckpt_key in \
                        checkpoint_model_cfg['name_mapping'].items():
                    for k, v in state_dict.items():
                        if _has_prefix(k, ckpt_key):
                            new_key = model_key + k[len(ckpt_key):]
                            mapped_state_dict[new_key] = v
                state_dict = mapped_state_dict
                overwatch.info(
                    f'Applied name_mapping: {len(state_dict)} keys after '
                    f'mapping')
            else:
                overwatch.info('Checkpoint already in native format, '
                               'skipping name_mapping')

        # Handle shared tensors (e.g., embed_tokens and lm_head in GR00T)
        from fluxvla.engines.utils.checkpoint_utils import \
            handle_shared_tensors
        state_dict = handle_shared_tensors(state_dict, runner.vla.state_dict(),
                                           overwatch)

        runner.vla.load_state_dict(state_dict, strict=True)

    work_dir = (
        Path(runner.ckpt_path).resolve().parent.parent
        if runner.ckpt_path is not None else None)

    # Statistics can come from an explicit path, a default file, or groups.
    if norm_stats_path is not None and runner.grouped_norm_stats:
        raise ValueError('norm_stats_path cannot be used together with '
                         'grouped_norm_stats')

    if runner.grouped_norm_stats:
        assert work_dir is not None, (
            'grouped_norm_stats requires a checkpoint-relative work '
            'directory.')
        assert len(runner.norm_stats_group_names) == len(task_list), (
            'norm_stats_group_names must have the same length as '
            'task_list')
        runner._stats_full_by_group: Dict[str, dict] = {}
        runner._denorm_by_group: Dict[str, Any] = {}
        for g in sorted(set(runner.norm_stats_group_names)):
            gpath = work_dir / f'dataset_statistics_{g}.json'
            assert gpath.is_file(), (
                f'[grouped_norm_stats] missing {gpath}. Grouped training '
                f'should create it via save_grouped_dataset_statistics')
            with open(gpath, 'r', encoding='utf-8') as f:
                runner._stats_full_by_group[g] = json.load(f)
            assert unnorm_key in runner._stats_full_by_group[g], (
                f'{gpath} does not contain unnorm_key={unnorm_key!r}')
        for g in runner._stats_full_by_group:
            da_cfg = copy.deepcopy(denormalize_action)
            da_cfg['norm_stats'] = runner._stats_full_by_group[g]
            runner._denorm_by_group[g] = build_transform_from_cfg(da_cfg)
        first_g = runner.norm_stats_group_names[0]
        data_stat_path = str(work_dir / f'dataset_statistics_{first_g}.json')
        dataset['norm_stats'] = data_stat_path
        dataset['unnorm_key'] = unnorm_key
        runner.dataset = build_dataset_from_cfg(dataset)
        runner.denormalize_action = runner._denorm_by_group[first_g]
    else:
        data_stat_path = (
            str(Path(norm_stats_path).expanduser().resolve())
            if norm_stats_path is not None else
            os.path.join(work_dir, 'dataset_statistics.json')
            if work_dir is not None else None)
        if runner.requires_dataset_stats:
            assert data_stat_path is not None, (
                'norm_stats_path or ckpt_path is required for this '
                'RoboCasa evaluation config.')
        if data_stat_path is not None:
            assert os.path.exists(data_stat_path), \
                f'dataset_statistics.json not found at {data_stat_path}'
        denormalize_action['norm_stats'] = data_stat_path
        dataset['norm_stats'] = data_stat_path
        dataset['unnorm_key'] = unnorm_key
        runner.dataset = build_dataset_from_cfg(dataset)
        runner.denormalize_action = build_transform_from_cfg(
            denormalize_action)

    if model_family == 'groot' and hasattr(runner.dataset, 'transforms'):
        transform_names = [
            t.__class__.__name__ for t in runner.dataset.transforms
        ]
        if 'PreparePromptWithState' in transform_names:
            raise RuntimeError(
                'GR00T RoboCasa eval must not use PreparePromptWithState. '
                'That is the PI0.5 text-state prompt and will make this '
                f'evaluation invalid. Current transforms: '
                f'{transform_names}')

    # Attach norm_stats to the model for heads that consume them.
    if runner.grouped_norm_stats:
        first_g = runner.norm_stats_group_names[0]
        runner.vla.norm_stats = runner._stats_full_by_group[first_g]
    elif data_stat_path is not None and os.path.isfile(data_stat_path):
        with open(data_stat_path, 'r') as f:
            runner.vla.norm_stats = json.load(f)


def place_robocasa_model(runner):
    """Preserve RoboCasa FP32/default and explicit placement behavior."""
    runner.vla.eval()
    runner.vla.freeze_vision_backbone = True
    runner.vla.freeze_llm_backbone = True
    runner.vla.freeze_projector = True
    runner.vla.freeze_vlm_backbone = True
    if runner.model_build_device == 'cpu':
        runner.vla.to(device='cpu')
        return

    # Preserve the historical checkpoint-evaluation behavior unless the
    # config explicitly requests a construction-time device or dtype.
    # ``enable_mixed_precision_training`` controls autocast below; it must
    # not implicitly cast every model parameter to BF16 because some
    # policies intentionally keep selected flow modules in FP32.
    if runner.model_build_device is None and runner.model_build_dtype is None:
        runner.vla.cuda(runner.device_id)
        return

    target_device = runner.model_build_device or runner.device_id
    to_kwargs = dict(device=target_device)
    if runner.model_build_dtype is not None:
        to_kwargs['dtype'] = runner.model_build_dtype
    runner.vla.to(**to_kwargs)
