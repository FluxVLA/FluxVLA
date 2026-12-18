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

import contextlib
import gc
import inspect
import math
import os
import random
import re
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.modeling_outputs import CausalLMOutputWithPast

from fluxvla.engines.utils import check_bf16_supported
from fluxvla.engines.utils.name_map import str_to_dtype
from fluxvla.engines.utils.streaming_checkpoint import \
    resolve_streaming_checkpoint
from fluxvla.engines.utils.torch_utils import (
    configure_deterministic_training, worker_init_function)
from ..utils import (build_evaluator_from_cfg, build_lr_scheduler_from_cfg,
                     build_tokenizer_from_cfg, initialize_overwatch)

overwatch = initialize_overwatch(__name__)


class BaseTrainRunner(ABC):
    """Basic class for training VLA models.
    This class is designed to be subclassed and should not be used directly.

    Args:
        cfg (dict): Configuration dictionary containing model and training
            settings.
        stage (str): Stage of training (e.g., 'vla-train', 'vla-train').
        device_id (int): Device ID for training.
        epochs (int): Number of epochs to train.
        max_steps (int): Maximum number of training steps.
        collator (Dict): Collator configuration.
        save_iter_interval (int, optional): Interval for saving checkpoints
            based on iterations. Defaults to 10000.
        save_epoch_interval (int, optional): Interval for saving checkpoints
            based on epochs. Defaults to 10000.
        max_keep_ckpts (int, optional): Maximum number of checkpoints to keep.
            Defaults to 2.
        optimizer (Dict): Optimizer configuration.
        lr_scheduler (Dict): Learning rate scheduler policy configuration.
        enable_gradient_checkpointing (bool, optional): Enable gradient
            checkpointing. Defaults to True.
        enable_mixed_precision_training (bool, optional): Enable mixed
            precision training. Defaults to True.
        reduce_in_full_precision (bool, optional): Reduce in full precision.
            Defaults to True.
        mixed_precision_dtype (str, optional): Data type for mixed
            precision training. Defaults to 'bf16'.
        keep_params_fp32 (bool, optional): Keep model parameters and floating
            batch inputs in FP32 while autocast controls compute precision.
            Defaults to False.
        deterministic_algorithms (bool, optional): Require deterministic
            PyTorch/CUDA kernels, including SDPA backward. Defaults to False.
        dataset_sharding_strategy (str, optional): Dataset sharding strategy.
            Defaults to 'round_robin'.
        sharding_strategy (str, optional): Sharding strategy for
            distributed training. Defaults to 'full-shard'.
        strict_training_state (bool, optional): Make resume and updates fail
            instead of silently continuing: the checkpoint must hold the
            model, step/epoch, optimizer and scheduler state (and the raw
            training weights when EMA is enabled), and every load must
            succeed; the optimizer is never rebuilt after a size/shape error.
            Restored training does not replay the data iterator position.
            Defaults to False.
        expected_global_batch_size (int, optional): Required value of
            per-device batch x world size x gradient accumulation; a mismatch
            raises at construction. Set to None to accept any value.
            Defaults to None.
        resume_data_progress (bool, optional): Save the epoch and the
            optimizer steps completed in it, and on resume continue the data
            stream after the samples already trained on, instead of
            restarting the epoch. Step-based training only; the dataset must
            implement ``set_resume_position`` and world size, batch,
            accumulation, workers, sharding, dataset length and shuffle seed
            must match the checkpoint. Defaults to False.
        milestone_interval (int, optional): Keep the ``.safetensors``
            weights of checkpoints whose step is a multiple of this value when
            older checkpoints are removed; their ``.pt`` training state still
            follows ``max_keep_ckpts``. Defaults to None.
    """

    def __init__(self,
                 cfg: dict,
                 device_id: int,
                 collator: Dict,
                 sampler: str,
                 metric: Dict,
                 dataset_sharding_strategy: str = 'round_robin',
                 optimizer: Optional[Dict] = None,
                 max_epochs: int = None,
                 max_steps: Optional[int] = None,
                 save_epoch_interval: int = 1,
                 save_iter_interval: int = 10000,
                 max_keep_ckpts: Optional[int] = 2,
                 lr_scheduler: Dict = None,
                 enable_gradient_checkpointing: bool = True,
                 enable_mixed_precision_training: bool = True,
                 reduce_in_full_precision: bool = True,
                 mixed_precision_dtype: str = 'bf16',
                 keep_params_fp32: bool = False,
                 grad_accumulation_steps: int | str = 1,
                 deterministic_algorithms: bool = False,
                 ema_decay: Optional[float] = None,
                 seed: Optional[int] = None,
                 evaluator: Optional[Dict] = None,
                 tokenizer: Optional[Dict] = None,
                 resume_from: Optional[str] = None,
                 strict_training_state: bool = False,
                 expected_global_batch_size: Optional[int] = None,
                 resume_data_progress: bool = False,
                 milestone_interval: Optional[int] = None,
                 train_task: str = 'vla',
                 mixed_training: Optional[Dict] = None):
        from ..utils.builder import (build_collator_from_cfg,
                                     build_metric_from_cfg, build_vla_from_cfg)

        configure_deterministic_training(deterministic_algorithms)
        if train_task not in ('vla', 'vlm', 'mixed'):
            raise ValueError('runner.train_task must be vla, vlm or mixed.')
        self.train_task = train_task
        self._vlm_step_totals = None
        self._mixed_training = None
        if train_task == 'mixed':
            from .mixed_training import MixedTraining
            if max_steps is None or max_epochs is not None:
                raise ValueError('Mixed training requires max_steps and '
                                 'max_epochs=None.')
            self._mixed_training = MixedTraining(cfg, **(mixed_training or {}))
        elif mixed_training is not None:
            raise ValueError('mixed_training requires train_task="mixed".')

        per_device_batch_size = cfg.train_dataloader.per_device_batch_size
        grad_accumulation_steps = self._resolve_grad_accumulation_steps(
            grad_accumulation_steps, per_device_batch_size,
            overwatch.world_size(), expected_global_batch_size)
        assert grad_accumulation_steps >= 1, \
            'Gradient accumulation steps must be >= 1!'

        metric = metric.copy()
        metric['hparams'] = cfg
        metric['grad_accumulation_steps'] = grad_accumulation_steps
        timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        metric['run_id'] = (
            f"{os.path.basename(cfg.filename).replace('.py', '')}_{timestamp}")
        self.metric = build_metric_from_cfg(metric)

        # Ensure only one training mode is set
        assert max_steps is None or max_epochs is None, \
            'Only one of `max_steps` or `max_epochs` can be set!'
        assert max_steps is not None or max_epochs is not None, \
            'One of `max_steps` or `max_epochs` must be set!'

        # Determine training mode
        self.training_mode = 'step_based' if max_steps is not None else 'epoch_based'  # noqa: E501

        self.vla = build_vla_from_cfg(cfg.model)
        if train_task in ('vlm', 'mixed') and keep_params_fp32:
            # Promote before from_pretrained: Pi05 initializes RMSNorm in
            # BF16, which would otherwise round the source FP32 weights.
            self.vla.float()
        self.vla.validate_training_task(train_task)
        self.all_module_keys = self.vla.all_module_keys
        if self.vla.llm_backbone is not None:
            self.llm_transformer_layer_cls = self.vla.llm_backbone.transformer_layer_cls  # noqa: E501
        elif (self.vla.vlm_backbone is not None
              and hasattr(self.vla.vlm_backbone, 'transformer_layer_cls')):
            self.llm_transformer_layer_cls = self.vla.vlm_backbone.transformer_layer_cls  # noqa: E501
        else:
            self.llm_transformer_layer_cls = None

        optimizer_cfg = self._normalize_optimizer_cfg(optimizer)

        self.device_id = device_id
        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.optimizer_cfg = optimizer_cfg
        self.collator = build_collator_from_cfg(collator)
        self.sampler = sampler
        self.save_iter_interval = save_iter_interval
        self.save_epoch_interval = save_epoch_interval
        if max_keep_ckpts is not None and (isinstance(
                max_keep_ckpts, bool) or not isinstance(max_keep_ckpts, int)
                                           or max_keep_ckpts < 1):
            raise ValueError('max_keep_ckpts must be positive or None')
        self.max_keep_ckpts = max_keep_ckpts
        self.lr_scheduler_cfg = lr_scheduler
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        self.enable_mixed_precision_training = enable_mixed_precision_training
        self.reduce_in_full_precision = reduce_in_full_precision
        self.mixed_precision_dtype = str_to_dtype(mixed_precision_dtype)
        self.keep_params_fp32 = bool(keep_params_fp32)
        self.deterministic_algorithms = bool(deterministic_algorithms)
        self.per_device_batch_size = per_device_batch_size
        self.dataset_sharding_strategy = dataset_sharding_strategy
        self.grad_accumulation_steps = grad_accumulation_steps
        if ema_decay is not None and not 0.0 < float(ema_decay) < 1.0:
            raise ValueError('ema_decay must be in (0, 1) when provided.')
        self.ema_decay = None if ema_decay is None else float(ema_decay)
        self.seed = None if seed is None else int(seed)
        self._ema_params = None
        self.evaluator = (
            build_evaluator_from_cfg(evaluator)
            if evaluator is not None else None)
        self.global_batch_size = self.per_device_batch_size * \
            overwatch.world_size() * self.grad_accumulation_steps
        if hasattr(cfg.train_dataloader, 'per_device_num_workers'):
            self.per_device_num_workers = cfg.train_dataloader.per_device_num_workers  # noqa: E501
        else:
            self.per_device_num_workers = 0
        if tokenizer is not None:
            self.tokenizer = build_tokenizer_from_cfg(tokenizer)
        else:
            self.tokenizer = None

        # Initialize training state
        self.current_epoch = 0
        self.steps_per_epoch = None  # Determined at runtime
        # Accumulate losses for checkpoint interval averaging
        self._loss_accumulator = []

        # Optimizers & Scheduler (initialized in `run_setup`)
        self.optimizer, self.lr_scheduler = None, None
        self.wandb_mode = os.environ.get('WANDB_MODE', 'online')
        self.resume_from = resume_from
        self.strict_training_state = bool(strict_training_state)
        self._check_global_batch_size(expected_global_batch_size)
        self.expected_global_batch_size = expected_global_batch_size
        self.resume_data_progress = bool(resume_data_progress)
        if milestone_interval is not None and int(milestone_interval) <= 0:
            raise ValueError('milestone_interval must be positive or None.')
        self.milestone_interval = (None if milestone_interval is None else
                                   int(milestone_interval))
        self._epoch_step_count = 0
        self._resume_epoch_step = 0
        self._pending_data_progress = None
        self._train_dataset = None
        # Track if optimizer state was successfully loaded
        self.optimizer_state_loaded = False
        self.num_training_steps = None
        self._active_dataloader = None

        # Lightweight Validation
        assert (
            self.global_batch_size % self.per_device_batch_size == 0
        ), 'Per-device batch size must evenly divide global batch size!'

        if self.enable_mixed_precision_training:
            assert self.mixed_precision_dtype == torch.bfloat16, \
                'Only BF16 mixed precision training is supported!'
            assert check_bf16_supported(), \
                'BFloat16 is not supported on this hardware; unset `mixed_precision`'  # noqa: E501

    @staticmethod
    def _resolve_grad_accumulation_steps(value, batch_size, world_size,
                                         expected):
        """Resolve opt-in automatic accumulation from the effective layout."""
        if value != 'auto':
            return int(value)
        if expected is None:
            return 1
        group = int(batch_size) * int(world_size)
        if group < 1 or int(expected) < 1 or int(expected) % group:
            raise ValueError('Cannot resolve automatic gradient accumulation: '
                             f'expected batch {expected}, per-device batch '
                             f'{batch_size}, world size {world_size}')
        return int(expected) // group

    def _check_global_batch_size(self, expected: Optional[int]) -> None:
        """Reject a global batch that differs from the configured recipe."""
        if expected is None or self.global_batch_size == int(expected):
            return
        raise ValueError(
            f'Global batch {self.global_batch_size} = per-device batch '
            f'{self.per_device_batch_size} x world size '
            f'{overwatch.world_size()} x gradient accumulation '
            f'{self.grad_accumulation_steps} differs from the required '
            f'{expected}. Change per_device_batch_size or '
            'grad_accumulation_steps, or explicitly set '
            'runner.expected_global_batch_size=None.')

    def _unwrap_vla(self) -> torch.nn.Module:
        """Return the model underneath a distributed wrapper."""
        return self.vla.module if hasattr(self.vla, 'module') else self.vla

    def _prepare_training_task(self):
        self.vla.prepare_training_task(self.train_task)
        if not any(p.requires_grad for p in self.vla.parameters()):
            raise ValueError(f'No trainable parameters for {self.train_task}; '
                             'check the backbone freezing configuration.')

    def _finish_vlm_accumulation(self, output):
        """Normalize averaged distributed gradients by global target count.

        Each backward uses a token *sum*. DDP/FSDP average gradients across
        ranks; undo that average and divide once by the total target count
        across the accumulation window, before clipping or optimizer.step.
        """
        totals = self._vlm_step_totals
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(totals)
            world_size = dist.get_world_size()
        self._vlm_step_totals = None
        if totals[1].item() == 0:
            self.optimizer.zero_grad()
            raise ValueError('VLM optimizer step has no supervised tokens.')
        scale = world_size / totals[1]
        for parameter in self.vla.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale.to(parameter.grad.dtype))
        loss = (totals[0] / totals[1]).to(output['loss'].dtype)
        self.metric.commit(
            loss=loss,
            vlm_loss=loss,
            token_accuracy=(totals[2] / totals[1]).float(),
            supervised_tokens=totals[1].float())
        return loss

    def _save_vlm_assets(self, dataset):
        if self.train_task not in ('vlm',
                                   'mixed') or not overwatch.is_rank_zero():
            return
        asset_dir = Path(self.metric.run_dir) / 'vlm_assets'
        asset_dir.mkdir(parents=True, exist_ok=True)
        model = self._unwrap_vla()
        backbone = model.vlm_backbone
        native = (
            backbone.vlm if backbone is not None else getattr(
                model.llm_backbone, 'llm', model.llm_backbone))
        native.config.save_pretrained(asset_dir)
        if getattr(native, 'generation_config', None) is not None:
            native.generation_config.save_pretrained(asset_dir)
        for transform in getattr(dataset, 'transforms', []):
            save_assets = getattr(transform, 'save_pretrained', None)
            if callable(save_assets):
                save_assets(asset_dir)
        if self.tokenizer is not None:
            tokenizer = getattr(self.tokenizer, 'tokenizer', self.tokenizer)
            if callable(getattr(tokenizer, 'save_pretrained', None)):
                tokenizer.save_pretrained(asset_dir)

    def can_run_training_eval(self) -> bool:
        """Return whether the underlying VLA exposes a training-eval hook."""
        unwrapped_vla = self._unwrap_vla()
        training_eval_fn = getattr(unwrapped_vla, 'compute_training_eval',
                                   None)
        return callable(training_eval_fn)

    def run_training_eval(
        self,
        batch: Dict[str, Any],
        num_inference_steps: int,
        seed: int,
    ) -> Dict[str, Any]:
        """Execute a training-eval hook for an unsharded model.

        Distributed strategies that require a specialized execution path
        override this method. DDP keeps complete parameters on every rank, so
        calling the underlying model hook directly is safe.

        Args:
            batch: Collated evaluation batch.
            num_inference_steps: Number of diffusion inference steps.
            seed: Evaluation random seed.

        Returns:
            Training-evaluation output dictionary.
        """
        unwrapped_vla = self._unwrap_vla()
        training_eval_fn = getattr(unwrapped_vla, 'compute_training_eval',
                                   None)
        if not callable(training_eval_fn):
            raise RuntimeError(
                f'{unwrapped_vla.__class__.__name__} does not implement '
                '`compute_training_eval`.')
        return training_eval_fn(
            batch,
            num_inference_steps=num_inference_steps,
            seed=seed,
        )

    @staticmethod
    def _normalize_optimizer_cfg(optimizer: Optional[Dict]) -> Dict:
        if optimizer is None:
            raise ValueError('runner.optimizer must be provided.')
        optimizer_cfg = dict(optimizer)
        optimizer_type = optimizer_cfg.get('type', 'AdamW')
        if 'lr' not in optimizer_cfg:
            raise ValueError('optimizer.lr must be provided.')

        normalized_cfg = dict(optimizer_cfg)
        normalized_cfg['type'] = optimizer_type
        normalized_cfg['lr'] = float(normalized_cfg['lr'])

        if 'betas' in normalized_cfg:
            normalized_cfg['betas'] = tuple(
                float(beta) for beta in normalized_cfg['betas'])
            if len(normalized_cfg['betas']) != 2:
                raise ValueError(
                    'optimizer.betas must contain two values when provided.')
        if 'eps' in normalized_cfg:
            normalized_cfg['eps'] = float(normalized_cfg['eps'])
        if (normalized_cfg.get('weight_decay') is not None
                and 'weight_decay' in normalized_cfg):
            normalized_cfg['weight_decay'] = float(
                normalized_cfg['weight_decay'])
        normalized_cfg['paramwise_learning_rate'] = dict(
            normalized_cfg.get('paramwise_learning_rate', {}) or {})
        return normalized_cfg

    def _prepare_batch(self,
                       batch: Dict,
                       device: torch.device | int,
                       dtype: Optional[torch.dtype] = None) -> Dict:
        """Move tensor batch values to device and optionally cast floats.

        Floating point tensors are cast to ``dtype`` when provided. Integer
        and bool tensors keep their dtype.

        Args:
            batch (Dict): Input batch dictionary.
            device: Target device.
            dtype (torch.dtype): Optional floating point target dtype.

        Returns:
            Dict: Batch with tensors on the target device.
        """
        converted_batch = {}
        target_device = (
            torch.device('cuda', device)
            if isinstance(device, int) else device)

        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                if dtype is not None and value.dtype.is_floating_point:
                    converted_batch[key] = value.to(
                        device=target_device, dtype=dtype, non_blocking=True)
                else:
                    converted_batch[key] = value.to(
                        device=target_device, non_blocking=True)
            elif isinstance(value, dict):
                # Recursively handle nested dictionaries
                converted_batch[key] = self._prepare_batch(
                    value, device, dtype)
            elif isinstance(value, (list, tuple)):
                # Handle lists/tuples that may contain tensors
                converted_list = []
                for item in value:
                    if isinstance(item, torch.Tensor):
                        if dtype is not None and item.dtype.is_floating_point:
                            converted_list.append(
                                item.to(
                                    device=target_device,
                                    dtype=dtype,
                                    non_blocking=True))
                        else:
                            converted_list.append(
                                item.to(
                                    device=target_device, non_blocking=True))
                    elif isinstance(item, dict):
                        converted_list.append(
                            self._prepare_batch(item, device, dtype))
                    else:
                        converted_list.append(item)
                converted_batch[key] = (
                    tuple(converted_list)
                    if isinstance(value, tuple) else converted_list)
            else:
                # Keep non-tensor values as is
                converted_batch[key] = value

        return converted_batch

    def _convert_batch_to_dtype(self, batch: Dict, dtype: torch.dtype) -> Dict:
        """Convert floating point tensors in batch to specified dtype."""
        return self._prepare_batch(batch, self.device_id, dtype)

    @staticmethod
    def _shutdown_dataloader(dataloader: Optional[DataLoader]) -> None:
        """Stop DataLoader workers so they do not overlap with evaluation."""
        if dataloader is None:
            return

        iterator = getattr(dataloader, '_iterator', None)
        shutdown_fn = getattr(iterator, '_shutdown_workers', None)
        if callable(shutdown_fn):
            shutdown_fn()

    def cleanup(self) -> None:
        """Release training resources before launching evaluation."""
        if self._mixed_training is not None:
            self._mixed_training.close(self)
        self._shutdown_dataloader(self._active_dataloader)
        self._active_dataloader = None

        if self.optimizer is not None:
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except TypeError:
                self.optimizer.zero_grad()

        if self.vla is not None:
            try:
                self.vla.zero_grad(set_to_none=True)
            except TypeError:
                self.vla.zero_grad()

        self.optimizer = None
        self.lr_scheduler = None
        self._ema_params = None
        self.collator = None
        self.tokenizer = None
        self.vla = None
        self._loss_accumulator.clear()

        if hasattr(self, 'recent_losses'):
            self.recent_losses.clear()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, 'ipc_collect', None)
            if callable(ipc_collect):
                try:
                    ipc_collect()
                except RuntimeError:
                    pass

    @abstractmethod
    def save_checkpoint(
        self,
        run_dir: Path,
        global_step: int,
        epoch: int,
        train_loss: Optional[float] = None,
    ) -> None:
        """Save checkpoint including model, optimizer, and scheduler states.

        Subclasses should save:
        - Model state dict
        - Optimizer state dict
        - Scheduler state dict
        - Global step and epoch information
        """
        ...

    @abstractmethod
    def clip_grad_norm(self):
        """Clip gradient norm. Must be implemented by subclasses."""
        ...

    @abstractmethod
    def _load_model_state(self, checkpoint_model_state: dict) -> None:
        """Load model state from checkpoint.

        Args:
            checkpoint_model_state (dict): Model state dict from checkpoint.
        """
        ...

    @abstractmethod
    def _load_optimizer_state(self, checkpoint_optimizer_state: dict) -> bool:
        """Load optimizer state from checkpoint.

        Args:
            checkpoint_optimizer_state (dict): Optimizer state dict from
                checkpoint.

        Returns:
            bool: True if optimizer state was successfully loaded,
                False otherwise.
        """
        ...

    def resume(self) -> None:
        """Resume training from checkpoint if specified.

        This method handles:
        - Loading training state (global_step, epoch, etc.)
        - Loading optimizer state (delegated to subclasses)
        - Loading scheduler state
        - Synchronizing all ranks after resume
        """
        if self.resume_from is None:
            return

        if overwatch.is_rank_zero():
            overwatch.info(
                f'Resuming training from checkpoint: {self.resume_from}')
        checkpoint_path = self.resume_from
        if (getattr(self, 'checkpoint_storage', 'native') == 'streaming'
                and str(checkpoint_path).endswith('.json')):
            checkpoint_path = resolve_streaming_checkpoint(checkpoint_path)
        checkpoint_info = torch.load(
            checkpoint_path, map_location='cpu', weights_only=True)
        strict = getattr(self, 'strict_training_state', False)
        if strict:
            self._check_strict_checkpoint(checkpoint_info)
        mixed = getattr(self, '_mixed_training', None)
        if mixed is not None:
            required = {
                'model', 'optimizer_state_dict', 'scheduler_state_dict'
            }
            if not required.issubset(checkpoint_info):
                raise ValueError('Mixed resume needs a complete training '
                                 'checkpoint, including optimizer/scheduler.')
            mixed.load_state_dict(
                checkpoint_info.get('mixed_training'),
                checkpoint_info.get('global_step', 0))

        # Restore model state (delegated to subclasses for FSDP/DDP-specific
        # handling)
        if 'model' in checkpoint_info:
            if (getattr(self, 'ema_decay', None) is not None
                    and 'train_model' in checkpoint_info):
                self._load_model_state(checkpoint_info['model'])
                self._initialize_ema_parameters()
                self._load_model_state(checkpoint_info['train_model'])
            else:
                self._load_model_state(checkpoint_info['model'])

        # Restore training state
        if 'global_step' in checkpoint_info:
            self.metric.global_step = checkpoint_info['global_step']
        if 'epoch' in checkpoint_info:
            self.current_epoch = checkpoint_info['epoch']

        # Restore optimizer state (delegated to subclasses)
        # Store checkpoint_info as instance variable for subclasses to access
        # additional information (e.g., parameter mappings)
        if ('optimizer_state_dict' in checkpoint_info
                and self.optimizer is not None):
            checkpoint_optimizer_state = checkpoint_info[
                'optimizer_state_dict']
            # Store checkpoint_info temporarily for _load_optimizer_state
            # to access
            self._current_checkpoint_info = checkpoint_info
            try:
                success = self._load_optimizer_state(
                    checkpoint_optimizer_state)
                if not success:
                    if mixed is not None:
                        raise RuntimeError('Cannot restore mixed optimizer.')
                    if strict:
                        raise RuntimeError('Optimizer state was not restored.')
                    if overwatch.is_rank_zero():
                        overwatch.warning(
                            'Failed to load optimizer state. '
                            'Training will continue with fresh optimizer '
                            'state.')
            except Exception as e:
                if mixed is not None:
                    raise RuntimeError(
                        'Cannot restore mixed optimizer.') from e
                if strict:
                    raise
                if overwatch.is_rank_zero():
                    overwatch.warning(
                        f'Error loading optimizer state: {e}. '
                        f'Training will continue with fresh optimizer state.')
            finally:
                # Clean up temporary instance variable
                self._current_checkpoint_info = None
                # Ensure all ranks synchronize even if loading failed
                # This prevents deadlock if some ranks succeed and others fail
                if dist.is_initialized():
                    dist.barrier()

        # Restore scheduler state
        if ('scheduler_state_dict' in checkpoint_info
                and self.lr_scheduler is not None):
            try:
                self.lr_scheduler.load_state_dict(
                    checkpoint_info['scheduler_state_dict'])
                if overwatch.is_rank_zero():
                    overwatch.info('Scheduler state restored from checkpoint')
            except Exception as e:
                if mixed is not None:
                    raise RuntimeError(
                        'Cannot restore mixed scheduler.') from e
                if strict:
                    raise
                overwatch.warning(f'Failed to load scheduler state: {e}')

        if getattr(self, 'resume_data_progress', False):
            # Applied in run() once the dataset and epoch length are known.
            progress = checkpoint_info.get('data_progress')
            # Historical Shanghai checkpoints recorded the index in the
            # frozen training contract rather than in the data position.
            if (progress is not None
                    and 'sample_indices_sha256' not in progress):
                legacy_contract = checkpoint_info.get('new_training_contract')
                if isinstance(legacy_contract, dict):
                    legacy_digest = legacy_contract.get(
                        'training_index_sha256')
                    if legacy_digest is not None:
                        progress = dict(
                            progress, sample_indices_sha256=legacy_digest)
            self._pending_data_progress = progress
            if (self._pending_data_progress is None
                    and overwatch.is_rank_zero()):
                overwatch.warning(
                    'Checkpoint has no data progress; the data stream '
                    'restarts at the beginning of the current epoch.')

        if overwatch.is_rank_zero():
            overwatch.info(
                f'Resumed training from step {self.metric.global_step}, '
                f'epoch {self.current_epoch}')
        if dist.is_initialized():
            dist.barrier()
        if getattr(self, 'checkpoint_training_rng', False):
            self._restore_training_rng(checkpoint_info['runtime_rng_state'])

    def _collect_training_rng(self) -> Dict[str, Any]:
        """Capture each trainer's main process RNG before saving."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        algorithm, keys, position, has_gauss, cached = np.random.get_state()
        local = {
            'rank':
            rank,
            'python':
            random.getstate(),
            'numpy':
            dict(
                algorithm=algorithm,
                keys=keys.tolist(),
                position=position,
                has_gauss=has_gauss,
                cached_gaussian=cached),
            'torch_cpu':
            torch.get_rng_state(),
            'torch_cuda': (torch.cuda.get_rng_state(self.device_id)
                           if torch.cuda.is_available() else None),
        }
        ranks = [local]
        if dist.is_initialized():
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, local)
        return dict(ranks=ranks, worker_rng_replay=False)

    def _restore_training_rng(self, states: Dict[str, Any]) -> None:
        """Restore the saved main process stream for this rank."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        ranks = states['ranks']
        if len(ranks) != world or ranks[rank]['rank'] != rank:
            raise ValueError('Checkpoint RNG state does not match this rank')
        local = ranks[rank]
        cuda_state = local['torch_cuda']
        if (cuda_state is not None) != torch.cuda.is_available():
            raise ValueError('Checkpoint RNG device does not match this run')
        state = local['numpy']
        random.setstate(local['python'])
        np.random.set_state(
            (state['algorithm'], np.asarray(state['keys'], dtype=np.uint32),
             state['position'], state['has_gauss'], state['cached_gaussian']))
        torch.set_rng_state(local['torch_cpu'])
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, self.device_id)

    def _check_strict_checkpoint(self, checkpoint_info: Dict) -> None:
        """Reject checkpoints that cannot restore the full training state."""
        required = ['model', 'global_step', 'epoch']
        if self.optimizer is not None:
            required.append('optimizer_state_dict')
        if self.lr_scheduler is not None:
            required.append('scheduler_state_dict')
        ema_decay = getattr(self, 'ema_decay', None)
        if ema_decay is not None:
            required.append('train_model')
        if getattr(self, 'resume_data_progress', False):
            required.append('data_progress')
        if getattr(self, 'checkpoint_training_rng', False):
            required.append('runtime_rng_state')
        missing = [key for key in required if key not in checkpoint_info]
        if missing:
            raise KeyError(f'Checkpoint lacks training state: {missing}')
        if ema_decay is None and 'train_model' in checkpoint_info:
            raise ValueError('Checkpoint holds EMA weights but EMA is off.')
        saved_decay = checkpoint_info.get('ema_decay')
        if ema_decay is not None and saved_decay != ema_decay:
            raise ValueError(f'Checkpoint EMA decay {saved_decay} differs '
                             f'from configured {ema_decay}.')

    def _data_progress_signature(self, dataset) -> Dict[str, Any]:
        """Settings that must match for a saved data position to be valid."""
        signature = {
            'world_size': overwatch.world_size(),
            'per_device_batch_size': self.per_device_batch_size,
            'grad_accumulation_steps': self.grad_accumulation_steps,
            'num_workers': self.per_device_num_workers,
            'sharding_strategy': self.dataset_sharding_strategy,
            'dataset_length': len(dataset),
            'steps_per_epoch': self.steps_per_epoch,
            'dataset_seed': getattr(dataset, 'seed', None),
            'shuffle': getattr(dataset, 'shuffle', None),
            'reshuffle_each_epoch': getattr(dataset, 'reshuffle_each_epoch',
                                            None),
        }

        leaf = getattr(dataset, 'dataset', dataset)
        index_digest = getattr(leaf, 'sample_indices_sha256', None)
        if index_digest is not None:
            signature['sample_indices_sha256'] = index_digest
        manifest_digest = getattr(leaf, 'manifest_sha256', None)
        if manifest_digest is not None:
            signature['manifest_sha256'] = manifest_digest
        return signature

    def _data_progress_state(self) -> Dict[str, Any]:
        """Data position after the optimizer steps completed so far."""
        state = {
            'version': 1,
            'epoch': int(self.current_epoch),
            'epoch_step': int(self._epoch_step_count),
        }
        state.update(self._data_progress_signature(self._train_dataset))
        return state

    def _apply_data_progress(self, dataset) -> None:
        """Position the data stream after the samples already trained on."""
        progress = getattr(self, '_pending_data_progress', None)
        self._pending_data_progress = None
        if not getattr(self, 'resume_data_progress', False) or not progress:
            return
        if progress.get('version') != 1:
            raise ValueError(f'Unsupported data progress: {progress!r}')
        current = self._data_progress_signature(dataset)
        mismatched = {
            key: (progress.get(key), value)
            for key, value in current.items() if progress.get(key) != value
        }
        if mismatched:
            raise ValueError('Cannot resume the data position because these '
                             f'settings changed (saved, current): '
                             f'{mismatched}')
        steps_per_epoch = self.steps_per_epoch
        epoch, epoch_step = divmod(
            int(progress['epoch']) * steps_per_epoch +
            int(progress['epoch_step']), steps_per_epoch)
        if epoch * steps_per_epoch + epoch_step != self.metric.global_step:
            raise ValueError(
                f'Data progress epoch {progress["epoch"]} step '
                f'{progress["epoch_step"]} does not match global_step '
                f'{self.metric.global_step} with {steps_per_epoch} steps per '
                'epoch.')
        set_resume_position = getattr(dataset, 'set_resume_position', None)
        if not callable(set_resume_position):
            raise TypeError(f'{type(dataset).__name__} cannot resume a data '
                            'position.')
        set_resume_position(epoch, epoch_step * self.grad_accumulation_steps,
                            self.per_device_batch_size)
        self.current_epoch = epoch
        self._resume_epoch_step = epoch_step
        if overwatch.is_rank_zero():
            overwatch.info(f'Resuming data at epoch {epoch}, step '
                           f'{epoch_step}/{steps_per_epoch}.')

    def _is_milestone_checkpoint(self, file_name: str) -> bool:
        interval = getattr(self, 'milestone_interval', None)
        match = re.match(r'step-(\d+)-', file_name)
        return bool(interval and match and int(match.group(1)) % interval == 0)

    def _initialize_ema_parameters(self) -> None:
        """Create FP32/local-shard EMA buffers from current parameters."""
        if (getattr(self, 'ema_decay', None) is None
                or getattr(self, '_ema_params', None) is not None):
            return
        self._ema_params = {
            name: parameter.detach().clone()
            for name, parameter in self.vla.named_parameters()
        }

    @torch.no_grad()
    def _update_ema_parameters(self) -> None:
        if getattr(self, 'ema_decay', None) is None:
            return
        self._initialize_ema_parameters()
        one_minus_decay = 1.0 - self.ema_decay
        for name, parameter in self.vla.named_parameters():
            shadow = self._ema_params[name]
            if shadow.shape != parameter.shape:
                raise RuntimeError(f'EMA parameter shape changed for {name}: '
                                   f'{shadow.shape} != {parameter.shape}.')
            shadow.lerp_(parameter.detach(), one_minus_decay)

    @contextlib.contextmanager
    def _use_ema_parameters(self):
        """Temporarily expose EMA weights through the wrapped model."""
        if getattr(self, '_ema_params', None) is None:
            yield
            return
        current = {}
        with torch.no_grad():
            for name, parameter in self.vla.named_parameters():
                current[name] = parameter.detach().clone()
                parameter.copy_(self._ema_params[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in self.vla.named_parameters():
                    parameter.copy_(current[name])

    def _should_save_step_checkpoint(self) -> bool:
        """Check if checkpoint should be saved (step-based)."""
        step = self.metric.global_step
        return step == self.max_steps or step % self.save_iter_interval == 0

    def _should_save_epoch_checkpoint(self) -> bool:
        """Check if checkpoint should be saved (epoch-based)."""
        return (self.current_epoch % self.save_epoch_interval) == 0

    def _get_effective_dataset_size(self, dataset, sampler):
        """Get effective dataset size for finite and sampler-backed datasets.

        Args:
            dataset: The dataset object.
            sampler: The sampler used in DataLoader.
        """
        if sampler is not None:
            # Effective size after DistributedSampler processing
            return len(sampler)
        else:
            try:
                dataset_len = len(dataset)
                # If dataset has a finite length, use it
                return dataset_len // self.per_device_batch_size
            except (TypeError, AttributeError):
                return None

    def _estimate_steps_per_epoch(self, dataset, sampler):
        """Estimate steps per epoch for finite and sampler-backed datasets."""
        if sampler is not None:
            # Effective size after DistributedSampler processing
            return len(sampler)
        else:
            dataset_len = len(dataset)
            # If dataset has a finite length, use it
            return math.ceil(dataset_len / self.global_batch_size)

    @staticmethod
    def _build_dataloader_generator() -> Optional[torch.Generator]:
        seed = os.environ.get('EXPERIMENT_GLOBAL_SEED')
        if seed is None:
            return None

        generator = torch.Generator()
        generator.manual_seed(int(seed) + overwatch.rank())
        return generator

    @staticmethod
    def _tensor_for_safetensors(tensor):
        """Return a contiguous tensor for safetensors export."""
        if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
            return tensor.contiguous()
        return tensor

    @staticmethod
    def _flatten_model_state_dict(model_state_dicts):
        """Pack flat/nested model weights using the native export rules."""
        flat_dict = {}
        for key, value in model_state_dicts.items():
            if isinstance(value, dict):
                for sub_key, tensor in value.items():
                    flat_dict[f'{key}.{sub_key}'] = (
                        BaseTrainRunner._tensor_for_safetensors(tensor))
            elif isinstance(value, torch.Tensor):
                flat_dict[key] = BaseTrainRunner._tensor_for_safetensors(value)
        return flat_dict

    @staticmethod
    def _save_model_safetensors(model_state_dicts, safetensors_path):
        """Save flat or nested weights in the native safetensors format."""
        flat_dict = BaseTrainRunner._flatten_model_state_dict(
            model_state_dicts)
        if flat_dict:
            save_file(flat_dict, safetensors_path)

    def _cleanup_old_checkpoints(self, checkpoint_dir: str):
        """Clean up old checkpoint files, keeping only the most recent ones."""
        if self.max_keep_ckpts is None:
            return
        ckpt_files = sorted(
            [
                f for f in os.listdir(checkpoint_dir)
                if f.endswith('.pt') and f != 'latest-checkpoint.pt'
            ],
            key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)))
        if len(ckpt_files) > self.max_keep_ckpts:
            for old_ckpt in ckpt_files[:-self.max_keep_ckpts]:
                try:
                    os.remove(os.path.join(checkpoint_dir, old_ckpt))
                    overwatch.info(f'Removed old checkpoint: {old_ckpt}')
                    sf_file = old_ckpt.replace('.pt', '.safetensors')
                    sf_path = os.path.join(checkpoint_dir, sf_file)
                    if self._is_milestone_checkpoint(old_ckpt):
                        overwatch.info(f'Kept milestone weights: {sf_file}')
                    elif os.path.exists(sf_path):
                        os.remove(sf_path)
                        overwatch.info(f'Removed old safetensors: {sf_file}')
                except Exception as e:
                    overwatch.warning(
                        f'Failed to remove checkpoint {old_ckpt}: {e}')

    def _resolve_lr_scheduler_cfg(self) -> Dict:
        if self.lr_scheduler_cfg is None:
            raise ValueError('runner.lr_scheduler must be provided.')
        return dict(self.lr_scheduler_cfg)

    def _setup_optimizer_and_scheduler(
        self,
        n_train_examples: int,
    ) -> None:
        """Setup optimizer and learning rate scheduler policy."""
        n_train_examples = math.ceil(
            n_train_examples / self.global_batch_size) * self.global_batch_size
        if self.max_steps is None:
            self.num_training_steps = (
                n_train_examples * self.max_epochs) // self.global_batch_size
        else:
            self.num_training_steps = self.max_steps

        scheduler_cfg = self._resolve_lr_scheduler_cfg()
        self.lr_scheduler = build_lr_scheduler_from_cfg(scheduler_cfg)
        self.lr_scheduler_policy_type = scheduler_cfg['type']
        self.optimizer, self.lr_scheduler = self.lr_scheduler.build(self)

    def _get_log_lr(self) -> float:
        if hasattr(self.lr_scheduler, 'get_log_lr'):
            return self.lr_scheduler.get_log_lr(self)
        return self.lr_scheduler.get_last_lr()[0]

    def run(self, vla_dataset, eval_dataset=None) -> None:
        """Train the VLA model."""
        if self._mixed_training is not None:
            return self._mixed_training.run(self, vla_dataset, eval_dataset)
        self._save_vlm_assets(vla_dataset)
        if (getattr(self, 'resume_data_progress', False)
                and self.training_mode != 'step_based'):
            raise ValueError('resume_data_progress requires max_steps.')
        self._train_dataset = vla_dataset
        self._configure_dataset_sharding(vla_dataset)
        training_eval_dataset = (
            vla_dataset if eval_dataset is None else eval_dataset)
        # Setup dataloader
        sampler = torch.utils.data.distributed.DistributedSampler(
            vla_dataset,
            num_replicas=overwatch.world_size(),
            rank=overwatch.rank(),
            shuffle=True,
            drop_last=False) if self.sampler == 'distributed' else None

        use_workers = self.per_device_num_workers > 0
        dataloader = DataLoader(
            vla_dataset,
            batch_size=self.per_device_batch_size,
            sampler=sampler,
            collate_fn=self.collator,
            num_workers=self.per_device_num_workers,
            worker_init_fn=worker_init_function,
            generator=self._build_dataloader_generator(),
            pin_memory=True,
            prefetch_factor=2 if use_workers else None,
            persistent_workers=use_workers)

        # Calculate steps per epoch
        self.steps_per_epoch = self._get_steps_per_epoch(vla_dataset)
        self._log_training_info(vla_dataset)
        self.resume()
        self._apply_data_progress(vla_dataset)
        self._initialize_ema_parameters()

        # Dispatch to training mode specific loop
        self.vla.train()
        self.optimizer.zero_grad()
        self._active_dataloader = dataloader

        try:
            if self.training_mode == 'step_based':
                self._sync_step_based_epoch_with_global_step()
                return self._run_step_based(dataloader, sampler,
                                            training_eval_dataset)
            else:
                return self._run_epoch_based(dataloader, sampler,
                                             training_eval_dataset)
        finally:
            self._shutdown_dataloader(self._active_dataloader)
            self._active_dataloader = None
            gc.collect()

    def _configure_dataset_sharding(self, dataset: Any) -> None:
        """Configure the dataset sharding strategy before worker startup.

        Args:
            dataset: Training dataset to configure before worker startup.
        """
        strategy = self.dataset_sharding_strategy
        configure_sharding = getattr(dataset, 'configure_sharding', None)

        if strategy == 'round_robin':
            if callable(configure_sharding):
                configure_sharding(
                    strategy='round_robin',
                    batch_size=self.per_device_batch_size,
                )
        elif strategy == 'blockwise':
            if not callable(configure_sharding):
                raise TypeError(
                    '`dataset_sharding_strategy="blockwise"` requires a '
                    'dataset with `configure_sharding()` support.')
            configure_sharding(
                strategy='blockwise',
                batch_size=self.per_device_batch_size,
            )
        else:
            raise ValueError(
                '`dataset_sharding_strategy` must be either "round_robin" '
                f'or "blockwise", got {strategy!r}.')

    def _next_batch(self, dataloader, dataloader_iter, sampler):
        """Fetch a micro-batch, restarting the iterator if it ends."""
        while True:
            if dataloader_iter is None:
                self._set_dataloader_epoch(dataloader, sampler)
                dataloader_iter = iter(dataloader)

            try:
                return next(dataloader_iter), dataloader_iter
            except StopIteration:
                # Preserve legacy VLA iterator/sampler epoch semantics.
                # Only VLM with a known step budget lets the outer loop
                # own this counter: filling its last accumulation window
                # can restart a finite loader, but must not count the same
                # epoch twice and end training early.
                if self.train_task != 'vlm' or not self.steps_per_epoch:
                    self.current_epoch += 1
                dataloader_iter = None

    def _set_dataloader_epoch(self, dataloader, sampler) -> None:
        """Synchronize sampler and iterable-dataset shuffle epochs.

        Args:
            dataloader: Training DataLoader whose dataset may expose
                ``set_epoch``.
            sampler: Optional distributed sampler.
        """
        if sampler:
            sampler.set_epoch(self.current_epoch)
        set_epoch = getattr(dataloader.dataset, 'set_epoch', None)
        if callable(set_epoch):
            set_epoch(self.current_epoch)

    def _run_accumulated_training_step(self, dataloader, dataloader_iter,
                                       sampler):
        """Run one optimizer step made of one or more micro-batches."""
        if self._mixed_training is not None:
            return self._mixed_training.step(self), dataloader_iter
        losses = []
        for micro_step in range(self.grad_accumulation_steps):
            batch, dataloader_iter = self._next_batch(dataloader,
                                                      dataloader_iter, sampler)
            should_step = micro_step == self.grad_accumulation_steps - 1
            # Skip the DDP/FSDP gradient all-reduce on non-final
            # micro-steps; gradients are synchronized only once when the
            # accumulated optimizer step is taken.
            with self._grad_sync_context(should_sync=should_step):
                loss = self._training_step(batch, should_step=should_step)
            losses.append(loss.detach())
        mean_loss = (
            losses[-1]
            if self.train_task == 'vlm' else torch.stack(losses).mean())
        return float(mean_loss.item()), dataloader_iter

    def _grad_sync_context(self, should_sync: bool):
        """Return the gradient synchronization context for a micro-step.

        For DDP/FSDP-wrapped models, ``no_sync()`` suppresses the gradient
        all-reduce during ``backward``. We only need to synchronize on the
        last micro-step of a gradient-accumulation window, which cuts the
        gradient communication volume by a factor of
        ``grad_accumulation_steps``. Falls back to a no-op context for the
        final micro-step, single-GPU runs, or any model lacking
        ``no_sync``.
        """
        if should_sync:
            return contextlib.nullcontext()
        no_sync = getattr(self.vla, 'no_sync', None)
        if callable(no_sync):
            return no_sync()
        return contextlib.nullcontext()

    def _run_step_based(self, dataloader, sampler,
                        training_eval_dataset) -> str:
        """Step-based training loop. Handles infinite dataloaders."""
        with tqdm(
                total=self.max_steps,
                desc=self.metric.get_status(),
                leave=False,
                disable=not overwatch.is_rank_zero(),
                initial=self.metric.global_step) as progress:

            dataloader_iter = None
            # Nonzero only when a saved data position was restored.
            epoch_step_count = getattr(self, '_resume_epoch_step', 0)
            self._resume_epoch_step = 0

            while self.metric.global_step < self.max_steps:
                loss, dataloader_iter = self._run_accumulated_training_step(
                    dataloader, dataloader_iter, sampler)
                self._loss_accumulator.append(loss)
                epoch_step_count += 1
                self._epoch_step_count = epoch_step_count

                # Update metrics
                self.metric.commit(
                    global_step=self.metric.global_step + 1,
                    epoch=self.current_epoch,
                    lr=self._get_log_lr())
                if self._mixed_training is not None:
                    status = self.metric.push(
                        extra_metrics=self._mixed_training.step_metrics)
                else:
                    status = self.metric.push()
                progress.set_description(status, refresh=False)
                progress.update()
                if (self.evaluator is not None
                        and self.evaluator.should_run(self)):
                    self.evaluator.run(self, training_eval_dataset)

                # Save checkpoint
                if self._should_save_step_checkpoint():
                    self._save_and_sync()

                # For infinite dataloaders: check epoch boundary by step count
                if (self.steps_per_epoch
                        and epoch_step_count >= self.steps_per_epoch):
                    self.current_epoch += 1
                    epoch_step_count = 0
                    self._epoch_step_count = 0
                    dataloader_iter = None

        return self._get_checkpoint_path()

    def _sync_step_based_epoch_with_global_step(self) -> None:
        """Keep step-based epoch display derived from the global step.

        Step-based training does not persist dataloader iterator position, so
        after resume the least surprising epoch value is the completed number
        of full dataset passes implied by ``global_step``.
        """
        if (self.training_mode != 'step_based' or not self.steps_per_epoch
                or self.metric.global_step == 0):
            return

        expected_epoch = self.metric.global_step // self.steps_per_epoch
        if self.current_epoch == expected_epoch:
            return

        if overwatch.is_rank_zero():
            overwatch.warning(
                'Correcting step-based epoch from '
                f'{self.current_epoch} to {expected_epoch} based on '
                f'global_step={self.metric.global_step} and '
                f'steps_per_epoch={self.steps_per_epoch}.')
        self.current_epoch = expected_epoch
        if hasattr(self.metric, 'epoch'):
            self.metric.epoch = expected_epoch

    def _run_epoch_based(self, dataloader, sampler,
                         training_eval_dataset) -> str:
        """Epoch-based training with nested progress bars. Handles
            infinite dataloaders.

        Args:
            dataloader: The dataloader object.
            sampler: The sampler used in DataLoader.

        Returns:
            str: The path to the latest checkpoint.
        """
        with tqdm(
                total=self.max_epochs,
                desc='Epochs',
                leave=False,
                disable=not overwatch.is_rank_zero(),
                initial=self.current_epoch) as epoch_pbar:

            while self.current_epoch < self.max_epochs:
                self._set_dataloader_epoch(dataloader, sampler)
                dataloader_iter = iter(dataloader)
                epoch_step_count = 0
                iter_total = self.steps_per_epoch or len(dataloader)

                with tqdm(
                        total=iter_total,
                        desc=f'Epoch {self.current_epoch}',
                        leave=False,
                        disable=not overwatch.is_rank_zero()) as iter_pbar:

                    while True:
                        loss, dataloader_iter = \
                            self._run_accumulated_training_step(
                                dataloader, dataloader_iter, sampler)
                        self._loss_accumulator.append(loss)
                        epoch_step_count += 1

                        # Update metrics
                        self.metric.commit(
                            global_step=self.metric.global_step + 1,
                            epoch=self.current_epoch,
                            lr=self._get_log_lr())
                        iter_pbar.set_description(self.metric.push())
                        iter_pbar.update()
                        if (self.evaluator is not None
                                and self.evaluator.should_run(self)):
                            self.evaluator.run(self, training_eval_dataset)

                        # For infinite dataloaders: end epoch by step count
                        if (self.steps_per_epoch
                                and epoch_step_count >= self.steps_per_epoch):
                            break

                # Epoch completed
                self.current_epoch += 1
                epoch_pbar.update()

                # Save checkpoint at epoch end
                if self._should_save_epoch_checkpoint():
                    self._save_and_sync()

        return self._get_checkpoint_path()

    def _get_steps_per_epoch(self, vla_dataset) -> Optional[int]:
        """Calculate steps per epoch from dataset or estimate."""
        try:
            return math.ceil(len(vla_dataset) / self.global_batch_size)
        except (TypeError, AttributeError):
            return self._estimate_steps_per_epoch(vla_dataset, None)

    def _log_training_info(self, vla_dataset):
        """Log training configuration."""
        if not overwatch.is_rank_zero():
            return
        try:
            overwatch.info(f'Dataset length: {len(vla_dataset)}')
        except (TypeError, AttributeError):
            overwatch.info('Dataset length: unknown (infinite iterator)')
        overwatch.info(
            f'Training: mode={self.training_mode}, epochs={self.max_epochs}, '
            f'steps/epoch={self.steps_per_epoch}, '
            f'batch={self.global_batch_size} '
            f'({self.per_device_batch_size}x{overwatch.world_size()}'
            f'x{self.grad_accumulation_steps})')

    def _vla_accepts_kwarg(self, key: str) -> bool:
        """Return whether the wrapped VLA forward accepts ``key``."""
        cache = getattr(self, '_vla_accepts_kwarg_cache', {})
        if key in cache:
            return cache[key]

        module = self._unwrap_vla()
        signature = inspect.signature(module.forward)
        accepts = key in signature.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values())
        cache[key] = accepts
        self._vla_accepts_kwarg_cache = cache
        return accepts

    @staticmethod
    def _collect_output_loss_metrics(output) -> Dict[str, torch.Tensor]:
        """Collect scalar loss components and policy diagnostics."""
        if not hasattr(output, 'items'):
            return {}

        metrics = {}
        reserved_keys = {'loss'}
        metric_aliases = {
            'action_accuracy': 'action_accuracy',
            'action_l1_loss': 'l1_loss',
        }
        for key, value in output.items():
            if key in reserved_keys:
                continue
            metric_key = metric_aliases.get(key)
            if metric_key is None and (key.startswith('loss_')
                                       or key.endswith('_loss')):
                metric_key = key
            if metric_key is None:
                continue
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                metrics[metric_key] = value
        return metrics

    def _training_step(self, batch, should_step: bool = True) -> torch.Tensor:
        """Execute single training step: forward, backward, optimize."""
        mixed = self._mixed_training
        task = mixed.active_task if mixed is not None else self.train_task
        if task not in ('vla', 'vlm'):
            raise ValueError('Select a task before a mixed training step.')
        self.lr_scheduler.prepare_step(self)
        # OpenPI keeps observations/actions and master parameters in FP32.
        # Autocast is responsible only for BF16 transformer compute.
        batch_dtype = (
            self.mixed_precision_dtype if self.enable_mixed_precision_training
            and not self.keep_params_fp32 else None)
        batch = self._prepare_batch(batch, self.device_id, batch_dtype)
        if ('sample_weight' in batch
                and not self._vla_accepts_kwarg('sample_weight')):
            batch = dict(batch)
            batch.pop('sample_weight')
        with torch.autocast(
                'cuda',
                dtype=self.mixed_precision_dtype,
                enabled=self.enable_mixed_precision_training):
            if mixed is not None and task == 'vla':
                output = self.vla(
                    task='vla', return_loss_statistics=True, **batch)
            else:
                output: CausalLMOutputWithPast = (
                    self.vla(task='vlm', **batch)
                    if task == 'vlm' else self.vla(**batch))
            loss = output['loss']
            loss_metrics = self._collect_output_loss_metrics(output)

        if mixed is not None:
            loss = mixed.backward(self, output, should_step)
        elif self.train_task == 'vlm':
            totals = torch.stack([
                output[key].detach().double()
                for key in ('loss_sum', 'num_tokens', 'num_correct')
            ])
            if self._vlm_step_totals is None:
                self._vlm_step_totals = totals
            else:
                self._vlm_step_totals += totals
            output['loss_sum'].backward()
            if should_step:
                loss = self._finish_vlm_accumulation(output)
        else:
            self.metric.commit(loss=loss, **loss_metrics)
            (loss / self.grad_accumulation_steps).backward()

        # Commit per-dataset metrics
        if overwatch.is_rank_zero() and all(k in output for k in [
                'action_accuracy_ds', 'action_l1_loss_ds', 'ds_names'
        ]):  # noqa: E501
            for ds, acc, l1 in zip(output['ds_names'],
                                   output['action_accuracy_ds'],
                                   output['action_l1_loss_ds']):
                self.metric.commit_for_dataset(
                    dataset_name=ds.decode(), action_accuracy=acc, l1_loss=l1)

        if not should_step:
            return loss.detach()

        # Gradient step with fallback on optimizer state mismatch
        self.clip_grad_norm()
        try:
            self.optimizer.step()
        except RuntimeError as e:
            if mixed is not None:
                raise
            message = str(e).lower()
            mismatch = 'size' in message or 'shape' in message
            if mismatch and not getattr(self, 'strict_training_state', False):
                self._reinit_optimizer()
                self.optimizer.step()
            else:
                raise
        self._update_ema_parameters()
        self.lr_scheduler.step(self)
        self.optimizer.zero_grad()

        # Custom hook for subclasses
        if hasattr(self, '_custom_training_step'):
            custom_loss = self._custom_training_step(batch, output, loss)
            if custom_loss is not None:
                loss = loss.detach().new_tensor(custom_loss)

        return loss

    def _reinit_optimizer(self):
        """Reinitialize optimizer on state mismatch."""
        if overwatch.is_rank_zero():
            overwatch.warning('Optimizer state mismatch. Reinitializing.')
        last_lrs = self.lr_scheduler.get_last_lr()
        self.optimizer = self.lr_scheduler.build_optimizer(self)
        for group, lr in zip(self.optimizer.param_groups, last_lrs):
            group['lr'] = lr
        self.lr_scheduler.bind_optimizer(self.optimizer)
        self.lr_scheduler.prepare_step(self)
        self.optimizer_state_loaded = False

    def _save_and_sync(self, loss_value: float = None):
        """Save checkpoint and synchronize.

        Uses averaged loss over the checkpoint interval if available.
        """
        # Use averaged loss if accumulated, otherwise use provided value
        if self._loss_accumulator:
            avg_loss = sum(self._loss_accumulator) / len(
                self._loss_accumulator)
            self._loss_accumulator.clear()
        else:
            avg_loss = loss_value

        self.save_checkpoint(self.metric.run_dir, self.metric.global_step,
                             self.current_epoch, avg_loss)
        dist.barrier()

    def _get_checkpoint_path(self) -> str:
        """Get latest checkpoint path."""
        if getattr(self, 'checkpoint_storage', 'native') == 'streaming':
            return resolve_streaming_checkpoint(
                Path(self.metric.run_dir) / 'checkpoints' /
                'latest-checkpoint.json')
        return os.path.join(self.metric.run_dir, 'checkpoints',
                            'latest-checkpoint.pt')
