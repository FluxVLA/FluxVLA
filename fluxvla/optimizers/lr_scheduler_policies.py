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

import math
from typing import Dict, Optional

from torch.optim import AdamW
from torch.optim.lr_scheduler import (CosineAnnealingLR, LambdaLR, LinearLR,
                                      SequentialLR)

from fluxvla.engines.utils.builder import build_optimizer_from_cfg
from fluxvla.engines.utils.root import LR_SCHEDULERS
from .schedulers import (get_constant_schedule,
                         get_constant_schedule_with_warmup,
                         get_cosine_schedule_with_warmup,
                         get_cosine_with_min_lr_schedule_with_warmup,
                         get_linear_schedule_with_warmup,
                         get_step_based_schedule)


class BaseLRSchedulerPolicy:
    """Build and advance optimizer-specific learning rate schedules."""

    def __init__(self, **kwargs) -> None:
        if kwargs:
            fields = ', '.join(sorted(kwargs))
            raise TypeError(f'Unexpected LR scheduler config field(s) for '
                            f'{self.__class__.__name__}: {fields}')
        self.optimizer = None
        self.scheduler = None

    @staticmethod
    def _canonicalize_param_name(name: str) -> str:
        canonical_name = name
        while canonical_name.startswith('module.'):
            canonical_name = canonical_name.removeprefix('module.')
        while canonical_name.startswith('_fsdp_wrapped_module.'):
            canonical_name = canonical_name.removeprefix(
                '_fsdp_wrapped_module.')
        return canonical_name.replace('._fsdp_wrapped_module.', '.')

    def _get_param_lr(self, runner, name: str) -> float:
        optimizer_cfg = runner.optimizer_cfg
        paramwise_lr = optimizer_cfg.get('paramwise_learning_rate', {})
        if not paramwise_lr:
            return float(optimizer_cfg['lr'])

        canonical_name = self._canonicalize_param_name(name)
        matched_lr = float(optimizer_cfg['lr'])
        matched_len = -1
        for prefix, lr in paramwise_lr.items():
            if (canonical_name.startswith(prefix)
                    and len(prefix) > matched_len):
                matched_lr = float(lr)
                matched_len = len(prefix)
        return matched_lr

    def build_param_groups(self, runner, weight_decay=None):
        optimizer_cfg = runner.optimizer_cfg
        paramwise_lr = optimizer_cfg.get('paramwise_learning_rate', {})
        exclude_1d = optimizer_cfg.get('exclude_1d_from_weight_decay', True)
        weight_decay_all_params = optimizer_cfg.get('weight_decay_all_params',
                                                    False)
        decay_all_params = weight_decay_all_params or not exclude_1d
        if weight_decay is None:
            weight_decay = optimizer_cfg.get('weight_decay')
        if not paramwise_lr and weight_decay is None:
            return [
                param for param in runner.vla.parameters()
                if param.requires_grad
            ]
        if not paramwise_lr and decay_all_params:
            return [{
                'params': [
                    param for param in runner.vla.parameters()
                    if param.requires_grad
                ],
                'weight_decay':
                weight_decay,
            }]
        if not paramwise_lr:
            decay, no_decay = [], []
            for name, param in runner.vla.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith('.bias'):
                    no_decay.append(param)
                else:
                    decay.append(param)
            return [{
                'params': decay,
                'weight_decay': weight_decay
            }, {
                'params': no_decay,
                'weight_decay': 0.0
            }]

        groups = {}
        for name, param in runner.vla.named_parameters():
            if not param.requires_grad:
                continue
            lr = self._get_param_lr(runner, name)
            decay = 0.0
            if decay_all_params and weight_decay is not None:
                decay = float(weight_decay)
            elif (weight_decay is not None and param.ndim > 1
                  and not name.endswith('.bias')):
                decay = float(weight_decay)
            key = (lr, decay)
            if key not in groups:
                group = {'params': [], 'lr': lr}
                if weight_decay is not None:
                    group['weight_decay'] = decay
                groups[key] = group
            groups[key]['params'].append(param)
        return list(groups.values())

    @staticmethod
    def _optimizer_build_cfg(runner) -> Dict:
        optimizer_cfg = runner.optimizer_cfg
        optimizer_kwargs = dict(optimizer_cfg)
        optimizer_kwargs.pop('paramwise_learning_rate', None)
        optimizer_kwargs.pop('weight_decay_all_params', None)
        optimizer_kwargs.pop('weight_decay', None)
        optimizer_kwargs.pop('exclude_1d_from_weight_decay', None)
        return optimizer_kwargs

    def build_optimizer(self, runner, weight_decay=None):
        groups = self.build_param_groups(runner, weight_decay)
        return build_optimizer_from_cfg(
            self._optimizer_build_cfg(runner), default_args={'params': groups})

    def build_scheduler(self, runner, optimizer):
        raise NotImplementedError

    def build(self, runner, weight_decay=None):
        runner.optimizer = self.build_optimizer(runner, weight_decay)
        self.optimizer = runner.optimizer
        self.scheduler = self.build_scheduler(runner, runner.optimizer)
        self.prepare_step(runner)
        return runner.optimizer, self

    def prepare_step(self, runner) -> None:
        pass

    def step(self, runner) -> None:
        if self.scheduler is not None:
            self.scheduler.step()

    def get_last_lr(self):
        if self.scheduler is None:
            return []
        return self.scheduler.get_last_lr()

    def state_dict(self):
        if self.scheduler is None:
            return {}
        return self.scheduler.state_dict()

    def load_state_dict(self, state_dict) -> None:
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state_dict)

    def bind_optimizer(self, optimizer) -> None:
        self.optimizer = optimizer
        if self.scheduler is not None and hasattr(self.scheduler, 'optimizer'):
            self.scheduler.optimizer = optimizer


@LR_SCHEDULERS.register_module(name='constant+cosine-decay')
class ConstantCosineDecayScheduler(BaseLRSchedulerPolicy):
    """Hold LR for stable_steps completed updates, then decay to zero."""

    def __init__(self, stable_steps: int, decay_steps: Optional[int] = None):
        super().__init__()
        if decay_steps is not None and decay_steps <= 0:
            raise ValueError('decay_steps must be positive when provided')
        self.stable_steps = stable_steps
        self.decay_steps = decay_steps

    def build_scheduler(self, runner, optimizer):
        total = self.decay_steps or runner.num_training_steps
        if not 0 <= self.stable_steps < total:
            raise ValueError('stable_steps must be in [0, num_training_steps)')

        def multiplier(completed):
            decay = max(0, min(total, completed) - self.stable_steps)
            phase = decay / (total - self.stable_steps)
            return 0.5 * (1 + math.cos(math.pi * phase))

        return LambdaLR(optimizer, multiplier)


@LR_SCHEDULERS.register_module(name=['constant', 'ConstantLRScheduler'])
class ConstantLRScheduler(BaseLRSchedulerPolicy):

    def build_scheduler(self, runner, optimizer):
        return get_constant_schedule(optimizer)


@LR_SCHEDULERS.register_module(
    name=['linear-warmup+constant', 'LinearWarmupConstantLRScheduler'])
class LinearWarmupConstantLRScheduler(BaseLRSchedulerPolicy):

    def __init__(self, warmup_steps: int = 0, **kwargs) -> None:
        super().__init__(**kwargs)
        if warmup_steps < 0:
            raise ValueError('warmup_steps must be non-negative')
        self.warmup_steps = warmup_steps

    def build_scheduler(self, runner, optimizer):
        return get_constant_schedule_with_warmup(
            optimizer, num_warmup_steps=self.warmup_steps)


@LR_SCHEDULERS.register_module(
    name=['linear-warmup+cosine-decay', 'LinearWarmupCosineDecayLRScheduler'])
class LinearWarmupCosineDecayLRScheduler(BaseLRSchedulerPolicy):
    """Linear-warmup cosine scheduler shared by HF and OpenPI recipes.

    The default ``huggingface`` style preserves the historical
    ``linear-warmup+cosine-decay`` behavior and optionally supports a minimum
    learning rate. The ``openpi`` style preserves OpenPI's one-step-shifted
    warmup and clamps the cosine decay at its floor.
    """

    def __init__(self,
                 warmup_ratio: float = None,
                 warmup_steps: int = None,
                 min_lr: float = None,
                 min_lr_rate: float = None,
                 decay_steps: Optional[int] = None,
                 schedule_style: str = 'huggingface',
                 **kwargs) -> None:
        super().__init__(**kwargs)
        if warmup_ratio is not None and warmup_steps is not None:
            raise ValueError('Use only one of warmup_ratio or warmup_steps.')
        if warmup_steps is not None and warmup_steps < 0:
            raise ValueError('warmup_steps must be non-negative')
        if decay_steps is not None and decay_steps <= 0:
            raise ValueError('decay_steps must be positive when provided')
        if min_lr is not None and min_lr < 0:
            raise ValueError('min_lr must be non-negative')
        if min_lr is not None and min_lr_rate is not None:
            raise ValueError('Only one of min_lr or min_lr_rate should be set')
        if schedule_style not in ('huggingface', 'openpi'):
            raise ValueError(f'Unsupported schedule_style={schedule_style}.')
        self.warmup_ratio = warmup_ratio
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.min_lr_rate = min_lr_rate
        self.decay_steps = decay_steps
        self.schedule_style = schedule_style

    def _resolve_warmup_steps(self, num_training_steps: int) -> int:
        if self.warmup_steps is not None:
            return int(self.warmup_steps)
        return int(num_training_steps * float(self.warmup_ratio or 0.0))

    @staticmethod
    def _openpi_lr_multiplier(step: int, warmup_steps: int, decay_steps: int,
                              min_multiplier: float) -> float:
        if step < warmup_steps:
            init_multiplier = 1.0 / (warmup_steps + 1)
            return init_multiplier + (
                (1.0 - init_multiplier) * step / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, decay_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_multiplier + (1.0 - min_multiplier) * cosine

    def build_scheduler(self, runner, optimizer):
        num_training_steps = self.decay_steps or runner.num_training_steps
        warmup_steps = self._resolve_warmup_steps(num_training_steps)
        if self.schedule_style == 'openpi':
            if warmup_steps > num_training_steps:
                raise ValueError(
                    'warmup_steps must not exceed decay_steps, got '
                    f'{warmup_steps} > {num_training_steps}.')
            peak_lr = float(optimizer.param_groups[0]['lr'])
            if peak_lr <= 0:
                raise ValueError(
                    'OpenPI scheduler requires a positive peak LR.')
            if self.min_lr is not None:
                min_multiplier = self.min_lr / peak_lr
            else:
                min_multiplier = float(self.min_lr_rate or 0.0)
            if min_multiplier > 1.0:
                raise ValueError('Minimum LR must not exceed peak LR.')
            return LambdaLR(
                optimizer,
                lambda step: self._openpi_lr_multiplier(
                    step,
                    warmup_steps,
                    num_training_steps,
                    min_multiplier,
                ),
            )

        if self.min_lr is not None or self.min_lr_rate is not None:
            scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                optimizer,
                warmup_steps,
                num_training_steps,
                min_lr=self.min_lr,
                min_lr_rate=self.min_lr_rate)
        else:
            scheduler = get_cosine_schedule_with_warmup(
                optimizer, warmup_steps, num_training_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0
        return scheduler


@LR_SCHEDULERS.register_module(name=[
    'linear-warmup+cosine-decay-min-lr',
    'LinearWarmupCosineDecayMinLRScheduler'
])
class LinearWarmupCosineDecayMinLRScheduler(BaseLRSchedulerPolicy):

    def __init__(self,
                 warmup_ratio: float = 0.0,
                 min_lr_ratio: float = 0.01,
                 betas: tuple = (0.9, 0.999),
                 weight_decay_style: str = 'decay_no_decay',
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.warmup_ratio = warmup_ratio
        self.min_lr_ratio = min_lr_ratio
        self.betas = tuple(float(beta) for beta in betas)
        self.weight_decay_style = weight_decay_style

    def build_param_groups(self, runner, weight_decay=None):
        style = str(self.weight_decay_style).replace('-', '_')
        if style == 'uniform':
            return [
                param for param in runner.vla.parameters()
                if param.requires_grad
            ]
        if style not in ('decay_no_decay', 'default'):
            raise ValueError(f'Unsupported weight_decay_style: '
                             f'{self.weight_decay_style}')
        return super().build_param_groups(runner, weight_decay)

    def build_optimizer(self, runner, weight_decay=None):
        if weight_decay is None:
            weight_decay = runner.optimizer_cfg.get('weight_decay')
        base_lr = float(runner.optimizer_cfg['lr'])
        groups = self.build_param_groups(runner, weight_decay)
        kwargs = {'betas': self.betas}
        if (str(self.weight_decay_style).replace('-', '_') == 'uniform'
                and weight_decay is not None):
            kwargs['weight_decay'] = weight_decay
        return AdamW(groups, lr=base_lr, **kwargs)

    def build_scheduler(self, runner, optimizer):
        base_lr = float(runner.optimizer_cfg['lr'])
        num_training_steps = max(int(runner.num_training_steps), 1)
        num_warmup_steps = int(num_training_steps * self.warmup_ratio)
        num_warmup_steps = min(
            max(num_warmup_steps, 0), num_training_steps - 1)
        remaining_steps = max(num_training_steps - num_warmup_steps, 1)

        if num_warmup_steps <= 0:
            return CosineAnnealingLR(
                optimizer,
                T_max=remaining_steps,
                eta_min=base_lr * self.min_lr_ratio)

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / num_warmup_steps,
            end_factor=1.0,
            total_iters=num_warmup_steps)
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=remaining_steps,
            eta_min=base_lr * self.min_lr_ratio)
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[num_warmup_steps])


@LR_SCHEDULERS.register_module(
    name=['linear-warmup+linear-decay', 'LinearWarmupLinearDecayLRScheduler'])
class LinearWarmupLinearDecayLRScheduler(BaseLRSchedulerPolicy):

    def __init__(self,
                 warmup_steps: int = 0,
                 cycle_length: Optional[int] = None,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.warmup_steps = int(warmup_steps)
        self.cycle_length = None if cycle_length is None else int(cycle_length)

    def build_scheduler(self, runner, optimizer):
        num_training_steps = self.cycle_length or runner.num_training_steps
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=num_training_steps)

        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0
        return scheduler


@LR_SCHEDULERS.register_module(name=['step-based', 'StepBasedLRScheduler'])
class StepBasedLRScheduler(BaseLRSchedulerPolicy):

    def __init__(self,
                 lr_schedule: Optional[Dict[float, float]] = None,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.lr_schedule = lr_schedule

    def build_scheduler(self, runner, optimizer):
        if self.lr_schedule is None:
            raise ValueError('lr_schedule must be provided when using '
                             'step-based scheduler')
        return get_step_based_schedule(optimizer, runner.num_training_steps,
                                       self.lr_schedule)


@LR_SCHEDULERS.register_module(name=[
    'groupwise-freeze-warmup-cosine', 'GroupwiseFreezeWarmupCosineLRScheduler'
])
class GroupwiseFreezeWarmupCosineLRScheduler(BaseLRSchedulerPolicy):

    def __init__(self,
                 freeze_steps: int = 0,
                 warmup_steps: int = 0,
                 lr_coef: float = 1.0,
                 use_cosine_decay: bool = False,
                 min_lr_ratio: float = 0.1,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        if freeze_steps < 0 or warmup_steps < 0:
            raise ValueError(
                'freeze_steps and warmup_steps must be non-negative')
        if lr_coef < 0:
            raise ValueError('lr_coef must be non-negative')
        if not 0 <= min_lr_ratio <= 1:
            raise ValueError('min_lr_ratio must be in [0, 1]')
        self.freeze_steps = freeze_steps
        self.warmup_steps = warmup_steps
        self.lr_coef = lr_coef
        self.use_cosine_decay = use_cosine_decay
        self.min_lr_ratio = min_lr_ratio
        self._groupwise_group_metadata = {}

    def _resolve_group_lr_scale(self, group: Dict,
                                learning_rate: float) -> float:
        if 'lr_scale' in group and group['lr_scale'] is not None:
            return float(group['lr_scale'])
        if learning_rate == 0.0:
            return 0.0
        group_lr = group.get('lr')
        if group_lr is None:
            return 0.0
        return float(group_lr / learning_rate)

    def build_param_groups(self, runner, weight_decay=None):
        optimizer_cfg = runner.optimizer_cfg
        learning_rate = float(optimizer_cfg['lr'])
        if weight_decay is None:
            weight_decay = optimizer_cfg.get('weight_decay')
        strategy = getattr(runner.vla, 'get_lr_param_group_strategy', None)
        if callable(strategy):
            param_groups = strategy(
                learning_rate=learning_rate,
                lr_coef=self.lr_coef,
                weight_decay=weight_decay,
                canonicalize_param_name=self._canonicalize_param_name,
            )
            if param_groups is not None:
                param_groups = [dict(group) for group in param_groups]
                metadata = {}
                for group in param_groups:
                    name = group.get('name')
                    if not isinstance(name, str) or not name:
                        raise ValueError(
                            'Groupwise LR parameter groups require a name.')
                    if name in metadata:
                        raise ValueError(
                            f'Duplicate groupwise LR parameter group name: '
                            f'{name}.')
                    freeze = group.get('freeze')
                    if not isinstance(freeze, bool):
                        raise ValueError(
                            f'Groupwise LR parameter group {name} must '
                            'declare '
                            'a boolean `freeze` value.')
                    group_lr = float(group.get('lr', learning_rate))
                    group_scale = self._resolve_group_lr_scale(
                        group, learning_rate)
                    group['lr'] = group_lr
                    group['lr_scale'] = group_scale
                    metadata[name] = {
                        'base_lr': learning_rate * group_scale,
                        'freeze': freeze,
                    }
                self._groupwise_group_metadata = metadata
                for group in param_groups:
                    group.pop('lr_scale', None)
                    group.pop('freeze', None)
                return param_groups
        raise ValueError(
            'Groupwise LR schedule requires the model to implement '
            '`get_lr_param_group_strategy(...)`.')

    @staticmethod
    def _optimizer_build_cfg(runner) -> Dict:
        optimizer_kwargs = BaseLRSchedulerPolicy._optimizer_build_cfg(runner)
        optimizer_kwargs.pop('lr', None)
        return optimizer_kwargs

    def build_scheduler(self, runner, optimizer):
        return None

    def _groupwise_lr_scale(self, runner, step: int) -> float:
        strategy = getattr(runner.vla, 'get_lr_groupwise_scale', None)
        if callable(strategy):
            scale = strategy(
                step=step,
                freeze_steps=self.freeze_steps,
                warmup_steps=self.warmup_steps,
                use_cosine_decay=self.use_cosine_decay,
                min_lr_ratio=self.min_lr_ratio,
                num_training_steps=runner.num_training_steps,
                max_steps=runner.max_steps,
            )
            if scale is not None:
                return scale

        if not self.use_cosine_decay:
            return 1.0

        progress = max(0, step - self.freeze_steps)
        if progress < self.warmup_steps:
            return progress / max(1, self.warmup_steps)

        remain = max(
            1, runner.num_training_steps -
            (self.freeze_steps + self.warmup_steps))
        cosine_progress = min(1.0, (progress - self.warmup_steps) / remain)
        cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine_ratio

    def prepare_step(self, runner) -> None:
        step = runner.metric.global_step
        group_names = [
            group.get('name') for group in runner.optimizer.param_groups
        ]
        if (len(group_names) != len(self._groupwise_group_metadata)
                or any(not isinstance(name, str) or not name
                       for name in group_names)
                or len(set(group_names)) != len(group_names)
                or set(group_names) != set(self._groupwise_group_metadata)):
            raise RuntimeError(
                'Optimizer parameter groups changed after building the '
                'groupwise LR scheduler.')

        if step < self.freeze_steps:
            for group in runner.optimizer.param_groups:
                metadata = self._groupwise_group_metadata[group['name']]
                group['lr'] = (0.0
                               if metadata['freeze'] else metadata['base_lr'])
            return

        scale = self._groupwise_lr_scale(runner, step)
        for group in runner.optimizer.param_groups:
            metadata = self._groupwise_group_metadata[group['name']]
            group['lr'] = metadata['base_lr'] * scale

    def get_last_lr(self):
        if self.scheduler is not None:
            return self.scheduler.get_last_lr()
        if self.optimizer is None:
            return []
        return [float(group['lr']) for group in self.optimizer.param_groups]

    def get_log_lr(self, runner):
        active_lrs = [
            float(group['lr']) for group in runner.optimizer.param_groups
            if group.get('lr', 0.0) > 0.0
        ]
        return max(active_lrs
                   ) if active_lrs else runner.optimizer.param_groups[0]['lr']
