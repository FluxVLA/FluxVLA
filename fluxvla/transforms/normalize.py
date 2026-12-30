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

import json
from numbers import Real
from typing import Dict, List, Optional

import numpy as np
import torch

from fluxvla.engines import TRANSFORMS
from fluxvla.engines.utils.eval_utils import quat2axisangle
from fluxvla.engines.utils.robot_utils import (invert_gripper_action,
                                               normalize_gripper_action)


@TRANSFORMS.register_module()
class Normalize:
    """Normalize the data using provided statistics.
    This transform normalizes the data by subtracting
    the mean and dividing by the standard deviation.
    Supports different normalization types: 'mean_std',
        'quantile', or 'min_max'.

    Args:
        norm_stats (List): List of normalization statistics,
            where each element is a dictionary  containing
            'mean', 'std', 'q01', 'q99', 'min', and 'max' for each feature.
        norm_type (str): Type of normalization to use.
            Options: 'mean_std', 'quantile', or 'min_max'.
            Defaults to 'mean_std'.
        strict (bool): If True, raise an error if the
            data does not match the expected structure.
    """

    def __init__(self,
                 norm_stats: List,
                 norm_type: str = 'mean_std',
                 strict: bool = False):
        self.norm_stats = norm_stats
        self.norm_type = norm_type
        self.strict = strict

    def __call__(self, data: Dict) -> Dict:
        if self.norm_stats is None:
            return data
        for key, value in data.items():
            if key in self.norm_stats.keys():
                if self.norm_type == 'quantile':
                    data[key] = self._normalize_quantile(
                        value, self.norm_stats[key])
                elif self.norm_type == 'min_max':
                    data[key] = self._normalize_min_max(
                        value, self.norm_stats[key])
                else:  # norm_type == 'mean_std'
                    data[key] = self._normalize(value, self.norm_stats[key])
        return data

    def _normalize(self, x, stats: Dict):
        return (x - torch.tensor(stats['mean'])) / (
            torch.tensor(stats['std']) + 1e-6)

    def _normalize_quantile(self, x, stats: torch.tensor):
        assert stats['q01'] is not None
        assert stats['q99'] is not None
        return (x - torch.tensor(stats['q01'])) / (torch.tensor(
            stats['q99']) - torch.tensor(stats['q01']) + 1e-6) * 2.0 - 1.0

    def _normalize_min_max(self, x, stats: Dict):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        return (x - torch.tensor(stats['min'])) / (torch.tensor(
            stats['max']) - torch.tensor(stats['min']) + 1e-6) * 2.0 - 1.0


@TRANSFORMS.register_module()
class IdentityLiberoAction:
    """Return native LIBERO actions without dataset-stat denormalization."""

    def __init__(self,
                 norm_stats=None,
                 action_dim: int = 7,
                 clip: bool = True) -> None:
        del norm_stats
        self.action_dim = int(action_dim)
        self.clip = bool(clip)

    def __call__(self, data: Dict) -> np.ndarray:
        action = np.asarray(data['action'], dtype=np.float32)
        action = action[..., :self.action_dim]
        if self.clip:
            action = np.clip(action, -1.0, 1.0)
        return action


@TRANSFORMS.register_module()
class IdentityAction:
    """Return native actions without dataset-stat denormalization."""

    def __init__(self,
                 norm_stats=None,
                 action_dim: int = None,
                 clip: bool = False) -> None:
        del norm_stats
        self.action_dim = None if action_dim is None else int(action_dim)
        self.clip = bool(clip)

    def __call__(self, data: Dict) -> np.ndarray:
        action = np.asarray(data['action'], dtype=np.float32)
        if self.action_dim is not None:
            action = action[..., :self.action_dim]
        if self.clip:
            action = np.clip(action, -1.0, 1.0)
        return action


@TRANSFORMS.register_module()
class DenormalizeLiberoAction:
    """Denormalize the data using provided statistics.
    This transform reverses the normalization done using
    mean/std, quantiles, or min_max.

    Args:
        quantile_epsilon (float): Nonnegative finite value added to the
            quantile range. Defaults to 0.0 for existing behavior; choose
            1e-6 when matching that normalization convention. Other
            normalization modes are unaffected.
        norm_stats (str or Dict): Normalization statistics,
            which can be a JSON string or a dictionary
            containing 'mean', 'std', 'q01', 'q99', 'min', and 'max' for each
            feature. If a string, it should be a JSON representation
            of the normalization statistics.
        norm_type (str): Type of normalization to use.
            Options: 'mean_std', 'quantile', or 'min_max'.
            Defaults to 'mean_std'.
        strict (bool): If True, raise an error if the
            data does not match the expected structure.
        denorm_action (bool): If True, denormalize the action.
            This is useful for tasks where the action is
            part of the state and needs to be denormalized.
            This is useful for tasks where the action is
            part of the state and needs to be denormalized.
        normalize_gripper_action (bool): If True, normalize
            the gripper action. This is useful for tasks
            where the gripper action is part of the state
            and needs to be denormalized.
        invert_gripper_action (bool): If True, invert the
            gripper action. This is useful for tasks where
            the gripper action is represented in a way that
            requires inversion (e.g., opening vs. closing).
            This is useful for tasks where the gripper action
            is represented in a way that requires inversion
            (e.g., opening vs. closing).
    """

    def __init__(self,
                 norm_stats: str,
                 action_dim: int = None,
                 norm_type: str = 'mean_std',
                 strict: bool = False,
                 denorm_action: bool = True,
                 normalize_gripper_action: bool = True,
                 invert_gripper_action: bool = True,
                 action_norm_mask: List[bool] = None,
                 clip_normalized_action: bool = False,
                 quantile_epsilon: float = 0.0):
        if isinstance(norm_stats, str):
            with open(norm_stats, 'r', encoding='utf-8') as f:
                self.norm_stats = json.load(f)
        else:
            self.norm_stats = norm_stats
        self.action_dim = action_dim
        self.norm_type = norm_type
        self.strict = strict
        self.denorm_action = denorm_action
        self.normalize_gripper_action = normalize_gripper_action
        self.invert_gripper_action = invert_gripper_action
        self.action_norm_mask = action_norm_mask
        self.clip_normalized_action = bool(clip_normalized_action)
        self.quantile_epsilon = self._validate_quantile_epsilon(
            quantile_epsilon)

    @staticmethod
    def _validate_quantile_epsilon(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError('quantile_epsilon must be a real number')
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError('quantile_epsilon must be finite and nonnegative')
        return value

    def __call__(self, data: Dict) -> Dict:
        """Denormalize the data using the provided statistics.
        This method denormalizes the action in the data
        if the `denorm_action` flag is set to True.
        It retrieves the normalization statistics based on
        the `task_suite_name` from the data and applies
        the appropriate denormalization method.  # noqa: E501

        Args:
            data (Dict): The data to be denormalized, which should
                contain keys that match the keys in `norm_stats`.
        """
        action = data.get('action', None)
        assert action is not None, \
            f'Action is not found in the data: {data.keys()}'
        if self.norm_stats is not None and self.denorm_action:
            norm_stats_key = data.get('norm_stats_key')
            norm_stats = self.norm_stats[norm_stats_key]
            action_stats = norm_stats.get('action')
            if action_stats is None:
                action_stats = norm_stats.get('actions')
            if action_stats is None:
                raise KeyError(
                    f'No action statistics found for {norm_stats_key!r}; '
                    "expected 'action' (or legacy 'actions').")
            if self.norm_type == 'quantile':
                action = self._denormalize_quantile(action, action_stats)
            elif self.norm_type == 'min_max':
                action = self._denormalize_min_max(action, action_stats)
            else:  # norm_type == 'mean_std'
                action = self._denormalize(action, action_stats)
        if self.normalize_gripper_action:
            action = normalize_gripper_action(action, binarize=True)
        if self.invert_gripper_action:
            action = invert_gripper_action(action)

        if self.action_dim is not None:
            action = action[:self.action_dim]
        return action

    def _denormalize(self, normalized_action: np.ndarray, stats: Dict):
        assert 'mean' in stats and stats['mean'] is not None
        assert 'std' in stats and stats['std'] is not None
        if self.action_dim is not None:
            normalized_action = normalized_action[..., :self.action_dim]
        if self.clip_normalized_action:
            normalized_action = np.clip(normalized_action, -1.0, 1.0)

        if 'mask' in stats:
            mask = np.array(stats['mask'])
        else:
            mask = np.ones_like(stats['mean'], dtype=bool)
        action = np.where(
            mask,
            normalized_action * np.array(stats['std']) +
            np.array(stats['mean']), normalized_action)
        return action

    def _denormalize_quantile(self, normalized_action: np.ndarray,
                              stats: Dict):
        assert 'q01' in stats and stats['q01'] is not None
        assert 'q99' in stats and stats['q99'] is not None
        if self.action_dim is not None:
            normalized_action = normalized_action[..., :self.action_dim]
        if self.clip_normalized_action:
            normalized_action = np.clip(normalized_action, -1.0, 1.0)
        if self.action_norm_mask is not None:
            mask = np.array(self.action_norm_mask)
        else:
            mask = np.ones_like(stats['q01'], dtype=bool)  # noqa: E501
        action_high = np.array(stats['q99'])
        action_low = np.array(stats['q01'])
        action_range = action_high - action_low
        if self.quantile_epsilon:
            action_range = action_range + self.quantile_epsilon
        mask = np.array(mask)
        action = np.where(
            mask,
            0.5 * (normalized_action + 1) * action_range +
            action_low,  # noqa: E501
            normalized_action,
        )
        return action

    def _denormalize_min_max(self, normalized_action: np.ndarray, stats: Dict):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        if self.action_dim is not None:
            normalized_action = normalized_action[..., :self.action_dim]
        if self.clip_normalized_action:
            normalized_action = np.clip(normalized_action, -1.0, 1.0)
        if self.action_norm_mask is not None:
            mask = np.array(self.action_norm_mask)
        else:
            mask = np.ones_like(stats['min'], dtype=bool)
        action_high = np.array(stats['max'])
        action_low = np.array(stats['min'])
        mask = np.array(mask)
        action = np.where(
            mask,
            0.5 * (normalized_action + 1) * (action_high - action_low) +
            action_low,
            normalized_action,
        )
        return action


@TRANSFORMS.register_module()
class DenormalizePrivateAction(DenormalizeLiberoAction):
    """Denormalize the data using provided statistics.
    This transform reverses the normalization done using
    mean/std, quantiles, or min_max.

    Args:
        quantile_epsilon (float): Nonnegative finite value added only to
            the quantile range; defaults to 0.0 for existing behavior.
        norm_stats (str or Dict): Normalization statistics,
            which can be a JSON string or a dictionary
            containing 'mean', 'std', 'q01', 'q99', 'min', and 'max' for each
            feature. If a string, it should be a JSON representation
            of the normalization statistics.
        norm_type (str): Type of normalization to use.
            Options: 'mean_std', 'quantile', or 'min_max'.
            Defaults to 'mean_std'.
        strict (bool): If True, raise an error if the
            data does not match the expected structure.
        denorm_action (bool): If True, denormalize the action.
            This is useful for tasks where the action is
            part of the state and needs to be denormalized.
            This is useful for tasks where the action is
            part of the state and needs to be denormalized.
        normalize_gripper_action (bool): If True, normalize
            the gripper action. This is useful for tasks
            where the gripper action is part of the state
            and needs to be denormalized.
        invert_gripper_action (bool): If True, invert the
            gripper action. This is useful for tasks where
            the gripper action is represented in a way that
            requires inversion (e.g., opening vs. closing).
            This is useful for tasks where the gripper action
            is represented in a way that requires inversion
            (e.g., opening vs. closing).
    """

    def __init__(self,
                 norm_stats: str,
                 action_dim: int = None,
                 norm_type: str = 'mean_std',
                 strict: bool = False,
                 denorm_action: bool = True,
                 normalize_gripper_action: bool = True,
                 invert_gripper_action: bool = True,
                 action_norm_mask: List[bool] = None,
                 clip_normalized_action: bool = False,
                 statistic_name: str = 'private',
                 discrete_action_dims: List[int] = None,
                 discrete_norm_type: str = 'min_max',
                 quantile_epsilon: float = 0.0):
        if isinstance(norm_stats, str):
            with open(norm_stats, 'r', encoding='utf-8') as f:
                self.norm_stats = json.load(f)
        else:
            self.norm_stats = norm_stats
        self.action_dim = action_dim
        self.norm_type = norm_type
        self.strict = strict
        self.denorm_action = denorm_action
        self.action_norm_mask = action_norm_mask
        self.clip_normalized_action = bool(clip_normalized_action)
        self.statistic_name = statistic_name
        self.quantile_epsilon = self._validate_quantile_epsilon(
            quantile_epsilon)
        self.discrete_action_dims = (
            list(discrete_action_dims) if discrete_action_dims else None)
        self.discrete_norm_type = discrete_norm_type

    def __call__(self, data: Dict) -> Dict:
        """Denormalize the data using the provided statistics.
        This method denormalizes the action in the data
        if the `denorm_action` flag is set to True.
        It retrieves the normalization statistics based on
        the `task_suite_name` from the data and applies
        the appropriate denormalization method.  # noqa: E501

        Args:
            data (Dict): The data to be denormalized, which should
                contain keys that match the keys in `norm_stats`.
        """
        if self.norm_stats is not None and self.denorm_action:
            norm_stats = self.norm_stats[self.statistic_name]
            action = data.get('action', None)
            assert action is not None, \
                f'Action is not found in the data: {data.keys()}'
            action = np.asarray(action)
            if action.ndim == 3:
                if action.shape[0] != 1:
                    raise ValueError(
                        'Only batch size one is supported for action '
                        f'denormalization, got {action.shape}.')
                action = action[0]
            elif action.ndim == 2 and action.shape[0] == 1:
                action = action[0]
            stats = norm_stats.get('action', norm_stats.get('actions'))
            if stats is None:
                raise KeyError(
                    'Action normalization statistics must contain either '
                    "'action' or 'actions'.")
            stats = self._select_action_stats(stats,
                                              data.get('action_horizon_index'))
            cont = self._denormalize_by_type(action, stats, self.norm_type,
                                             self.action_norm_mask)
            if self.discrete_action_dims:
                feat_dim = cont.shape[-1]
                assert all(
                    0 <= d < feat_dim for d in self.discrete_action_dims), (
                        f'discrete_action_dims {self.discrete_action_dims} '
                        f'out of range for action width {feat_dim}')
                disc_mask = np.zeros(feat_dim, dtype=bool)
                disc_mask[list(self.discrete_action_dims)] = True
                disc = self._denormalize_by_type(action, stats,
                                                 self.discrete_norm_type,
                                                 disc_mask.tolist())
                action = np.where(disc_mask, disc, cont)
            else:
                action = cont
        return action

    @staticmethod
    def _stats_horizon(stats: Dict) -> Optional[int]:
        """Return the shared horizon of time-dependent statistic fields."""
        horizons = {
            np.asarray(value).shape[0]
            for value in stats.values() if np.asarray(value).ndim >= 2
        }
        if not horizons:
            return None
        if len(horizons) != 1:
            raise ValueError(
                'Action statistic fields have inconsistent horizons: '
                f'{sorted(horizons)}.')
        return horizons.pop()

    def get_action_stats_horizon(self) -> Optional[int]:
        """Return the configured action-statistics horizon, if present."""
        if self.norm_stats is None:
            return None
        norm_stats = self.norm_stats[self.statistic_name]
        stats = norm_stats.get('action', norm_stats.get('actions'))
        if stats is None:
            raise KeyError(
                'Action normalization statistics must contain either '
                "'action' or 'actions'.")
        return self._stats_horizon(stats)

    def _select_action_stats(self, stats: Dict, action_horizon_index) -> Dict:
        """Select one temporal statistics row for one predicted action."""
        if action_horizon_index is None:
            return stats
        if (isinstance(action_horizon_index, bool)
                or not isinstance(action_horizon_index, (int, np.integer))):
            raise TypeError('action_horizon_index must be an integer, got '
                            f'{action_horizon_index!r}.')

        index = int(action_horizon_index)
        horizon = self._stats_horizon(stats)
        if horizon is None:
            return stats
        if not 0 <= index < horizon:
            raise IndexError(
                f'action_horizon_index={index} is outside action statistics '
                f'horizon={horizon}. Regenerate horizon-dependent action '
                'statistics before executing a longer action chunk.')
        return {
            key: (np.asarray(value)[index]
                  if np.asarray(value).ndim >= 2 else value)
            for key, value in stats.items()
        }

    def _denormalize_by_type(self,
                             action: np.ndarray,
                             stats: Dict,
                             norm_type: str,
                             mask: List[bool] = None) -> np.ndarray:
        saved = self.action_norm_mask
        self.action_norm_mask = mask
        try:
            if norm_type == 'quantile':
                return self._denormalize_quantile(action, stats)
            if norm_type == 'min_max':
                return self._denormalize_min_max(action, stats)
            return self._denormalize(action, stats)
        finally:
            self.action_norm_mask = saved


@TRANSFORMS.register_module()
class DenormalizeDeltaAction(DenormalizePrivateAction):
    """Denormalize selected state-relative dimensions to absolute commands.

    Quantile/mean-std denormalization is applied first.  Dimensions selected
    by ``delta_action_mask`` are then offset by the current raw robot state;
    unselected dimensions, such as grippers, remain absolute.

    ``preserve_intermediate_dtype=False`` keeps the existing FP32 conversion
    before state addition. When True, retain the denormalized action and raw
    state dtypes, using NumPy's in-place addition rules. This does not force
    FP64; the serving runner still owns the final output dtype conversion.

    Optional mean/std epsilon, horizon validation and gripper threshold are
    applied only when explicitly configured; legacy callers keep their
    existing inverse normalization and continuous gripper commands.
    allowed_action_dims validates the raw width before slicing or NumPy
    broadcasting; native and padded widths belong in each model's config.
    Explicit horizon validation keeps the time axis, including H1.
    gripper_threshold applies only to a single gripper in the last
    dimension, after finite-value validation; it is not a dual-arm mapping.
    """

    def __init__(self,
                 delta_action_mask: List[bool],
                 state_permutation: Optional[List[int]] = None,
                 *args,
                 preserve_intermediate_dtype: bool = False,
                 mean_std_epsilon: float = 0.0,
                 action_horizon: Optional[int] = None,
                 allowed_action_dims: Optional[List[int]] = None,
                 gripper_threshold: Optional[float] = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        for name, value in (('mean_std_epsilon', mean_std_epsilon),
                            ('gripper_threshold', gripper_threshold)):
            if value is not None:
                if (isinstance(value, (bool, np.bool_))
                        or not isinstance(value, (int, float, np.number))):
                    raise TypeError(f'{name} must be a finite real number')
                if not np.isfinite(value):
                    raise ValueError(f'{name} must be finite')
        if mean_std_epsilon is None or mean_std_epsilon < 0:
            raise ValueError('mean_std_epsilon must be nonnegative')
        self.mean_std_epsilon = float(mean_std_epsilon)
        self.gripper_threshold = gripper_threshold
        if action_horizon is not None:
            if (isinstance(action_horizon, (bool, np.bool_))
                    or not isinstance(action_horizon, (int, np.integer))):
                raise TypeError('action_horizon must be a positive integer')
            if action_horizon <= 0 or self.action_dim is None:
                raise ValueError(
                    'action_horizon requires a positive horizon and action_dim'
                )
        self.action_horizon = action_horizon
        if allowed_action_dims is not None:
            if (not isinstance(allowed_action_dims, (list, tuple))
                    or not allowed_action_dims):
                raise ValueError('allowed_action_dims must be nonempty')
            for width in allowed_action_dims:
                if (isinstance(width, (bool, np.bool_))
                        or not isinstance(width, (int, np.integer))):
                    raise TypeError(
                        'allowed_action_dims must contain integers')
                if (width <= 0 or self.action_dim is None
                        or width < self.action_dim):
                    raise ValueError(
                        'allowed_action_dims must cover action_dim')
            allowed_action_dims = tuple(allowed_action_dims)
        self.allowed_action_dims = allowed_action_dims
        if not isinstance(preserve_intermediate_dtype, bool):
            raise TypeError('preserve_intermediate_dtype must be a bool')
        self.preserve_intermediate_dtype = preserve_intermediate_dtype
        self.delta_action_mask = np.asarray(delta_action_mask, dtype=bool)
        if self.delta_action_mask.ndim != 1:
            raise ValueError('delta_action_mask must be one-dimensional')
        self.state_permutation = (None
                                  if state_permutation is None else np.asarray(
                                      state_permutation, dtype=np.int64))
        if self.state_permutation is not None:
            if self.state_permutation.ndim != 1:
                raise ValueError('state_permutation must be one-dimensional')
            expected = np.arange(self.state_permutation.size, dtype=np.int64)
            if not np.array_equal(np.sort(self.state_permutation), expected):
                raise ValueError(
                    'state_permutation must contain every index in [0, D) '
                    'exactly once.')

    def _denormalize(self, normalized_action: np.ndarray, stats: Dict):
        if self.mean_std_epsilon:
            stats = dict(
                stats, std=np.asarray(stats['std']) + self.mean_std_epsilon)
        return super()._denormalize(normalized_action, stats)

    def __call__(self, data: Dict) -> np.ndarray:
        validate_actions = (
            self.action_horizon is not None
            or self.allowed_action_dims is not None
            or self.gripper_threshold is not None)
        if validate_actions:
            raw = np.asarray(data.get('action'))
            if raw.ndim == 3 and raw.shape[0] == 1:
                raw = raw[0]
            if raw.ndim != 2:
                raise ValueError('Expected action shape [H, D] or [1, H, D], '
                                 f'got {raw.shape}')
            if (self.allowed_action_dims is not None
                    and raw.shape[-1] not in self.allowed_action_dims):
                raise ValueError(
                    f'Expected action width in {self.allowed_action_dims}, '
                    f'got {raw.shape[-1]}')
            if self.action_dim is not None and raw.shape[-1] < self.action_dim:
                raise ValueError('Raw action width is smaller than action_dim')
            if (self.action_horizon is not None
                    and raw.shape[0] != self.action_horizon):
                raise ValueError(
                    f'Expected action horizon {self.action_horizon}, '
                    f'got {raw.shape[0]}')
            if not np.isfinite(raw).all():
                raise ValueError('Raw action commands must be finite')
            # The parent squeezes [1, D] but keeps the time axis of [1, 1, D].
            data = dict(data, action=raw[None])
        dtype = None if self.preserve_intermediate_dtype else np.float32
        action = np.asarray(super().__call__(data), dtype=dtype)
        state = data.get('state')
        if state is None:
            raise ValueError(
                'Current raw robot state is required to restore delta '
                'actions.')
        state = np.asarray(state, dtype=dtype)
        if state.ndim == 2 and state.shape[0] == 1:
            state = state[0]
        if state.ndim != 1:
            raise ValueError(
                f'Current robot state must have shape [D], got {state.shape}.')
        if validate_actions and not np.isfinite(state).all():
            raise ValueError('Current raw robot state must be finite')
        if self.state_permutation is not None:
            if state.shape[-1] != self.state_permutation.size:
                raise ValueError(
                    'state_permutation length '
                    f'{self.state_permutation.size} does not match raw state '
                    f'dimension {state.shape[-1]}.')
            state = state[self.state_permutation]
        dims = len(self.delta_action_mask)
        if action.shape[-1] < dims or state.shape[-1] < dims:
            raise ValueError(
                f'Delta mask length {dims} exceeds action/state dimensions '
                f'{action.shape[-1]}/{state.shape[-1]}.')
        action[..., :dims] += np.where(self.delta_action_mask, state[:dims],
                                       0.0)
        if self.action_horizon is not None:
            expected = (self.action_horizon, self.action_dim)
            if action.shape != expected:
                raise ValueError(
                    f'Expected finite commands of shape {expected}, '
                    f'got {action.shape}.')
        if validate_actions and not np.isfinite(action).all():
            raise ValueError('Decoded action commands must be finite')
        if self.gripper_threshold is not None:
            action[..., -1] = action[..., -1] > self.gripper_threshold
        return action


@TRANSFORMS.register_module()
class NormalizeStatesAndActions:
    """Normalize states and actions in the data.
    This transform normalizes the state and action
    dimensions in the data to match the specified
    action dimension. It pads the state and action
    dimensions to the specified action dimension.

    Args:
        action_dim (int): The dimension to which the state
            and action should be normalized.
        pad_value (float): The value to use for padding.
            Defaults to 0.0.
        norm_type (str): Type of normalization to use.
            Options: 'mean_std', 'quantile', 'min_max', or 'none'.
            Defaults to 'mean_std'.
        state_norm_type (str): Optional normalization type for states.
            Defaults to `norm_type`.
        action_norm_type (str): Optional normalization type for actions.
            Defaults to `norm_type`.
        clip_norm (bool): Whether to clip min_max/quantile normalized values
            to [-1, 1]. Defaults to False.
        normalize_states (bool): Whether to normalize states before optional
            padding/truncation. Defaults to True.
        zero_constant_min_max_dims (bool): If True, map dimensions whose
            min/max statistics are identical to zero. This matches GR00T's
            min-max transform and avoids division by zero. Defaults to False
            to preserve existing normalization behavior.
        preserve_input_dtype (bool): Keep normalization arithmetic in the
            input array dtype even when ``output_dtype`` is configured.
        input_dtype (str | None): Explicit dtype for input arithmetic. None
            preserves legacy FP32 conversion or preserve_input_dtype behavior.
        output_dtype (str | None): Optional NumPy dtype used for normalization
            arithmetic and outputs. ``None`` preserves the legacy NumPy dtype
            promotion behavior. Defaults to None.
        statistics_key (str): Input dictionary key containing the state/action
            statistics. Training datasets use ``stats`` while online
            evaluation datasets use ``norm_stats``. Defaults to ``stats``.
        state_key (str | None): The key in the data dictionary
            that contains the state information.
        action_key (str | None): The key in the data dictionary
            that contains the action information. If None, actions are skipped.
        valid_action_dim (int | None): Number of non-padding action dimensions
            used when constructing a per-dimension action mask.
        mark_all_action_steps_valid (bool): Replace the temporal action mask
            with a mask that enables ``valid_action_dim`` dimensions at every
            action step. Defaults to False.
    """

    def __init__(self,
                 state_key: Optional[str],
                 action_key: Optional[str],
                 action_dim: int = None,
                 state_dim: int = None,
                 norm_type: str = 'mean_std',
                 state_norm_type: str = None,
                 action_norm_type: str = None,
                 pad_value: float = 0.0,
                 action_norm_mask: List[bool] = None,
                 clip_norm: bool = False,
                 normalization_epsilon: float = 1e-6,
                 preserve_input_dtype: bool = False,
                 normalize_states: bool = True,
                 zero_constant_min_max_dims: bool = False,
                 discrete_action_dims: List[int] = None,
                 discrete_state_dims: List[int] = None,
                 discrete_norm_type: str = 'min_max',
                 pad_invalid_action_delta_dims: bool = False,
                 delta_action_dim_mask: List[bool] = None,
                 action_pad_mask_key: str = 'action_masks',
                 valid_action_dim: int = None,
                 mark_all_action_steps_valid: bool = False,
                 input_dtype: Optional[str] = None,
                 output_dtype: Optional[str] = None,
                 statistics_key: str = 'stats',
                 *args,
                 **kwargs):
        self.input_dtype = (
            np.dtype(input_dtype) if input_dtype is not None else None)
        self.state_key = state_key
        self.action_key = action_key
        self.norm_type = norm_type
        self.state_norm_type = state_norm_type or norm_type
        self.action_norm_type = action_norm_type or norm_type
        self.pad_value = pad_value
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.clip_norm = clip_norm
        self.normalization_epsilon = float(normalization_epsilon)
        self.preserve_input_dtype = bool(preserve_input_dtype)
        self.normalize_states = normalize_states
        self.zero_constant_min_max_dims = bool(zero_constant_min_max_dims)
        self.output_dtype = (None if output_dtype is None else
                             np.dtype(output_dtype))
        if (self.output_dtype is not None
                and not np.issubdtype(self.output_dtype, np.floating)):
            raise ValueError(
                f'output_dtype must be a floating dtype, got {output_dtype!r}')
        self.statistics_key = statistics_key
        if action_norm_mask is not None:
            if (action_dim is not None and len(action_norm_mask) > action_dim):
                raise ValueError(
                    'Action norm mask cannot be wider than the target action '
                    f'dimension {action_dim}, got {len(action_norm_mask)}.')
            self.action_norm_mask = action_norm_mask
        else:
            self.action_norm_mask = None
        self.discrete_action_dims = (
            list(discrete_action_dims) if discrete_action_dims else None)
        self.discrete_state_dims = (
            list(discrete_state_dims) if discrete_state_dims else None)
        self.discrete_norm_type = discrete_norm_type
        self.pad_invalid_action_delta_dims = pad_invalid_action_delta_dims
        self.action_pad_mask_key = action_pad_mask_key
        self.valid_action_dim = (
            int(valid_action_dim) if valid_action_dim is not None else None)
        self.mark_all_action_steps_valid = bool(mark_all_action_steps_valid)
        if self.mark_all_action_steps_valid:
            if self.action_dim is None or self.valid_action_dim is None:
                raise ValueError('`action_dim` and `valid_action_dim` are '
                                 'required when '
                                 '`mark_all_action_steps_valid=True`.')
            if not 0 < self.valid_action_dim <= self.action_dim:
                raise ValueError('`valid_action_dim` must be in '
                                 '(0, action_dim].')
        if delta_action_dim_mask is not None:
            assert len(delta_action_dim_mask) == action_dim, \
                f'Delta action dim mask must be of length {action_dim}'
            self.delta_action_dim_mask = np.asarray(
                delta_action_dim_mask, dtype=bool)
        else:
            self.delta_action_dim_mask = None

    def __call__(self, data: Dict) -> Dict:
        input_dtype = self.input_dtype
        if input_dtype is None and not self.preserve_input_dtype:
            input_dtype = np.float32
        states = np.asarray(data['states'], dtype=input_dtype)
        actions = None
        if self.action_key is not None and 'actions' in data:
            actions = np.asarray(data['actions'], dtype=input_dtype)
            if (self.action_norm_mask is not None
                    and len(self.action_norm_mask) != actions.shape[-1]):
                raise ValueError(
                    'Action norm mask must match the unpadded action '
                    f'dimension {actions.shape[-1]}, got '
                    f'{len(self.action_norm_mask)}.')
            actions = self._zero_padded_delta_action_dims(data, actions)

        needs_state_stats = (
            self.normalize_states and self.state_norm_type != 'none')
        needs_action_stats = (
            actions is not None and self.action_norm_type != 'none')
        if needs_state_stats or needs_action_stats:
            assert self.statistics_key in data, (
                f'Input data must contain {self.statistics_key!r} key')
            statistics = data[self.statistics_key]

        if needs_state_stats:
            state_stats = statistics[self.state_key]
            states = self._normalize_mixed(
                states,
                state_stats,
                self.state_norm_type,
                discrete_dims=self.discrete_state_dims)
        if self.output_dtype is not None:
            states = np.asarray(states, dtype=self.output_dtype)
        data['states'] = states

        if actions is not None:
            if needs_action_stats:
                action_stats = statistics[self.action_key]
                actions = self._normalize_mixed(
                    actions,
                    action_stats,
                    self.action_norm_type,
                    discrete_dims=self.discrete_action_dims,
                    base_mask=self.action_norm_mask)
            if self.output_dtype is not None:
                actions = np.asarray(actions, dtype=self.output_dtype)
            data['actions'] = actions
        if self.state_dim is not None:
            data['states'] = self._pad_or_truncate_last_dim(
                states, self.state_dim)
        if self.action_dim is not None and actions is not None:
            data['actions'] = self._pad_or_truncate_last_dim(
                actions, self.action_dim)
        if self.output_dtype is not None:
            data['states'] = np.asarray(data['states']).astype(
                self.output_dtype, copy=False)
            if actions is not None:
                data['actions'] = np.asarray(data['actions']).astype(
                    self.output_dtype, copy=False)
        if actions is not None and self.mark_all_action_steps_valid:
            action_masks = np.zeros(
                np.asarray(data['actions']).shape, dtype=np.float32)
            action_masks[..., :self.valid_action_dim] = 1.0
            data[self.action_pad_mask_key] = action_masks
        return data

    def _zero_padded_delta_action_dims(self, data: Dict,
                                       actions: np.ndarray) -> np.ndarray:
        if (not self.pad_invalid_action_delta_dims
                or self.delta_action_dim_mask is None
                or self.action_pad_mask_key not in data):
            return actions
        action_valid = np.asarray(data[self.action_pad_mask_key]).astype(bool)
        if action_valid.ndim != 1:
            action_valid = action_valid.reshape(-1)
        if action_valid.shape[0] != actions.shape[0]:
            raise ValueError(
                f'{self.action_pad_mask_key} length {action_valid.shape[0]} '
                f'does not match actions length {actions.shape[0]}.')
        if self.delta_action_dim_mask.shape[0] != actions.shape[-1]:
            raise ValueError(
                f'Delta action dim mask length '
                f'{self.delta_action_dim_mask.shape[0]} does not match '
                f'action dim {actions.shape[-1]}.')
        invalid_delta = (
            ~action_valid)[:, None] & self.delta_action_dim_mask[None, :]
        if not invalid_delta.any():
            return actions
        actions = actions.copy()
        actions[invalid_delta] = 0.0
        return actions

    def _pad_or_truncate_last_dim(self, values: np.ndarray,
                                  target_dim: int) -> np.ndarray:
        current_dim = values.shape[-1]
        if current_dim >= target_dim:
            return values[..., :target_dim]
        padded_shape = (*values.shape[:-1], target_dim)
        padded = np.full(padded_shape, self.pad_value, dtype=values.dtype)
        padded[..., :current_dim] = values
        return padded

    def _normalize_mixed(self,
                         x,
                         stats: Dict,
                         norm_type: str,
                         discrete_dims: List[int] = None,
                         base_mask: List[bool] = None):
        cont = self._normalize_by_type(x, stats, norm_type, base_mask)
        if not discrete_dims:
            return cont
        feat_dim = x.shape[-1]
        assert all(0 <= d < feat_dim for d in discrete_dims), (
            f'discrete_dims {discrete_dims} out of range for feat_dim '
            f'{feat_dim}')
        disc_mask = np.zeros(feat_dim, dtype=bool)
        disc_mask[list(discrete_dims)] = True
        if base_mask is not None:
            disc_mask = disc_mask & np.asarray(base_mask, dtype=bool)
            if not disc_mask.any():
                return cont
        disc = self._normalize_by_type(x, stats, self.discrete_norm_type,
                                       disc_mask)
        return np.where(disc_mask, disc, cont)

    def _normalize_by_type(self,
                           x,
                           stats: Dict,
                           norm_type: str,
                           norm_mask: List[bool] = None):
        if self.output_dtype is not None and not self.preserve_input_dtype:
            x = np.asarray(x, dtype=self.output_dtype)
        if norm_type == 'none':
            return x
        if norm_type == 'quantile':
            return self._normalize_quantile(x, stats, norm_mask)
        if norm_type == 'min_max':
            return self._normalize_min_max(x, stats, norm_mask)
        return self._normalize(x, stats, norm_mask)

    def _normalize(self, x, stats: Dict, norm_mask: List[bool] = None):
        if norm_mask is None:
            norm_mask = [True] * x.shape[-1]
        mean = self._statistics_array(stats['mean'], x)
        std = self._statistics_array(stats['std'], x)
        epsilon = self._typed_epsilon(x)
        normalized = (x - mean) / (std + epsilon)
        return np.where(norm_mask, normalized, x)

    def _normalize_quantile(self,
                            x,
                            stats: torch.tensor,
                            norm_mask: List[bool] = None):
        assert stats['q01'] is not None
        assert stats['q99'] is not None
        if norm_mask is None:
            norm_mask = [True] * x.shape[-1]
        low = self._statistics_array(stats['q01'], x)
        high = self._statistics_array(stats['q99'], x)
        epsilon = self._typed_epsilon(x)
        if self.preserve_input_dtype:
            normalized = np.zeros_like(x)
            valid = ~np.isclose(high, low)
            denominator = high[..., valid] - low[..., valid] + epsilon
            normalized[..., valid] = ((x[..., valid] - low[..., valid]) /
                                      denominator)
            normalized[..., valid] = 2 * normalized[..., valid] - 1
        else:
            normalized = (x - low) / (high - low + epsilon) * 2.0 - 1.0
        if self.clip_norm:
            normalized = np.clip(normalized, -1, 1)
        return np.where(norm_mask, normalized, x)

    def _normalize_min_max(self, x, stats: Dict, norm_mask: List[bool] = None):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        if norm_mask is None:
            norm_mask = [True] * x.shape[-1]
        low = self._statistics_array(stats['min'], x)
        high = self._statistics_array(stats['max'], x)
        epsilon = self._typed_epsilon(x)
        value_range = high - low
        if self.zero_constant_min_max_dims:
            valid_range = value_range != 0
            safe_range = np.where(valid_range, value_range + epsilon, 1.0)
            normalized = (x - low) / safe_range * 2.0 - 1.0
            normalized = np.where(valid_range, normalized, 0.0)
        else:
            normalized = (x - low) / (value_range + epsilon) * 2.0 - 1.0
        if self.clip_norm:
            normalized = np.clip(normalized, -1, 1)
        return np.where(norm_mask, normalized, x)

    def _statistics_array(self, values, reference: np.ndarray) -> np.ndarray:
        dtype = (
            reference.dtype
            if self.preserve_input_dtype else self.output_dtype)
        return np.asarray(values, dtype=dtype)

    def _typed_epsilon(self, reference: np.ndarray):
        dtype = (
            reference.dtype
            if self.preserve_input_dtype else self.output_dtype)
        if dtype is None:
            return self.normalization_epsilon
        return np.asarray(self.normalization_epsilon, dtype=dtype)


@TRANSFORMS.register_module()
class PadStatesAndActions:
    """Zero-pad numeric states and actions to the model action dimension.

    This mirrors OpenPI's ``PadStatesAndActions`` transform. It is intended to
    run after PI0.5 prompt tokenization so that the prompt contains only the
    native-dimensional state. Inputs wider than ``model_action_dim`` are left
    unchanged, matching OpenPI's ``pad_to_dim`` behavior.

    Args:
        model_action_dim (int): Target size of the last tensor dimension.
        state_key (str): State field to pad. Defaults to ``states``.
        action_key (str): Optional action field to pad. Defaults to
            ``actions``.
        pad_value (float): Constant padding value. Defaults to 0.0.
    """

    def __init__(self,
                 model_action_dim: int,
                 state_key: str = 'states',
                 action_key: str = 'actions',
                 pad_value: float = 0.0,
                 *args,
                 **kwargs):
        self.model_action_dim = int(model_action_dim)
        self.state_key = state_key
        self.action_key = action_key
        self.pad_value = pad_value

    def __call__(self, data: Dict) -> Dict:
        if self.state_key not in data:
            raise KeyError(
                f"State key '{self.state_key}' is required for padding.")
        data[self.state_key] = self._pad_to_dim(data[self.state_key])
        if self.action_key in data and data[self.action_key] is not None:
            data[self.action_key] = self._pad_to_dim(data[self.action_key])
        return data

    def _pad_to_dim(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        current_dim = values.shape[-1]
        if current_dim >= self.model_action_dim:
            return values
        pad_width = [(0, 0)] * values.ndim
        pad_width[-1] = (0, self.model_action_dim - current_dim)
        return np.pad(values, pad_width, constant_values=self.pad_value)


@TRANSFORMS.register_module()
class SinCosKeys:
    """Apply sin/cos encoding to vector-valued keys.

    This is useful for source datasets that encode each scalar state dimension
    as ``[sin(x), cos(x)]`` before concatenating the final proprio vector.
    ``expand_axis`` can add a preserved singleton/token dimension after the
    encoding without requiring a model-specific reshape transform.
    """

    def __init__(self,
                 keys: List[str],
                 target_dims=None,
                 interleave: bool = True,
                 backend: str = 'numpy',
                 dtype: str = 'float32',
                 pad_value: float = 0.0,
                 expand_axis: Optional[int] = None) -> None:
        if isinstance(keys, str):
            keys = [keys]
        self.keys = keys
        self.target_dims = target_dims
        self.interleave = interleave
        self.backend = str(backend).lower()
        if self.backend not in ('numpy', 'torch'):
            raise ValueError("SinCosKeys backend must be 'numpy' or 'torch'.")
        self.dtype = np.dtype(dtype)
        self.pad_value = pad_value
        self.expand_axis = expand_axis

    def __call__(self, data: Dict) -> Dict:
        for key in self.keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found for SinCosKeys.")
            data[key] = self._encode_value(key, data[key])
        return data

    def _target_dim(self, key: str):
        if self.target_dims is None:
            return None
        if isinstance(self.target_dims, dict):
            return self.target_dims.get(key)
        return int(self.target_dims)

    def _encode_value(self, key: str, value):
        is_tensor = torch.is_tensor(value)
        device = value.device if is_tensor else None
        tensor_dtype = value.dtype if is_tensor else None
        arr = value.detach().cpu().numpy() if is_tensor else np.asarray(value)
        if arr.ndim == 0:
            raise ValueError(f"SinCosKeys expects vector input for '{key}'.")
        arr = arr.astype(np.float32, copy=False)

        if self.backend == 'torch':
            source = torch.from_numpy(arr)
            sin_value = torch.sin(source).numpy()
            cos_value = torch.cos(source).numpy()
        else:
            sin_value = np.sin(arr)
            cos_value = np.cos(arr)
        if self.interleave:
            encoded = np.stack([sin_value, cos_value],
                               axis=-1).reshape(*arr.shape[:-1],
                                                arr.shape[-1] * 2)
        else:
            encoded = np.concatenate([sin_value, cos_value], axis=-1)

        target_dim = self._target_dim(key)
        if target_dim is not None:
            encoded = self._pad_or_truncate_last_dim(encoded, int(target_dim))
        if self.expand_axis is not None:
            encoded = np.expand_dims(encoded, axis=self.expand_axis)

        if is_tensor:
            dtype = tensor_dtype if tensor_dtype.is_floating_point else None
            return torch.from_numpy(encoded).to(device=device, dtype=dtype)
        return encoded.astype(self.dtype, copy=False)

    def _pad_or_truncate_last_dim(self, values: np.ndarray,
                                  target_dim: int) -> np.ndarray:
        current_dim = values.shape[-1]
        if current_dim >= target_dim:
            return values[..., :target_dim]
        padded_shape = (*values.shape[:-1], target_dim)
        padded = np.full(padded_shape, self.pad_value, dtype=values.dtype)
        padded[..., :current_dim] = values
        return padded


@TRANSFORMS.register_module()
class StateFromInputs:
    """Normalize a single flat state key with generic statistics.

    Generic version of :class:`LiberoProprioFromInputs` for benchmarks whose
    observation carries one flat state vector (e.g. RoboDojo's 14D joint
    state) instead of separate eef pos/quat/gripper keys. All field names are
    configurable; nothing is hardcoded to a benchmark.

    Args:
        state_key (str): Input key holding the raw state vector (default
            'states', the training name for the observation state).
        stat_key (str): Statistics key inside ``data['norm_stats']``.
        norm_type (str): Normalization type (default 'min_max').
        clip_norm (bool): Whether to clip min-max/quantile normalized state to
            [-1, 1]. Defaults to False.
        mean_std_clip (float | None): Optional symmetric z-score clamp.
            None preserves the existing unclipped mean_std behavior.
        state_dim (int | None): Padded output dimension.
        out_key (str): Output key for the normalized state (default
            'states').
        preserve_input_dtype (bool): Skip the initial FP32 cast and preserve
            the normalization result dtype during optional padding. Defaults
            to False. Statistics keep their existing conversion rules.
    """

    def __init__(self,
                 state_key: str = 'states',
                 stat_key: str = 'proprio',
                 norm_type: str = 'min_max',
                 clip_norm: bool = False,
                 state_dim: int = None,
                 out_key: str = 'states',
                 mean_std_clip: Optional[float] = None,
                 preserve_input_dtype: bool = False) -> None:
        if not isinstance(preserve_input_dtype, bool):
            raise TypeError('preserve_input_dtype must be a bool')
        self.preserve_input_dtype = preserve_input_dtype
        if norm_type not in {'mean_std', 'quantile', 'min_max'}:
            raise ValueError(f'Unsupported norm_type: {norm_type!r}')
        self.state_key = state_key
        self.stat_key = stat_key
        self.norm_type = norm_type
        self.clip_norm = bool(clip_norm)
        self.mean_std_clip = mean_std_clip
        if mean_std_clip is not None and (not np.isfinite(mean_std_clip)
                                          or mean_std_clip <= 0):
            raise ValueError('mean_std_clip must be finite and positive')
        self.state_dim = state_dim
        self.out_key = out_key

    def __call__(self, data: Dict) -> Dict:
        if self.state_key not in data:
            raise KeyError(f'Missing state key: {self.state_key!r}')
        state = np.asarray(
            data[self.state_key],
            dtype=None if self.preserve_input_dtype else np.float32)
        if state.ndim != 1 or state.size == 0:
            raise ValueError(
                f'State {self.state_key!r} must be a nonempty 1-D array, '
                f'got {state.shape}')
        stats = data['norm_stats'][self.stat_key]
        if self.norm_type == 'min_max':
            state = self._normalize_min_max(state, stats)
        elif self.norm_type == 'quantile':
            state = self._normalize_quantile(state, stats)
        else:
            state = self._normalize_mean_std(state, stats)
        if self.clip_norm and self.norm_type in {'min_max', 'quantile'}:
            state = np.clip(state, -1.0, 1.0)
        out = dict(data)
        if self.state_dim is not None:
            padded = np.zeros(
                self.state_dim,
                dtype=state.dtype if self.preserve_input_dtype else np.float32)
            padded[:state.shape[0]] = state
            out[self.out_key] = padded
        else:
            out[self.out_key] = state
        return out

    def _normalize_min_max(self, state: np.ndarray, stats: Dict):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        low = np.asarray(stats['min'], dtype=np.float32)
        high = np.asarray(stats['max'], dtype=np.float32)
        if low.shape[-1] != state.shape[-1]:
            raise ValueError(
                f'State stats width {low.shape[-1]} does not match state '
                f'width {state.shape[-1]}')
        return (state - low) / (high - low + 1e-6) * 2.0 - 1.0

    def _normalize_quantile(self, state: np.ndarray, stats: Dict):
        assert 'q01' in stats and stats['q01'] is not None
        assert 'q99' in stats and stats['q99'] is not None
        low = np.asarray(stats['q01'])
        high = np.asarray(stats['q99'])
        self._validate_stats_width(state, low)
        return (state - low) / (high - low + 1e-6) * 2.0 - 1.0

    def _normalize_mean_std(self, state: np.ndarray, stats: Dict):
        assert 'mean' in stats and stats['mean'] is not None
        assert 'std' in stats and stats['std'] is not None
        mean = np.asarray(stats['mean'])
        std = np.asarray(stats['std'])
        self._validate_stats_width(state, mean)
        normalized = (state - mean) / (std + 1e-6)
        if self.mean_std_clip is not None:
            normalized = np.clip(normalized, -self.mean_std_clip,
                                 self.mean_std_clip)
        return normalized

    def _validate_stats_width(self, state: np.ndarray,
                              values: np.ndarray) -> None:
        if values.shape[-1] != state.shape[-1]:
            raise ValueError(
                f'State stats width {values.shape[-1]} does not match state '
                f'width {state.shape[-1]}')


@TRANSFORMS.register_module()
class LiberoProprioFromInputs:
    """Build Libero proprio state from inputs and optionally normalize it.

    Reads `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`,
    converts quaternion to axis-angle, concatenates into a
    state vector. When ``norm_type`` is not ``None``, it normalizes using the
    selected ``norm_stats`` entry. ``modality_keys`` can expose the same raw or
    normalized values as a per-modality dictionary for metadata-driven models.

    Args:
        norm_type (str | None): Type of normalization to use. ``None`` keeps
            raw values. Other options are ``mean_std``, ``quantile``, and
            ``min_max``. Defaults to ``quantile``.
        pos_key (str): Key for end-effector position.
        quat_key (str): Key for end-effector quaternion.
        gripper_key (str): Key for gripper position.
        out_key (str): Output key for normalized state (default 'states').
        modality_keys (List[str] | None): Seven output names corresponding to
            x, y, z, roll, pitch, yaw, and gripper. When set, ``out_key`` is a
            dictionary whose values include a leading step dimension.
    """

    def __init__(self,
                 norm_type: Optional[str] = 'quantile',
                 state_dim: int = None,
                 pos_key: str = 'robot0_eef_pos',
                 quat_key: str = 'robot0_eef_quat',
                 gripper_key: str = 'robot0_gripper_qpos',
                 stat_key: str = 'proprio',
                 out_key: str = 'states',
                 stat_field: str = 'state',
                 stat_subkey: str = 'default',
                 prefix: str = 'global',
                 linear_mode: str = 'min/max',
                 clamp: float = 5.0,
                 modality_keys: Optional[List[str]] = None,
                 rotation_representation: str = 'axisangle') -> None:
        if norm_type not in (None, 'none', 'linear', 'mean_std', 'quantile',
                             'min_max'):
            raise ValueError(f'Unsupported norm_type: {norm_type!r}')
        if modality_keys is not None and len(modality_keys) != 7:
            raise ValueError(
                'modality_keys must contain names for x, y, z, roll, '
                'pitch, yaw, and gripper.')
        if modality_keys is not None and state_dim is not None:
            raise ValueError(
                'state_dim padding is not supported with modality_keys.')
        if rotation_representation not in ('axisangle', 'rot6d'):
            raise ValueError(
                "rotation_representation must be 'axisangle' or 'rot6d'.")
        self.norm_type = norm_type
        self.state_dim = state_dim
        self.pos_key = pos_key
        self.quat_key = quat_key
        self.gripper_key = gripper_key
        self.out_key = out_key
        self.stat_key = stat_key
        self.stat_field = stat_field
        self.stat_subkey = stat_subkey
        self.prefix = prefix
        self.linear_mode = linear_mode
        self.clamp = float(clamp)
        self.modality_keys = tuple(modality_keys or ())
        self.rotation_representation = rotation_representation

    def __call__(self, data: Dict) -> Dict:
        assert self.pos_key in data and self.quat_key in \
            data and self.gripper_key in data, \
            f'Missing proprio keys in data: {self.pos_key}, {self.quat_key}, {self.gripper_key}'  # noqa: E501
        input_dtype = np.result_type(
            np.asarray(data[self.pos_key]).dtype,
            np.asarray(data[self.quat_key]).dtype,
            np.asarray(data[self.gripper_key]).dtype,
        )
        if not np.issubdtype(input_dtype, np.floating):
            input_dtype = np.dtype(float)
        robot0_eef_pos = np.asarray(
            data[self.pos_key], dtype=input_dtype).reshape(-1)
        robot0_eef_quat = np.asarray(
            data[self.quat_key], dtype=input_dtype).reshape(-1)
        robot0_gripper_qpos = np.asarray(
            data[self.gripper_key], dtype=input_dtype).reshape(-1)
        if self.rotation_representation == 'axisangle':
            rotation = np.asarray(
                quat2axisangle(robot0_eef_quat), dtype=input_dtype).reshape(-1)
        else:
            from scipy.spatial.transform import Rotation
            rotation = Rotation.from_quat(robot0_eef_quat.reshape(
                1, 4)).as_matrix()[0]
            rotation = rotation[:, :2].T.reshape(-1).astype(input_dtype)
        if robot0_eef_pos.size != 3 or rotation.size not in (3, 6):
            raise ValueError(
                'LIBERO proprio expects 3D position and 3D axis-angle or '
                '6D rotation.')

        state = np.concatenate((
            robot0_eef_pos,
            rotation,
            robot0_gripper_qpos,
        ))

        if self.norm_type == 'linear':
            raw = data['norm_stats'][self.stat_field][self.stat_subkey]
            lin_stats = _select_prefixed_stats(raw, self.prefix)
            scale, offset = _linear_norm_scale_offset(lin_stats,
                                                      self.linear_mode)
            state_t = torch.as_tensor(state)
            state = torch.clamp(state_t * scale + offset, -self.clamp,
                                self.clamp).numpy()
        elif self.norm_type in (None, 'none'):
            state = state.astype(input_dtype, copy=False)
        else:
            stats = data['norm_stats'][self.stat_key]
            if self.norm_type == 'quantile':
                state = self._normalize_quantile(state, stats)
            elif self.norm_type == 'min_max':
                state = self._normalize_min_max(state, stats)
            else:  # norm_type == 'mean_std'
                state = self._normalize(state, stats)

        out = dict(data)
        if self.modality_keys:
            if self.rotation_representation != 'axisangle':
                raise ValueError(
                    'modality_keys require axis-angle rotation representation.'
                )
            split_points = [1, 2, 3, 4, 5, 6]
            values = np.split(state, split_points)
            out[self.out_key] = {
                key: value[None, ...]
                for key, value in zip(self.modality_keys, values)
            }
        elif self.state_dim is not None:
            if self.state_dim < state.shape[0]:
                raise ValueError(
                    f'state_dim={self.state_dim} is smaller than the '
                    f'constructed state width {state.shape[0]}.')
            out[self.out_key] = np.zeros((self.state_dim), dtype=state.dtype)
            out[self.out_key][:state.shape[0]] = state
        else:
            out[self.out_key] = state
        return out

    def _normalize(self, normalized_states: np.ndarray, stats: Dict):
        assert 'mean' in stats and stats['mean'] is not None
        assert 'std' in stats and stats['std'] is not None
        if 'mask' in stats:
            mask = np.array(stats['mask'])
        else:
            mask = np.ones_like(stats['mean'], dtype=bool)
        # Keep eval-time mean/std normalization consistent with training:
        # (x - mean) / (std + eps), without clipping.
        states = np.where(
            mask,
            (normalized_states - np.array(stats['mean'])) /
            (np.array(stats['std']) + 1e-6),
            normalized_states,
        )
        return states

    def _normalize_quantile(self, normalized_states: np.ndarray, stats: Dict):
        assert 'q01' in stats and stats['q01'] is not None
        assert 'q99' in stats and stats['q99'] is not None
        state_high = np.array(stats['q99'])
        state_low = np.array(stats['q01'])
        if 'mask' in stats:
            mask = np.array(stats['mask'])
        else:
            mask = np.ones_like(state_high, dtype=bool)
        states = np.where(
            mask,
            np.clip(
                2 * (normalized_states - state_low) /
                (state_high - state_low + 1e-8) - 1, -1, 1), normalized_states)
        return states

    def _normalize_min_max(self, normalized_states: np.ndarray, stats: Dict):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        state_high = np.array(stats['max'])
        state_low = np.array(stats['min'])
        if 'mask' in stats:
            mask = np.array(stats['mask'])
        else:
            mask = np.ones_like(state_high, dtype=bool)
        states = np.where(
            mask,
            np.clip(
                2 * (normalized_states - state_low) /
                (state_high - state_low + 1e-8) - 1, -1, 1), normalized_states)
        return states


def _select_prefixed_stats(raw: Dict, prefix: Optional[str]) -> Dict:
    """Strip a ``{prefix}_`` prefix from flat ``dataset_stats`` keys.

    Some statistics files store multiple families such as ``global_*`` and
    ``stepwise_*`` per field. This selects one family and drops the prefix.
    With ``prefix=None`` the stats are returned unchanged.
    """
    if not prefix:
        return dict(raw)
    token = prefix + '_'
    return {k[len(token):]: v for k, v in raw.items() if k.startswith(token)}


def _linear_norm_scale_offset(stats: Dict, mode: str):
    """Return ``(scale, offset)`` for ``clamp(x * scale + offset)``."""
    std_reg = 1e-8
    range_tol = 1e-4
    output_max = 1.0
    output_min = -1.0

    if mode == 'z-score':
        input_mean = torch.as_tensor(stats['mean'], dtype=torch.float32)
        input_std = torch.as_tensor(stats['std'], dtype=torch.float32)
        scale = 1.0 / (input_std + std_reg)
        offset = -input_mean / (input_std + std_reg)
        return scale, offset

    if mode == 'min/max':
        input_min = torch.as_tensor(stats['min'], dtype=torch.float32)
        input_max = torch.as_tensor(stats['max'], dtype=torch.float32)
    elif mode == 'q01/q99':
        input_min = torch.as_tensor(stats['q01'], dtype=torch.float32)
        input_max = torch.as_tensor(stats['q99'], dtype=torch.float32)
    else:
        lo, hi = map(float, mode.split('/'))
        ref = torch.as_tensor(stats['min'], dtype=torch.float32)
        input_min = torch.full_like(ref, lo)
        input_max = torch.full_like(ref, hi)

    input_range = (input_max - input_min).clone()
    ignore_dim = input_range < range_tol
    input_range[ignore_dim] = output_max - output_min
    scale = (output_max - output_min) / input_range
    offset = output_min - scale * input_min
    offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
    return scale, offset
