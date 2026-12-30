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
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from fluxvla.engines import TRANSFORMS
from fluxvla.transforms.normalize import DenormalizeLiberoAction


def _axisangle_to_matrix(axisangle: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(axisangle, dtype=np.float32)
    if rotvec.shape[-1] != 3:
        raise ValueError(f'axisangle must have last dim 3, got {rotvec.shape}')

    original_shape = rotvec.shape[:-1]
    flat = rotvec.reshape(-1, 3)
    theta = np.linalg.norm(flat, axis=-1, keepdims=True)
    axis = np.divide(
        flat,
        theta,
        out=np.zeros_like(flat),
        where=theta > 1e-8,
    )
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]

    skew = np.zeros((flat.shape[0], 3, 3), dtype=np.float32)
    skew[:, 0, 1] = -z
    skew[:, 0, 2] = y
    skew[:, 1, 0] = z
    skew[:, 1, 2] = -x
    skew[:, 2, 0] = -y
    skew[:, 2, 1] = x

    eye = np.eye(3, dtype=np.float32)[None, :, :]
    sin_theta = np.sin(theta)[:, :, None]
    cos_theta = np.cos(theta)[:, :, None]
    matrix = eye + sin_theta * skew + (1.0 - cos_theta) * (skew @ skew)
    matrix[(theta[:, 0] <= 1e-8)] = eye
    return matrix.reshape(*original_shape, 3, 3)


def _normalize_rotation_matrices(matrices: np.ndarray) -> np.ndarray:
    original_shape = matrices.shape[:-2]
    flat = matrices.reshape(-1, 3, 3).astype(np.float32, copy=False)
    u, _, vh = np.linalg.svd(flat)
    projected = u @ vh
    reflection = np.linalg.det(projected) < 0
    if np.any(reflection):
        u[reflection, :, -1] *= -1
        projected[reflection] = u[reflection] @ vh[reflection]
    return projected.astype(
        np.float32, copy=False).reshape(*original_shape, 3, 3)


def _matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError('rotation matrix must end with [3,3], got '
                         f'{matrix.shape}')
    return matrix[..., :, :2].swapaxes(-1, -2).reshape(*matrix.shape[:-2], 6)


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32)
    if rot6d.shape[-1] != 6:
        raise ValueError(f'rot6d must have last dim 6, got {rot6d.shape}')
    original_shape = rot6d.shape[:-1]
    flat = rot6d.reshape(-1, 6)
    col0 = flat[:, :3]
    col1 = flat[:, 3:]
    col2 = np.cross(col0, col1, axis=-1)
    matrix = np.stack((col0, col1, col2), axis=-1)
    return _normalize_rotation_matrices(matrix).reshape(*original_shape, 3, 3)


def _matrix_to_axisangle(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError('rotation matrix must end with [3,3], got '
                         f'{matrix.shape}')

    original_shape = matrix.shape[:-2]
    flat = matrix.reshape(-1, 3, 3)
    qw = np.sqrt(
        np.maximum(0.0,
                   1.0 + flat[:, 0, 0] + flat[:, 1, 1] + flat[:, 2, 2])) * 0.5
    qx = np.sqrt(
        np.maximum(0.0,
                   1.0 + flat[:, 0, 0] - flat[:, 1, 1] - flat[:, 2, 2])) * 0.5
    qy = np.sqrt(
        np.maximum(0.0,
                   1.0 - flat[:, 0, 0] + flat[:, 1, 1] - flat[:, 2, 2])) * 0.5
    qz = np.sqrt(
        np.maximum(0.0,
                   1.0 - flat[:, 0, 0] - flat[:, 1, 1] + flat[:, 2, 2])) * 0.5
    qx = np.copysign(qx, flat[:, 2, 1] - flat[:, 1, 2])
    qy = np.copysign(qy, flat[:, 0, 2] - flat[:, 2, 0])
    qz = np.copysign(qz, flat[:, 1, 0] - flat[:, 0, 1])

    quat = np.stack((qx, qy, qz, qw), axis=-1).astype(np.float32)
    quat_norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = np.divide(
        quat,
        quat_norm,
        out=np.zeros_like(quat),
        where=quat_norm > 1e-8,
    )
    quat = np.where(quat[:, 3:4] < 0.0, -quat, quat)

    vec = quat[:, :3]
    w = np.clip(quat[:, 3], -1.0, 1.0)
    sin_half = np.linalg.norm(vec, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, w)
    axis = np.divide(
        vec,
        sin_half[:, None],
        out=np.zeros_like(vec),
        where=sin_half[:, None] > 1e-8,
    )
    rotvec = axis * angle[:, None]
    small = sin_half <= 1e-8
    rotvec[small] = 2.0 * vec[small]
    return rotvec.astype(np.float32, copy=False).reshape(*original_shape, 3)


def _libero_axisangle_action_to_rot6d(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] != 7:
        raise ValueError('LIBERO frame-wise action must have shape [..., 7], '
                         f'got {action.shape}.')
    rotation = _matrix_to_rot6d(_axisangle_to_matrix(action[..., 3:6]))
    return np.concatenate((action[..., :3], rotation, action[..., 6:7]),
                          axis=-1)


def _libero_rot6d_action_to_axisangle(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] not in (10, 20):
        raise ValueError('LIBERO rot6d action must have shape [..., 10] or '
                         '[..., 20], '
                         f'got {action.shape}.')
    action = action[..., :10]
    rotation = _matrix_to_axisangle(_rot6d_to_matrix(action[..., 3:9]))
    return np.concatenate((action[..., :3], rotation, action[..., 9:10]),
                          axis=-1)


def _rotation_groups(mask: np.ndarray,
                     rotation_mask: Optional[List[bool]]) -> List[int]:
    """Validate ``rotation_mask`` against ``mask``; return triple starts."""
    if rotation_mask is None:
        return []
    rotation = np.asarray(rotation_mask, dtype=bool)
    if rotation.shape != mask.shape:
        raise ValueError('rotation_mask must have the same length as mask.')
    if np.any(rotation & ~mask):
        raise ValueError('rotation_mask must be a subset of mask.')
    starts = []
    index = 0
    while index < len(rotation):
        if not rotation[index]:
            index += 1
            continue
        if index + 3 > len(rotation) or not rotation[index:index + 3].all():
            raise ValueError(
                'rotation_mask must mark contiguous groups of 3 dimensions.')
        starts.append(index)
        index += 3
    return starts


@TRANSFORMS.register_module()
class RelativeActions:
    """Convert selected absolute action dimensions to state-relative deltas.

    This is the same generic operation used by OpenPI.  ``state_key`` and
    ``action_key`` keep it usable by both the training pipeline and robot
    post-processing code instead of tying it to one embodiment.

    ``rotation_mask`` marks contiguous rotation-vector triples inside
    ``mask``.  Those dimensions compose spatial rotation deltas
    (``Ra Rs^T``) instead of subtracting components, so the deltas remain
    valid rotations; every step of a chunk is referenced to the same state.
    """

    def __init__(self,
                 mask: List[bool] = None,
                 state_key: str = 'states',
                 action_key: str = 'actions',
                 rotation_mask: Optional[List[bool]] = None) -> None:
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)
        self.state_key = state_key
        self.action_key = action_key
        self.rotation_starts = ([] if self.mask is None else _rotation_groups(
            self.mask, rotation_mask))
        self.linear_mask = self.mask
        if self.rotation_starts:
            self.linear_mask = self.mask & ~np.asarray(rotation_mask, bool)

    def _compose(self, actions: np.ndarray, states: np.ndarray,
                 inverse: bool) -> np.ndarray:
        """Apply the rotation-vector composition to each masked triple."""
        for start in self.rotation_starts:
            rot = slice(start, start + 3)
            action_rot = actions[..., rot]
            state_rot = np.broadcast_to(
                np.expand_dims(states[..., rot], axis=-2), action_rot.shape)
            # Copies: scipy needs writable buffers and broadcast views
            # are read-only.
            ra = Rotation.from_rotvec(np.array(action_rot).reshape(-1, 3))
            rs = Rotation.from_rotvec(np.array(state_rot).reshape(-1, 3))
            relative = ra * rs if inverse else ra * rs.inv()
            actions[..., rot] = relative.as_rotvec().reshape(action_rot.shape)
        return actions

    def __call__(self, data: Dict) -> Dict:
        if self.action_key not in data or self.mask is None:
            return data

        states = np.asarray(data[self.state_key])
        actions = np.asarray(data[self.action_key]).copy()
        dims = self.mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(
            np.where(self.linear_mask, states[..., :dims], 0), axis=-2)
        data[self.action_key] = self._compose(actions, states, inverse=False)

        return data


# Keep serialized configs and downstream imports using the old transform name
# working while new configs use the clearer ``RelativeActions`` name.
DeltaActions = RelativeActions
TRANSFORMS.register_module(name='DeltaActions', module=RelativeActions)


@TRANSFORMS.register_module()
class AbsoluteActions(RelativeActions):
    """Invert :class:`RelativeActions` for selected action dimensions."""

    def __call__(self, data: Dict) -> Dict:
        if self.action_key not in data or self.mask is None:
            return data

        states = np.asarray(data[self.state_key])
        actions = np.asarray(data[self.action_key]).copy()
        dims = self.mask.shape[-1]
        actions[..., :dims] += np.expand_dims(
            np.where(self.linear_mask, states[..., :dims], 0), axis=-2)
        data[self.action_key] = self._compose(actions, states, inverse=True)
        return data


@TRANSFORMS.register_module()
class ProcessLiberoActions(RelativeActions):
    """Backward-compatible name for the generic relative-action transform."""


@TRANSFORMS.register_module()
class JointSignTransform:
    """Apply configured joint-axis signs to state and/or action vectors.

    ``input_dtype`` controls arithmetic precision and defaults to FP32.
    """

    def __init__(self,
                 signs: List[float],
                 state_key: Optional[str] = 'states',
                 action_key: Optional[str] = 'actions',
                 input_dtype: str = 'float32') -> None:
        self.input_dtype = np.dtype(input_dtype)
        signs = np.asarray(signs, dtype=self.input_dtype)
        if signs.ndim != 1 or not np.all(np.isin(signs, (-1.0, 1.0))):
            raise ValueError('signs must be a one-dimensional list of +/-1.')
        self.signs = signs
        self.state_key = state_key
        self.action_key = action_key

    def __call__(self, data: Dict) -> Dict:
        for key in (self.state_key, self.action_key):
            if key is None or key not in data:
                continue
            values = np.asarray(data[key], dtype=self.input_dtype)
            if values.shape[-1] != self.signs.shape[0]:
                raise ValueError(
                    f'JointSignTransform expected {self.signs.shape[0]} '
                    f'dimensions for {key!r}, got {values.shape}.')
            data[key] = values * self.signs
        return data


_ALOHA_DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False])
_ALOHA_GRIPPER_INDICES = [6, 13]


def _normalize_range(x, min_value, max_value):
    return (x - min_value) / (max_value - min_value)


def _unnormalize_range(x, min_value, max_value):
    return x * (max_value - min_value) + min_value


def _validate_range(value, name):
    if value is None:
        return None
    if len(value) != 2 or value[1] <= value[0]:
        raise ValueError(f'{name} must be an increasing pair.')
    return tuple(map(float, value))


def _standardize_aloha_grippers(value, gripper_range, dtype=np.float32):
    value = np.asarray(value, dtype=dtype).copy()
    if gripper_range is not None:
        low, high = gripper_range
        value[..., _ALOHA_GRIPPER_INDICES] = _normalize_range(
            value[..., _ALOHA_GRIPPER_INDICES], low, high)
    return value


def _restore_aloha_grippers(value, gripper_range):
    value = np.asarray(value, dtype=np.float32).copy()
    if gripper_range is not None:
        low, high = gripper_range
        value[..., _ALOHA_GRIPPER_INDICES] = _unnormalize_range(
            value[..., _ALOHA_GRIPPER_INDICES], low, high)
    return value


def _aloha_gripper_to_angular(value):
    value = _unnormalize_range(value, 0.01844, 0.05800)
    arm_length = 0.036
    horn_radius = 0.022
    argument = (horn_radius**2 + value**2 - arm_length**2) / (2 * horn_radius *
                                                              value)
    value = np.arcsin(np.clip(argument, -1.0, 1.0))
    return _normalize_range(value, 0.5476, 1.6296)


def _aloha_gripper_from_angular(value):
    value = value + 0.5476
    return _normalize_range(value, -0.6213, 1.4910)


def _aloha_gripper_from_angular_inv(value):
    value = _unnormalize_range(value, -0.6213, 1.4910)
    return value - 0.5476


def _aloha_state_gripper_to_pi(state, dtype=np.float32):
    state = np.asarray(state, dtype=dtype).copy()
    state[..., [6, 13]] = _aloha_gripper_to_angular(state[..., [6, 13]])
    return state


def _aloha_action_gripper_to_pi(action, dtype=np.float32):
    action = np.asarray(action, dtype=dtype).copy()
    action[..., [6, 13]] = _aloha_gripper_from_angular_inv(action[...,
                                                                  [6, 13]])
    return action


def _aloha_action_gripper_from_pi(action):
    action = np.asarray(action, dtype=np.float32).copy()
    action[..., [6, 13]] = _aloha_gripper_from_angular(action[..., [6, 13]])
    return action


@TRANSFORMS.register_module()
class OpenPIAlohaGripperCoordinates:
    """Convert only ALOHA grippers to OpenPI's internal coordinates.

    ``gripper_input_range`` first maps hardware units linearly to the ALOHA
    ``[0, 1]`` contract. Values are not clipped.
    ``input_dtype`` defaults to FP32; FP64 preserves precision for state
    tokenization pipelines that discretize the converted coordinates.

    Joint signs, relative actions, and normalization deliberately remain in
    the generic ``JointSignTransform``, ``RelativeActions``, and
    ``NormalizeStatesAndActions`` stages.
    """

    def __init__(self,
                 adapt_to_pi: bool = True,
                 gripper_input_range=None,
                 input_dtype: str = 'float32',
                 *args,
                 **kwargs):
        self.adapt_to_pi = adapt_to_pi
        self.input_dtype = np.dtype(input_dtype)
        self.gripper_input_range = _validate_range(gripper_input_range,
                                                   'gripper_input_range')

    def _standardize_grippers(self, value):
        return _standardize_aloha_grippers(value, self.gripper_input_range,
                                           self.input_dtype)

    def __call__(self, data: Dict) -> Dict:
        states = self._standardize_grippers(data['states'])
        if states.shape[-1] != 14:
            raise ValueError(
                'OpenPIAlohaGripperCoordinates expects 14-dimensional '
                f'states, got {states.shape}.')
        if self.adapt_to_pi:
            states = _aloha_state_gripper_to_pi(states, self.input_dtype)
        data['states'] = states

        if 'actions' not in data:
            return data

        actions = self._standardize_grippers(data['actions'])
        if actions.shape[-1] != 14:
            raise ValueError(
                'OpenPIAlohaGripperCoordinates expects 14-dimensional '
                f'actions, got {actions.shape}.')
        if self.adapt_to_pi:
            actions = _aloha_action_gripper_to_pi(actions, self.input_dtype)
        data['actions'] = actions
        return data


@TRANSFORMS.register_module()
class OpenPIAlohaActionPostprocess:
    """Invert PI0.5 ALOHA quantile, delta, and coordinate transforms.

    The current state is mapped from ``gripper_input_range`` before delta
    inversion, and predicted grippers are mapped to ``gripper_output_range``
    before returning hardware commands. Values are not clipped.
    """

    def __init__(self,
                 norm_stats: Optional[Dict | str] = None,
                 action_dim: int = 14,
                 adapt_to_pi: bool = True,
                 use_delta_joint_actions: bool = True,
                 gripper_input_range=None,
                 gripper_output_range=None,
                 *args,
                 **kwargs):
        source = norm_stats
        if isinstance(source, str):
            with open(source, 'r', encoding='utf-8') as f:
                source = json.load(f)
        if isinstance(source, dict) and 'norm_stats' in source:
            source = source['norm_stats']
        if isinstance(source, dict) and 'private' in source:
            source = source['private']
        if source is None or not ({'action', 'actions'} & set(source)):
            raise ValueError('OpenPI ALOHA action statistics are required.')
        self.action_stats = source.get('action', source.get('actions'))
        self.action_dim = action_dim
        self.adapt_to_pi = adapt_to_pi
        self.use_delta_joint_actions = use_delta_joint_actions
        self.gripper_input_range = _validate_range(gripper_input_range,
                                                   'gripper_input_range')
        self.gripper_output_range = _validate_range(gripper_output_range,
                                                    'gripper_output_range')
        joint_signs = [
            1,
            -1,
            -1,
            1,
            1,
            1,
            1,
            1,
            -1,
            -1,
            1,
            1,
            1,
            1,
        ]
        self.state_joint_signs = JointSignTransform(
            signs=joint_signs, state_key='state', action_key=None)
        self.action_joint_signs = JointSignTransform(
            signs=joint_signs, state_key=None, action_key='action')
        self.absolute_actions = AbsoluteActions(
            mask=_ALOHA_DELTA_MASK, state_key='state', action_key='action')

    def __call__(self, data: Dict) -> np.ndarray:
        actions = np.asarray(data['action'])
        if actions.ndim == 3:
            if actions.shape[0] != 1:
                raise ValueError('Only batch size one is supported for ALOHA '
                                 'robot inference.')
            actions = actions[0]
        actions = actions[..., :self.action_dim]

        low = np.asarray(self.action_stats['q01'], dtype=np.float32)
        high = np.asarray(self.action_stats['q99'], dtype=np.float32)
        actions = 0.5 * (actions + 1.0) * (high - low + 1e-6) + low

        if data.get('state') is None:
            raise ValueError('Current ALOHA state is required to invert '
                             'delta actions.')
        state = np.asarray(data['state'], dtype=np.float32)
        if state.shape[-1] != self.action_dim:
            raise ValueError('A 14-dimensional current ALOHA state is '
                             'required to invert delta actions.')
        state = _standardize_aloha_grippers(state, self.gripper_input_range)
        if self.adapt_to_pi:
            state = self.state_joint_signs({'state': state})['state']
            state = _aloha_state_gripper_to_pi(state)
        if self.use_delta_joint_actions:
            actions = self.absolute_actions({
                'state': state,
                'action': actions,
            })['action']
        if self.adapt_to_pi:
            actions = self.action_joint_signs({'action': actions})['action']
            actions = _aloha_action_gripper_from_pi(actions)
        actions = _restore_aloha_grippers(actions, self.gripper_output_range)
        return actions.astype(np.float32, copy=False)


@TRANSFORMS.register_module()
class LiberoFramewiseActionToRot6D:
    """Convert LIBERO frame-wise actions to 10D or padded 20D rot6d."""

    def __init__(self,
                 action_key: str = 'actions',
                 state_key: str = None,
                 target_dim: int = 10) -> None:
        if target_dim not in (10, 20):
            raise ValueError('target_dim must be 10 or 20.')
        self.action_key = action_key
        self.state_key = state_key
        self.target_dim = target_dim

    def _convert(self, value: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=np.float32)
        if value.shape[-1] == 7:
            value = _libero_axisangle_action_to_rot6d(value)
        elif value.shape[-1] not in (10, 20):
            raise ValueError('LIBERO action must have width 7, 10, or 20, got '
                             f'{value.shape}.')
        if value.shape[-1] == 20 and self.target_dim == 10:
            raise ValueError(
                'Cannot reduce a 20D dual-arm action to target_dim=10.')
        if value.shape[-1] == self.target_dim:
            return value
        if self.target_dim == 20:
            result = np.zeros(value.shape[:-1] + (20, ), dtype=value.dtype)
            result[..., :10] = value
            return result
        return value

    def __call__(self, data: Dict) -> Dict:
        if self.action_key not in data:
            if self.state_key is None or self.state_key not in data:
                return data
        if self.action_key in data:
            data[self.action_key] = self._convert(data[self.action_key])
        if self.state_key is not None and self.state_key in data:
            data[self.state_key] = self._convert(data[self.state_key])
        return data


@TRANSFORMS.register_module()
class DenormalizeLiberoFramewiseRot6DAction:
    """Denormalize 10D or padded 20D LIBERO actions to 7D commands."""

    def __init__(self,
                 *args,
                 norm_type: str = 'quantile',
                 gripper_binarize: bool = False,
                 **kwargs) -> None:
        if norm_type == 'quantile_rot':
            norm_type = 'quantile'
        self.denormalize = DenormalizeLiberoAction(
            *args, norm_type=norm_type, **kwargs)
        self.gripper_binarize = gripper_binarize

    def __call__(self, data: Dict) -> np.ndarray:
        action = _libero_rot6d_action_to_axisangle(self.denormalize(data))
        if self.gripper_binarize:
            action[..., -1] = np.where(action[..., -1] > 0.5, 1.0, -1.0)
        return action


@TRANSFORMS.register_module()
class DenormalizeDroidJointActions:
    """Decode each DROID horizon row against the same raw joint observation."""

    def __init__(self, norm_stats, statistic_name='robolab_droid'):
        self.denormalizer = DenormalizeLiberoAction(
            norm_stats,
            action_dim=8,
            norm_type='min_max',
            normalize_gripper_action=False,
            invert_gripper_action=False,
            clip_normalized_action=True)
        self.norm_stats = self.denormalizer.norm_stats
        self.statistic_name = statistic_name
        fields = self.norm_stats[statistic_name]['action']
        columns = [10, 11, 12, 13, 14, 15, 16, 9]
        self.bounds = {}
        for key in ('min', 'max'):
            bounds = np.asarray(fields[key])
            if (bounds.shape != (40, 17) or not np.isfinite(bounds).all()):
                raise ValueError(
                    f'DROID action {key} must have shape (40, 17)')
            self.bounds[key] = bounds[:, columns]
        if np.any(self.bounds['min'] > self.bounds['max']):
            raise ValueError('DROID action min must not exceed max')
        self.absolute = AbsoluteActions(mask=[True] * 7 + [False])

    @staticmethod
    def validate_raw_actions(actions):
        actions = np.asarray(actions)
        shape = actions.shape[1:] if actions.ndim == 3 and actions.shape[
            0] == 1 else actions.shape
        if (shape not in ((40, 17), (40, 132)) or actions.ndim not in (2, 3)
                or actions.dtype.kind not in 'fiu'
                or not np.isfinite(actions).all()):
            raise ValueError('DROID expects finite 40x17 or 40x132 actions '
                             'with optional batch size 1')

    def __call__(self, sample):
        actions = np.asarray(sample['action'])
        state = np.asarray(sample['state'])
        if (actions.ndim != 2 or actions.shape[0] != 40
                or actions.shape[1] not in (17, 132)
                or actions.dtype.kind not in 'fiu'
                or not np.isfinite(actions).all()):
            raise ValueError('DROID expects finite 40x17 or 40x132 actions')
        if (state.shape != (8, ) or state.dtype.kind not in 'fiu'
                or not np.isfinite(state).all()):
            raise ValueError('DROID requires the raw seven joints and gripper')
        selected = np.concatenate((actions[:, 10:17], actions[:, 9:10]),
                                  axis=1)
        values = self.denormalizer._denormalize_min_max(selected, self.bounds)
        command = self.absolute({
            'actions': values,
            'states': state
        })['actions']
        command = command.astype(np.float32)
        if not np.isfinite(command).all():
            raise ValueError('Nonfinite DROID environment actions')
        command[:, -1] = command[:, -1] > 0.5
        return {'action': command}


@TRANSFORMS.register_module()
class PrepareDroidRelativeActions:
    """Convert absolute DROID H40 targets to state-relative targets."""

    @staticmethod
    def _rotation(rows):
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 2, 3)
        first = rows[:, 0]
        second = rows[:, 1]
        first_norm = np.linalg.norm(first, axis=1, keepdims=True)
        if np.any(first_norm == 0):
            raise ValueError('Invalid first DROID rotation row')
        first = first / first_norm
        second = second - (first * second).sum(axis=1, keepdims=True) * first
        second_norm = np.linalg.norm(second, axis=1, keepdims=True)
        if np.any(second_norm == 0):
            raise ValueError('Invalid second DROID rotation row')
        second = second / second_norm
        return np.stack([first, second, np.cross(first, second)], axis=1)

    def __call__(self, sample):
        state = np.asarray(sample['states'])
        actions = np.asarray(sample['actions'])
        if state.shape not in ((17, ), (1, 17)):
            raise ValueError('DROID requires one 17D reference state')
        state = state.reshape(17)
        if (actions.shape != (40, 17) or not np.isfinite(actions).all()
                or not np.isfinite(state).all()):
            raise ValueError('DROID requires finite state and 40x17 actions')
        ref = self._rotation(state[3:9])[0]
        rotations = ref.T @ self._rotation(actions[:, 3:9])
        relative = actions.copy()
        relative[:, :3] = (actions[:, :3] - state[:3]) @ ref
        relative[:, 3:9] = rotations[:, :2].reshape(-1, 6)
        relative[:, 10:] -= state[10:]
        return dict(sample, actions=relative)
