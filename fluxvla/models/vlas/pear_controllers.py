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
"""PEAR closed-loop LIBERO OSC and RoboDojo bimanual motion controllers.

Faithfully implements the kinematics, frame conventions, PD + inertia-decoupled
OSC control law, and SLERP trajectory generation from ``mit-han-lab/pear``:
- ``pear/envs/libero/controller.py``
- ``pear/envs/robodojo/controller.py``
"""

from __future__ import annotations
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .pear_protocol import round_pear_state

GIMBAL_LOCK_TOL = 1e-9


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Fixed-axis REP-103 RPY: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Exact inverse of :func:`rpy_to_matrix` matching PEAR's convention."""
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    sp = min(1.0, max(-1.0, -float(rot[2, 0])))
    if abs(sp) < 1.0 - GIMBAL_LOCK_TOL:
        return np.array(
            [
                math.atan2(float(rot[2, 1]), float(rot[2, 2])),
                math.asin(sp),
                math.atan2(float(rot[1, 0]), float(rot[0, 0])),
            ],
            dtype=np.float64,
        )
    return np.array(
        [
            0.0,
            math.asin(sp),
            math.atan2(-float(rot[0, 1]), float(rot[1, 1])),
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convert ``(x, y, z, w)`` quaternion (robosuite/LIBERO) to 3x3 matrix."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to ``(x, y, z, w)`` unit quaternion."""
    wxyz = matrix_to_quat_wxyz(rot)
    return np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64)


def quat_wxyz_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert ``(w, x, y, z)`` quaternion (Isaac Lab / RoboDojo) to 3x3."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return quat_xyzw_to_matrix((x, y, z, w))


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to ``(w, x, y, z)`` quaternion (w >= 0)."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat = -quat
    return quat


def shortest_axis_angle_xyzw(
    quat_to_xyzw: Sequence[float],
    quat_from_xyzw: Sequence[float],
) -> np.ndarray:
    """Shortest world-frame axis-angle from ``quat_from`` to ``quat_to``."""
    x1, y1, z1, w1 = np.asarray(quat_to_xyzw, dtype=np.float64).reshape(4)
    x0, y0, z0, w0 = np.asarray(quat_from_xyzw, dtype=np.float64).reshape(4)
    norm1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1 + w1 * w1) or 1.0
    norm0 = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0) or 1.0
    x1, y1, z1, w1 = x1 / norm1, y1 / norm1, z1 / norm1, w1 / norm1
    # Inverse of unit quat_from is (-x0, -y0, -z0, w0).
    ix0, iy0, iz0, iw0 = -x0 / norm0, -y0 / norm0, -z0 / norm0, w0 / norm0
    qx = w1 * ix0 + x1 * iw0 + y1 * iz0 - z1 * iy0
    qy = w1 * iy0 - x1 * iz0 + y1 * iw0 + z1 * ix0
    qz = w1 * iz0 + x1 * iy0 - y1 * ix0 + z1 * iw0
    qw = w1 * iw0 - x1 * ix0 - y1 * iy0 - z1 * iz0
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    vec = np.array([qx, qy, qz], dtype=np.float64)
    sin_half = float(np.linalg.norm(vec))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, max(0.0, float(qw)))
    return vec * (angle / sin_half)


def slerp_wxyz(
    q_start: Sequence[float],
    q_end: Sequence[float],
    step_n: int,
) -> np.ndarray:
    """Interpolate ``step_n`` unit ``(w, x, y, z)`` quats for t in 1..N."""
    q0 = np.asarray(q_start, dtype=np.float64).reshape(4)
    q1 = np.asarray(q_end, dtype=np.float64).reshape(4)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    fractions = np.arange(1, step_n + 1, dtype=np.float64)[:, None] / step_n
    if dot > 0.9995:
        quats = (1.0 - fractions) * q0[None, :] + fractions * q1[None, :]
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    else:
        theta = math.acos(min(1.0, dot))
        sin_theta = math.sin(theta)
        w0 = np.sin((1.0 - fractions) * theta) / sin_theta
        w1 = np.sin(fractions * theta) / sin_theta
        quats = w0 * q0[None, :] + w1 * q1[None, :]
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    neg_mask = quats[:, 0] < 0.0
    quats[neg_mask] *= -1.0
    return quats


def unwrap_libero_scene(env: Any) -> Any:
    """Resolve the underlying robosuite OffScreenRenderEnv if available."""
    if env is None:
        return None
    for candidate in (env, getattr(env, 'env', None)):
        if (candidate is not None and hasattr(candidate, 'sim')
                and hasattr(candidate, 'robots')):
            return candidate
    return None


def _compute_opspace_inertias(
    mass_matrix: np.ndarray,
    j_full: np.ndarray,
    j_pos: np.ndarray,
    j_ori: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy equivalent of robosuite's ``opspace_matrices``."""
    m_inv = np.linalg.inv(np.asarray(mass_matrix, dtype=np.float64))
    j_full = np.asarray(j_full, dtype=np.float64)
    j_pos = np.asarray(j_pos, dtype=np.float64)
    j_ori = np.asarray(j_ori, dtype=np.float64)
    lambda_full = np.linalg.inv(j_full @ m_inv @ j_full.T)
    lambda_pos = np.linalg.inv(j_pos @ m_inv @ j_pos.T)
    lambda_ori = np.linalg.inv(j_ori @ m_inv @ j_ori.T)
    return lambda_full, lambda_pos, lambda_ori


class PearLiberoMotionController:
    """Step-by-step closed-loop LIBERO OSC controller matching PEAR."""

    SCHEMA: Dict[str, Tuple[str, ...]] = {
        'arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'gripper': ('width', ),
    }
    DECIMAL_N_BY_QUANTITY: Dict[str, int] = {
        'x': 1,
        'y': 1,
        'z': 1,
        'roll': 2,
        'pitch': 2,
        'yaw': 2,
        'width': 1,
    }
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    CONTROL_DT_S = 0.05

    def __init__(
            self,
            observation: Mapping[str, Any],
            action: Mapping[str, Mapping[str, float]],
            *,
            scene: Any = None,
            default_base_pos: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.scene = unwrap_libero_scene(scene)
        self.default_base_pos = np.asarray(
            default_base_pos, dtype=np.float64).reshape(3)

        measured = self.measured_quantities(
            observation,
            scene=self.scene,
            default_base_pos=self.default_base_pos,
        )
        targets = dict(measured)
        for quantity, change in action['arm'].items():
            targets[quantity] += float(change)

        base_pos, base_rot = self.base_pose(
            self.scene, default_base_pos=self.default_base_pos)
        self.pos_target = base_pos + base_rot @ (
            np.array([targets['x'], targets['y'], targets['z']],
                     dtype=np.float64) / 100.0)
        target_rot = base_rot @ rpy_to_matrix(
            [targets['roll'], targets['pitch'], targets['yaw']])
        self.quat_target = matrix_to_quat_xyzw(target_rot)

        width_change = float(action['gripper']['width'])
        self.opening_target: Optional[float] = (
            float(np.sign(width_change)) if width_change != 0.0 else None)
        self.width_target: Optional[float] = (
            None if self.opening_target is None else self.GRIP_SPAN_CM *
            (self.opening_target + 1.0) / 2.0)

        self.pos, self.quat, self.gap = self.tool_pose_and_gap(observation)
        self._fallback_opening = float(
            np.clip(2.0 * (self.gap * 100.0 / self.GRIP_SPAN_CM) - 1.0, -1.0,
                    1.0))
        self.vel, self.ang_vel = self._read_velocity(
            prev_pos=None, prev_quat=None)
        self.least_pos_err = math.inf
        self.least_rot_err = math.inf
        self.stall_step_n = 0
        self.slow_stall_step_n = 0
        self.is_stopping = False
        self.step_count = 0
        self.last_outcome: Optional[str] = None

    @classmethod
    def state(
        cls,
        observation: Mapping[str, Any],
        *,
        scene: Any = None,
        default_base_pos: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Dict[str, Dict[str, float]]:
        """Return rounded ``{"arm": ..., "gripper": ...}`` state for PEAR."""
        measured = cls.measured_quantities(
            observation,
            scene=scene,
            default_base_pos=default_base_pos,
        )
        by_part = {
            part: {q: measured[q]
                   for q in quantities}
            for part, quantities in cls.SCHEMA.items()
        }
        return round_pear_state(by_part, cls.DECIMAL_N_BY_QUANTITY)

    @classmethod
    def measured_quantities(
        cls,
        observation: Mapping[str, Any],
        *,
        scene: Any = None,
        default_base_pos: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Dict[str, float]:
        resolved_scene = unwrap_libero_scene(scene)
        base_pos, base_rot = cls.base_pose(
            resolved_scene, default_base_pos=default_base_pos)
        tool_pos, tool_quat, gap = cls.tool_pose_and_gap(observation)
        pos_cm = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = matrix_to_rpy(base_rot.T @ quat_xyzw_to_matrix(tool_quat))
        values = dict(zip(cls.SCHEMA['arm'], [*pos_cm, *rpy]))
        values['width'] = gap * 100.0
        return values

    @staticmethod
    def base_pose(
        scene: Any,
        *,
        default_base_pos: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Tuple[np.ndarray, np.ndarray]:
        if scene is not None:
            sim = scene.sim
            body_id = sim.model.body_name2id('robot0_base')
            return (
                np.array(sim.data.body_xpos[body_id], dtype=np.float64),
                np.array(sim.data.body_xmat[body_id],
                         dtype=np.float64).reshape(3, 3),
            )
        return (
            np.asarray(default_base_pos, dtype=np.float64).reshape(3),
            np.eye(3, dtype=np.float64),
        )

    @staticmethod
    def tool_pose_and_gap(
        observation: Mapping[str,
                             Any], ) -> Tuple[np.ndarray, np.ndarray, float]:
        pos_raw = (
            observation['eef_pos']
            if 'eef_pos' in observation else observation['robot0_eef_pos'])
        quat_raw = (
            observation['eef_quat']
            if 'eef_quat' in observation else observation['robot0_eef_quat'])
        grip_raw = (
            observation['gripper_qpos'] if 'gripper_qpos' in observation else
            observation['robot0_gripper_qpos'])
        pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1)[:3]
        quat = np.asarray(quat_raw, dtype=np.float64).reshape(-1)[:4]
        grip = np.asarray(grip_raw, dtype=np.float64).reshape(-1)
        gap = float(grip[0] - grip[1]) if grip.size >= 2 else float(grip[0])
        return pos, quat, gap

    def next_native_action(self) -> np.ndarray:
        """Compute the next 7D native LIBERO OSC action ``[-1, 1]^7``."""
        arm_offsets = self._arm_offsets()
        grip_dir = self._grip_direction()
        if self.scene is None:
            self._fallback_opening = float(
                np.clip(self._fallback_opening - grip_dir * self.GRIP_RATE,
                        -1.0, 1.0))
        self.step_count += 1
        return np.concatenate([arm_offsets, [grip_dir]]).astype(np.float64)

    def update_after_step(
        self,
        observation: Mapping[str, Any],
        *,
        scene: Any = None,
    ) -> Optional[str]:
        """Update controller state after ``env.step`` and return outcome."""
        if scene is not None:
            self.scene = unwrap_libero_scene(scene)
        prev_pos = self.pos.copy()
        prev_quat = self.quat.copy()
        prev_gap = self.gap

        self.pos, self.quat, self.gap = self.tool_pose_and_gap(observation)
        self.vel, self.ang_vel = self._read_velocity(
            prev_pos=prev_pos, prev_quat=prev_quat)

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(
            np.linalg.norm(
                shortest_axis_angle_xyzw(self.quat_target, self.quat)))
        is_slow = (
            float(np.linalg.norm(self.vel)) < self.REST_MPS
            and float(np.linalg.norm(self.ang_vel)) < self.REST_RADPS)

        fingers_done = (
            self.width_target is None
            or abs(self.gap - prev_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM)
        opening_reached = (
            self.opening_target is None
            or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2)
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            self.last_outcome = 'stopped' if self.is_stopping else 'reached'
            return self.last_outcome
        if not self.is_stopping:
            if (arm_reached or pos_err < self.least_pos_err - self.PROGRESS_M
                    or rot_err < self.least_rot_err - self.PROGRESS_RAD):
                self.least_pos_err = min(self.least_pos_err, pos_err)
                self.least_rot_err = min(self.least_rot_err, rot_err)
                self.stall_step_n = 0
                self.slow_stall_step_n = 0
            else:
                self.stall_step_n += 1
                self.slow_stall_step_n = (
                    self.slow_stall_step_n + 1 if is_slow else 0)

            if not arm_reached and (
                    self.slow_stall_step_n >= self.BLOCKED_STEP_N
                    or self.stall_step_n >= self.STALL_STEP_N):
                self.is_stopping = True
                self.pos_target = self.pos.copy()
                self.quat_target = self.quat.copy()
                if is_at_rest:
                    self.last_outcome = 'stopped'
                    return self.last_outcome

        if self.step_count >= self.MAX_ACTION_STEP_N:
            self.last_outcome = 'timeout'
            return self.last_outcome
        return None

    def _arm_offsets(self) -> np.ndarray:
        rot_err = shortest_axis_angle_xyzw(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array(
            [self.SPAN_M] * 3 + [self.SPAN_RAD] * 3, dtype=np.float64)
        offsets = np.clip(
            (np.concatenate([self.pos_target - self.pos, rot_err]) -
             self.LEAD_S * twist) / span,
            -1.0,
            1.0,
        )
        if self.scene is None:
            return offsets
        if (float(np.linalg.norm(rot_err)) > self.DECOUPLE_ROT_ERR_RAD
                or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD):
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower, upper = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(
            np.min(
                np.minimum(joint_positions - lower, upper - joint_positions)))

    def _decouple(
        self,
        offsets: np.ndarray,
        twist: np.ndarray,
    ) -> np.ndarray:
        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, 'uncoupling', False):
            return offsets
        lambda_full, lambda_pos, lambda_ori = _compute_opspace_inertias(
            ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        block_inertia = np.zeros((6, 6), dtype=np.float64)
        block_inertia[:3, :3] = lambda_pos
        block_inertia[3:, 3:] = lambda_ori
        scale = np.array(
            [self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3,
            dtype=np.float64)
        coupling = (
            np.linalg.solve(lambda_full, block_inertia) *
            (scale[None, :] / scale[:, None]))
        coupling_inv = np.linalg.solve(
            coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6),
            coupling.T,
        )
        damping_ratio = float(ctrl.kd[0] / ctrl.kp[0])
        decoupled = (
            coupling_inv @ offsets + damping_ratio *
            (np.eye(6) - coupling_inv) @ (twist / scale))
        correction = np.clip(decoupled - offsets, -self.DECOUPLE_MAX,
                             self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = self._opening()
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def _opening(self) -> float:
        if self.scene is not None:
            gripper = self.scene.robots[0].gripper
            return float(gripper.current_action[0])
        return self._fallback_opening

    def _read_velocity(
        self,
        *,
        prev_pos: Optional[np.ndarray],
        prev_quat: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.scene is not None:
            sim = self.scene.sim
            site = self.scene.robots[0].controller.eef_name
            vel = np.asarray(sim.data.get_site_xvelp(site), dtype=np.float64)
            ang_vel = np.asarray(
                sim.data.get_site_xvelr(site), dtype=np.float64)
            return vel, ang_vel
        if prev_pos is None or prev_quat is None:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        vel = (self.pos - prev_pos) / self.CONTROL_DT_S
        ang_vel = shortest_axis_angle_xyzw(self.quat,
                                           prev_quat) / self.CONTROL_DT_S
        return vel, ang_vel


class PearRobodojoMotionController:
    """Bimanual ARX5 trajectory interpolator matching PEAR's RoboDojo env."""

    SCHEMA: Dict[str, Tuple[str, ...]] = {
        'left_arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'right_arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'left_gripper': ('width', ),
        'right_gripper': ('width', ),
    }
    DECIMAL_N_BY_QUANTITY: Dict[str, int] = {
        'x': 1,
        'y': 1,
        'z': 1,
        'roll': 2,
        'pitch': 2,
        'yaw': 2,
        'width': 1,
    }
    WORLD_TO_ROBOT = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ORIGIN_CM = np.array([-45.0, 0.0, 76.5], dtype=np.float64)
    GRIPPER_FRAME = np.array(
        [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    TOOL_OFFSET_M = np.array([0.155, 0.0, 0.0], dtype=np.float64)
    GRIPPER_OPEN_CM = 8.8
    STEP_POS_M = 0.02
    STEP_ROT_RAD = math.radians(10.0)
    STEP_ROUNDING = 1e-9
    HOLD_SETTLE_STEP_N = 15

    @classmethod
    def tool_pose_of_link(cls, link_pose: Sequence[float]) -> np.ndarray:
        """Convert wrist-link world pose ``[x,y,z,qw,qx,qy,qz]`` to TCP."""
        pose = np.asarray(link_pose, dtype=np.float64).reshape(7)
        rot = quat_wxyz_to_matrix(pose[3:7])
        tool_pos = pose[:3] + rot @ cls.TOOL_OFFSET_M
        quat = pose[3:7] / np.linalg.norm(pose[3:7])
        if quat[0] < 0.0:
            quat = -quat
        return np.concatenate([tool_pos, quat])

    @classmethod
    def link_pose_of_tool(cls, tool_pose: np.ndarray) -> np.ndarray:
        """Convert TCP poses ``[..., 7]`` back to wrist-link poses."""
        poses = np.asarray(tool_pose, dtype=np.float64)
        single = poses.ndim == 1
        if single:
            poses = poses[None, :]
        out = poses.copy()
        for idx in range(poses.shape[0]):
            rot = quat_wxyz_to_matrix(poses[idx, 3:7])
            out[idx, :3] = poses[idx, :3] - rot @ cls.TOOL_OFFSET_M
            quat = out[idx, 3:7] / np.linalg.norm(out[idx, 3:7])
            if quat[0] < 0.0:
                quat = -quat
            out[idx, 3:7] = quat
        return out[0] if single else out

    @classmethod
    def robot_quantities(cls, tool_pose: Sequence[float]) -> Dict[str, float]:
        """Convert world TCP ``[x,y,z,qw,qx,qy,qz]`` to PEAR quantities."""
        pose = np.asarray(tool_pose, dtype=np.float64).reshape(7)
        pos_cm = cls.WORLD_TO_ROBOT @ pose[:3] * 100.0 - cls.ORIGIN_CM
        rot_robot = (
            cls.WORLD_TO_ROBOT @ quat_wxyz_to_matrix(pose[3:7])
            @ cls.GRIPPER_FRAME)
        rpy = matrix_to_rpy(rot_robot)
        return dict(zip(cls.SCHEMA['left_arm'], [*pos_cm, *rpy]))

    @classmethod
    def world_pose(cls, arm_quantities: Mapping[str, float]) -> np.ndarray:
        """Inverse of :meth:`robot_quantities` -> world TCP pose."""
        pos_cm = np.array(
            [
                float(arm_quantities['x']),
                float(arm_quantities['y']),
                float(arm_quantities['z']),
            ],
            dtype=np.float64,
        )
        world_pos = cls.WORLD_TO_ROBOT.T @ ((pos_cm + cls.ORIGIN_CM) / 100.0)
        rpy = [
            float(arm_quantities['roll']),
            float(arm_quantities['pitch']),
            float(arm_quantities['yaw']),
        ]
        world_rot = (
            cls.WORLD_TO_ROBOT.T @ rpy_to_matrix(rpy) @ cls.GRIPPER_FRAME.T)
        return np.concatenate([world_pos, matrix_to_quat_wxyz(world_rot)])

    @classmethod
    def measured_state(
        cls,
        left_link_pose: Sequence[float],
        right_link_pose: Sequence[float],
        left_gripper_01: float,
        right_gripper_01: float,
    ) -> Dict[str, Dict[str, float]]:
        left_tool = cls.tool_pose_of_link(left_link_pose)
        right_tool = cls.tool_pose_of_link(right_link_pose)
        return {
            'left_arm': cls.robot_quantities(left_tool),
            'right_arm': cls.robot_quantities(right_tool),
            'left_gripper': {
                'width': float(left_gripper_01) * cls.GRIPPER_OPEN_CM,
            },
            'right_gripper': {
                'width': float(right_gripper_01) * cls.GRIPPER_OPEN_CM,
            },
        }

    @classmethod
    def state(
        cls,
        left_link_pose: Sequence[float],
        right_link_pose: Sequence[float],
        left_gripper_01: float,
        right_gripper_01: float,
    ) -> Dict[str, Dict[str, float]]:
        measured = cls.measured_state(
            left_link_pose=left_link_pose,
            right_link_pose=right_link_pose,
            left_gripper_01=left_gripper_01,
            right_gripper_01=right_gripper_01,
        )
        return round_pear_state(measured, cls.DECIMAL_N_BY_QUANTITY)

    @classmethod
    def resolve_gripper_command(
        cls,
        width_change: float,
        previous_command_01: float,
    ) -> float:
        """PEAR RoboDojo gripper command: >0 opens (1.0), <0 closes (0.0)."""
        delta = float(width_change)
        if delta > 0.0:
            return 1.0
        if delta < 0.0:
            return 0.0
        return float(np.clip(previous_command_01, 0.0, 1.0))

    @classmethod
    def plan_ee_chunk(
        cls,
        *,
        left_link_pose: Sequence[float],
        right_link_pose: Sequence[float],
        left_gripper_01: float,
        right_gripper_01: float,
        action: Mapping[str, Mapping[str, float]],
        prev_left_grip_cmd: Optional[float] = None,
        prev_right_grip_cmd: Optional[float] = None,
        settle_steps: int = HOLD_SETTLE_STEP_N,
        max_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Plan interpolated + settling ``[T, 16]`` world wrist-link EE chunk.

        Returns ``(chunk, left_grip_cmd, right_grip_cmd)`` where each row of
        ``chunk`` follows RoboDojo's 16D EE contract:
        ``[left_ee_pose(7), left_grip(1), right_ee_pose(7), right_grip(1)]``.
        """
        left_link_cur = np.asarray(left_link_pose, dtype=np.float64).reshape(7)
        right_link_cur = np.asarray(
            right_link_pose, dtype=np.float64).reshape(7)
        left_tool_cur = cls.tool_pose_of_link(left_link_cur)
        right_tool_cur = cls.tool_pose_of_link(right_link_cur)
        measured = {
            'left_arm': cls.robot_quantities(left_tool_cur),
            'right_arm': cls.robot_quantities(right_tool_cur),
        }

        left_moved = any(float(v) != 0.0 for v in action['left_arm'].values())
        right_moved = any(
            float(v) != 0.0 for v in action['right_arm'].values())

        if left_moved:
            left_arm_tgt = {
                k:
                float(measured['left_arm'][k]) + float(action['left_arm'][k])
                for k in cls.SCHEMA['left_arm']
            }
            left_tool_tgt = cls.world_pose(left_arm_tgt)
            left_steps = cls._required_steps(left_tool_cur, left_tool_tgt)
        else:
            left_tool_tgt = left_tool_cur
            left_steps = 1

        if right_moved:
            right_arm_tgt = {
                k:
                float(measured['right_arm'][k]) + float(action['right_arm'][k])
                for k in cls.SCHEMA['right_arm']
            }
            right_tool_tgt = cls.world_pose(right_arm_tgt)
            right_steps = cls._required_steps(right_tool_cur, right_tool_tgt)
        else:
            right_tool_tgt = right_tool_cur
            right_steps = 1

        left_grip_cmd = cls.resolve_gripper_command(
            action['left_gripper']['width'],
            left_gripper_01
            if prev_left_grip_cmd is None else prev_left_grip_cmd,
        )
        right_grip_cmd = cls.resolve_gripper_command(
            action['right_gripper']['width'],
            right_gripper_01
            if prev_right_grip_cmd is None else prev_right_grip_cmd,
        )

        step_n = max(left_steps, right_steps, 1)
        if left_moved:
            left_traj_link = cls.link_pose_of_tool(
                cls._interpolate_pose(left_tool_cur, left_tool_tgt, step_n))
        else:
            left_traj_link = np.repeat(left_link_cur[None, :], step_n, axis=0)

        if right_moved:
            right_traj_link = cls.link_pose_of_tool(
                cls._interpolate_pose(right_tool_cur, right_tool_tgt, step_n))
        else:
            right_traj_link = np.repeat(
                right_link_cur[None, :], step_n, axis=0)

        left_grip_traj = np.full((step_n, 1), left_grip_cmd, dtype=np.float64)
        right_grip_traj = np.full((step_n, 1),
                                  right_grip_cmd,
                                  dtype=np.float64)

        motion_chunk = np.concatenate(
            [
                left_traj_link,
                left_grip_traj,
                right_traj_link,
                right_grip_traj,
            ],
            axis=1,
        )
        if settle_steps > 0:
            hold = np.repeat(motion_chunk[-1:, :], int(settle_steps), axis=0)
            chunk = np.concatenate([motion_chunk, hold], axis=0)
        else:
            chunk = motion_chunk

        if max_steps is not None and max_steps > 0:
            chunk = chunk[:int(max_steps)]
        return chunk.astype(np.float32), left_grip_cmd, right_grip_cmd

    @classmethod
    def _required_steps(
        cls,
        pose_start: np.ndarray,
        pose_end: np.ndarray,
    ) -> int:
        pos_dist = float(np.linalg.norm(pose_end[:3] - pose_start[:3]))
        q0 = pose_start[3:7] / np.linalg.norm(pose_start[3:7])
        q1 = pose_end[3:7] / np.linalg.norm(pose_end[3:7])
        dot = min(1.0, abs(float(np.dot(q0, q1))))
        rot_dist = 2.0 * math.acos(dot)
        raw = max(pos_dist / cls.STEP_POS_M, rot_dist / cls.STEP_ROT_RAD)
        return max(math.ceil(raw - cls.STEP_ROUNDING), 1)

    @staticmethod
    def _interpolate_scalar(
        start: float,
        end: float,
        step_n: int,
    ) -> np.ndarray:
        fractions = np.arange(1, step_n + 1, dtype=np.float64) / step_n
        return (1.0 - fractions) * start + fractions * end

    @classmethod
    def _interpolate_pose(
        cls,
        pose_start: np.ndarray,
        pose_end: np.ndarray,
        step_n: int,
    ) -> np.ndarray:
        fractions = np.arange(
            1, step_n + 1, dtype=np.float64)[:, None] / step_n
        pos = ((1.0 - fractions) * pose_start[None, :3] +
               fractions * pose_end[None, :3])
        quats = slerp_wxyz(pose_start[3:7], pose_end[3:7], step_n)
        return np.concatenate([pos, quats], axis=1)


class PearRobodojoClosedLoopController:
    """Closed-loop bimanual ARX-X5 controller matching ``pear/envs/robodojo``.

    Executes inside the Isaac Sim ``EvalEnv`` process using official 32-seed
    cuRobo IK, elbow-bend filtering, 1.0 rad joint-jump rejection,
    0.3 rad per-step drive clamping, and 6-step contact-stall detection.
    """

    SCHEMA: Dict[str, Tuple[str, ...]] = PearRobodojoMotionController.SCHEMA
    ARMS: Tuple[str, str] = ('left', 'right')
    DECIMAL_N_BY_QUANTITY: Dict[str, int] = (
        PearRobodojoMotionController.DECIMAL_N_BY_QUANTITY)
    WORLD_TO_ROBOT = PearRobodojoMotionController.WORLD_TO_ROBOT
    ORIGIN_CM = PearRobodojoMotionController.ORIGIN_CM
    GRIPPER_FRAME = PearRobodojoMotionController.GRIPPER_FRAME
    TOOL_OFFSET_M = PearRobodojoMotionController.TOOL_OFFSET_M

    STEP_M = 0.02
    STEP_RAD = math.radians(10.0)
    JOINT_STEP_RAD = 0.3
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    GRIP_TOL_M = 0.0025
    GRIP_STILL_M = 3e-4
    GRIP_STILL_STEP_N = 3
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    IK_JUMP_RAD = 1.0
    IK_SEED_N = 32
    ELBOW_INDEX = 2
    ELBOW_OFFSET_RAD = math.atan2(0.056, 0.245)
    ELBOW_RANGE_RAD = (-ELBOW_OFFSET_RAD, math.pi - ELBOW_OFFSET_RAD)
    STEP_ROUNDING = 1e-9
    SLERP_LINEAR_DOT = 0.9995

    def __init__(
        self,
        env: Any,
        observation: Mapping[str, Any],
        *,
        target_pose_fn: Any = None,
    ) -> None:
        self.env = env
        self.target_pose_fn = target_pose_fn
        target_robots = [
            robot for robot in env.robot_manager.robot_list
            if robot.type == 'target'
        ]
        self.robots = dict(zip(self.ARMS, target_robots))
        self.grip_commands: Dict[str, float] = {
            arm: float(observation['state'][f'{arm}_ee_joint_state'][0])
            for arm in self.ARMS
        }
        self.joint_targets: Dict[str, np.ndarray] = {
            arm: env.robot_manager.get_joint(robot, [0])[0]
            for arm, robot in self.robots.items()
        }
        self.last_steps_executed: int = 0

    def move(
        self,
        action: Mapping[str, Mapping[str, float]],
        *,
        step_callback: Any = None,
    ) -> str:
        """Return ``reached``, ``stopped`` or ``done`` after moving."""
        goals = self._goals(action)
        goal_poses = {
            arm: goal['pose']
            for arm, goal in goals.items() if goal['pose'] is not None
        }
        gripper_arms = [
            arm for arm, goal in goals.items() if goal['opening'] is not None
        ]

        for arm in gripper_arms:
            self.grip_commands[arm] = float(goals[arm]['opening'])

        tool_poses = {arm: self._measured_tool_pose(arm) for arm in goal_poses}
        start_poses = dict(tool_poses)
        waypoints = dict(tool_poses)
        waypoint_numbers = dict.fromkeys(goal_poses, 0)
        distances = [
            self._distance(tool_poses[arm], pose)
            for arm, pose in goal_poses.items()
        ]
        waypoint_n = max([1] + [
            math.ceil(
                max(distance_m / self.STEP_M, angle_rad / self.STEP_RAD) -
                self.STEP_ROUNDING) for distance_m, angle_rad in distances
        ])

        least_distances = dict.fromkeys(goal_poses, (math.inf, math.inf))
        stall_step_n_by_arm = dict.fromkeys(goal_poses, 0)
        reached_arms: set[str] = set()
        stopped_arms: set[str] = set()
        finger_joints = {arm: self._fingers(arm) for arm in gripper_arms}
        still_step_n_by_arm = dict.fromkeys(gripper_arms, 0)
        self.last_steps_executed = 0

        for step_idx in range(self.MAX_ACTION_STEP_N):
            moving_arms = [
                arm for arm in goal_poses
                if arm not in (reached_arms | stopped_arms)
            ]
            for arm in moving_arms:
                distance_m, angle_rad = self._distance(tool_poses[arm],
                                                       waypoints[arm])
                if (waypoint_numbers[arm] < waypoint_n
                        and distance_m <= self.STEP_M
                        and angle_rad <= self.STEP_RAD):
                    waypoint_numbers[arm] += 1
                    waypoints[arm] = self.interpolate(
                        start_poses[arm],
                        goal_poses[arm],
                        waypoint_numbers[arm] / waypoint_n,
                    )

            self._step({arm: waypoints[arm] for arm in moving_arms})
            self.last_steps_executed = step_idx + 1
            if step_callback is not None:
                step_callback(step_idx)
            if self._ended():
                return 'done'

            tool_poses = {
                arm: self._measured_tool_pose(arm)
                for arm in goal_poses
            }
            for arm in moving_arms:
                distance_m, angle_rad = self._distance(tool_poses[arm],
                                                       goal_poses[arm])
                least_distance_m, least_angle_rad = least_distances[arm]
                if (distance_m <= self.POS_TOL_M
                        and angle_rad <= self.ROT_TOL_RAD):
                    reached_arms.add(arm)
                elif (distance_m < least_distance_m - self.PROGRESS_M
                      or angle_rad < least_angle_rad - self.PROGRESS_RAD):
                    stall_step_n_by_arm[arm] = 0
                else:
                    stall_step_n_by_arm[arm] += 1
                    if stall_step_n_by_arm[arm] >= self.STALL_STEP_N:
                        stopped_arms.add(arm)
                        self._hold(arm)
                least_distances[arm] = (
                    min(least_distance_m, distance_m),
                    min(least_angle_rad, angle_rad),
                )

            for arm in gripper_arms:
                measured_fingers = self._fingers(arm)
                is_still = (
                    float(
                        np.max(np.abs(measured_fingers - finger_joints[arm])))
                    < self.GRIP_STILL_M)
                still_step_n_by_arm[arm] = (
                    still_step_n_by_arm[arm] + 1 if is_still else 0)
                finger_joints[arm] = measured_fingers

            grippers_done = all(
                self._gripper_done(arm, finger_joints[arm],
                                   still_step_n_by_arm[arm])
                for arm in gripper_arms)
            if (len(reached_arms | stopped_arms) == len(goal_poses)
                    and grippers_done):
                break
        else:
            for arm in set(goal_poses) - reached_arms - stopped_arms:
                stopped_arms.add(arm)
                self._hold(arm)

        self.env.is_episode_end()
        if self._ended():
            return 'done'
        return 'reached' if not stopped_arms and grippers_done else 'stopped'

    def state(self) -> Dict[str, Dict[str, float]]:
        """Rounded robot quantities matching ``pear/envs/robodojo``."""
        return round_pear_state(self._measured_quantities(),
                                self.DECIMAL_N_BY_QUANTITY)

    def _goals(
        self,
        action: Mapping[str, Mapping[str, float]],
    ) -> Dict[str, Dict[str, Any]]:
        exact_quantities = self._measured_quantities()
        goals: Dict[str, Dict[str, Any]] = {}
        for arm in self.ARMS:
            changes = action[f'{arm}_arm']
            quantities = exact_quantities[f'{arm}_arm']
            is_moved = any(float(v) != 0.0 for v in changes.values())
            pose = (
                self.tool_pose_of_quantities({
                    quantity: quantities[quantity] + float(changes[quantity])
                    for quantity in quantities
                }) if is_moved else None)
            width_change = float(action[f'{arm}_gripper']['width'])
            opening = (None if width_change == 0.0 else
                       1.0 if width_change > 0.0 else 0.0)
            if pose is not None or opening is not None:
                goals[arm] = {'pose': pose, 'opening': opening}

        if not goals:
            goals = {
                arm: {
                    'pose':
                    self.tool_pose_of_quantities(
                        exact_quantities[f'{arm}_arm']),
                    'opening':
                    None,
                }
                for arm in self.ARMS
            }
        return goals

    def _step(self, waypoints: Mapping[str, Sequence[float]]) -> None:
        manager = self.env.robot_manager
        native_action: Dict[str, Any] = {}
        lower_limit, upper_limit = self.ELBOW_RANGE_RAD

        for arm, robot in self.robots.items():
            if arm in waypoints:
                current_joints = manager.get_joint(robot, [0])[0]
                link_pose = self.link_pose_of_tool(waypoints[arm])
                for joints in self._ik_solutions(robot, link_pose):
                    joints = (
                        joints - 2.0 * np.pi * np.round(
                            (joints - current_joints) / (2.0 * np.pi)))
                    jump = float(np.max(np.abs(joints - current_joints)))
                    if (lower_limit <= joints[self.ELBOW_INDEX] <= upper_limit
                            and jump <= self.IK_JUMP_RAD):
                        if jump > self.JOINT_STEP_RAD:
                            joints = (
                                current_joints + (joints - current_joints) *
                                np.float32(self.JOINT_STEP_RAD / jump))
                        self.joint_targets[arm] = joints
                        break
            native_action[manager.process_name(
                robot.arm_name)] = self.joint_targets[arm]
            native_action[manager.process_name(
                robot.gripper_name)] = [self.grip_commands[arm]]

        self.env.take_action(native_action)
        self.env.is_episode_end()
        if self.env.end_flag[0]:
            self.env.is_episode_end()

    def _ik_solutions(
        self,
        robot: Any,
        link_pose: Sequence[float],
    ) -> list[np.ndarray]:
        if self.target_pose_fn is not None:
            calculate_target_pose = self.target_pose_fn
        else:
            from utils.transformer import calculate_target_pose

        manager = self.env.robot_manager
        planner = manager.ik_solver[robot.robot_name]
        target = calculate_target_pose(
            list(robot.entity_origin_pose),
            planner.robot_origin_pose,
            list(link_pose),
        )
        position, quaternion = planner._trans_from_world_to_base(
            np.array(planner.robot_origin_pose, dtype=np.float32),
            np.array(target, dtype=np.float32),
        )
        position = position + np.asarray(planner.frame_bias, dtype=np.float32)

        result = planner.ik_solver.solve_pose(
            goal_tool_poses=planner._build_goal_pose(position, quaternion),
            current_state=planner._build_joint_state(
                manager.get_joint(robot, [0])[0]),
            return_seeds=self.IK_SEED_N,
        )
        if result.success is None:
            return []

        names = list(result.js_solution.joint_names)
        positions = (
            result.js_solution.position.detach().cpu().numpy().reshape(
                -1, len(names)))
        joint_indices = [
            names.index(name) for name in planner.active_joints_name
        ]
        success_seeds = np.flatnonzero(
            result.success.detach().cpu().numpy().reshape(-1))
        return [positions[seed, joint_indices] for seed in success_seeds]

    def _ended(self) -> bool:
        return bool(self.env.end_flag[0]) or (0 in self.env.unstable_envs)

    def _hold(self, arm: str) -> None:
        self.joint_targets[arm] = self.env.robot_manager.get_joint(
            self.robots[arm], [0])[0]

    def _gripper_done(
        self,
        arm: str,
        finger_joints: np.ndarray,
        still_step_n: int,
    ) -> bool:
        lower_limit, upper_limit = self.robots[arm].gripper_scale
        opening = (
            lower_limit + self.grip_commands[arm] *
            (upper_limit - lower_limit))
        return (still_step_n >= self.GRIP_STILL_STEP_N
                or abs(float(finger_joints[0]) - opening) <= self.GRIP_TOL_M)

    def _measured_quantities(self) -> Dict[str, Dict[str, float]]:
        poses = {arm: self._measured_tool_pose(arm) for arm in self.ARMS}
        fingers = {
            arm: [float(x) for x in self._fingers(arm)]
            for arm in self.ARMS
        }
        return self.quantities(poses, fingers)

    def _measured_tool_pose(self, arm: str) -> list[float]:
        raw = self.env.robot_manager.get_real_endpose(self.robots[arm], [0])[0]
        return PearRobodojoMotionController.tool_pose_of_link(raw).tolist()

    def _fingers(self, arm: str) -> np.ndarray:
        raw = self.env.robot_manager.get_end_effector_real_val(
            self.robots[arm], [0])[0]
        return np.asarray(raw, dtype=np.float64)

    @classmethod
    def quantities(
        cls,
        poses: Mapping[str, Sequence[float]],
        fingers: Mapping[str, Sequence[float]],
    ) -> Dict[str, Dict[str, float]]:
        exact: Dict[str, Dict[str, float]] = {}
        for arm in cls.ARMS:
            exact[
                f'{arm}_arm'] = PearRobodojoMotionController.robot_quantities(
                    poses[arm])
            exact[f'{arm}_gripper'] = {
                'width': 100.0 * max(0.0, float(sum(fingers[arm][:2]))),
            }
        return {
            part: {q: float(v)
                   for q, v in exact[part].items()}
            for part in cls.SCHEMA
        }

    @classmethod
    def tool_pose_of_quantities(
        cls,
        values: Mapping[str, float],
    ) -> list[float]:
        return PearRobodojoMotionController.world_pose(values).tolist()

    @classmethod
    def link_pose_of_tool(cls, tool_pose: Sequence[float]) -> list[float]:
        return PearRobodojoMotionController.link_pose_of_tool(
            np.asarray(tool_pose, dtype=np.float64)).tolist()

    @classmethod
    def _distance(
        cls,
        a: Sequence[float],
        b: Sequence[float],
    ) -> Tuple[float, float]:
        pos_dist = float(
            np.linalg.norm(
                np.asarray(a[:3], dtype=np.float64) -
                np.asarray(b[:3], dtype=np.float64)))
        qa = np.asarray(a[3:7], dtype=np.float64)
        qb = np.asarray(b[3:7], dtype=np.float64)
        qa = qa / np.linalg.norm(qa)
        qb = qb / np.linalg.norm(qb)
        dot = min(1.0, abs(float(np.dot(qa, qb))))
        return pos_dist, 2.0 * math.acos(dot)

    @classmethod
    def interpolate(
        cls,
        start: Sequence[float],
        goal: Sequence[float],
        t: float,
    ) -> list[float]:
        s = np.asarray(start, dtype=np.float64).reshape(7)
        g = np.asarray(goal, dtype=np.float64).reshape(7)
        pos = s[:3] + float(t) * (g[:3] - s[:3])
        qa = s[3:7] / np.linalg.norm(s[3:7])
        qb = g[3:7] / np.linalg.norm(g[3:7])
        dot = float(np.dot(qa, qb))
        if dot < 0.0:
            qb, dot = -qb, -dot
        if dot > cls.SLERP_LINEAR_DOT:
            quat = qa + float(t) * (qb - qa)
        else:
            theta = math.acos(min(1.0, dot))
            quat = (math.sin((1.0 - float(t)) * theta) * qa +
                    math.sin(float(t) * theta) * qb) / math.sin(theta)
        quat = quat / np.linalg.norm(quat)
        if quat[0] < 0.0:
            quat = -quat
        return pos.tolist() + quat.tolist()
