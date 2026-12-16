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
"""Generic Ruckig-based jerk-constrained trajectory filter.

Usage::

    # Tracking mode (real-time streaming, output length == N)
    positions, velocities, accelerations = ruckig_filter(
        targets=actions[:, dof_indices],
        dt=0.02,
        init_position=qpos,
        max_velocity=5.0, max_acceleration=20.0, max_jerk=20.0,
    )

    # Settle mode (keep stepping until final target reached at rest)
    positions, velocities, accelerations = ruckig_filter(
        targets=waypoints,
        dt=0.02,
        max_velocity=5.0, max_acceleration=20.0, max_jerk=20.0,
        max_settle_steps=1000,
    )
"""

from typing import Sequence, Union

import numpy as np

from .limits import broadcast_limits

try:
    from ruckig import InputParameter, OutputParameter, Result, Ruckig
except ImportError:
    InputParameter = OutputParameter = Result = Ruckig = None


def ruckig_filter(
    targets: np.ndarray,
    dt: float,
    init_position: np.ndarray = None,
    init_velocity: np.ndarray = None,
    init_acceleration: np.ndarray = None,
    max_velocity: Union[float, Sequence[float]] = 3.0,
    max_acceleration: Union[float, Sequence[float]] = 10.0,
    max_jerk: Union[float, Sequence[float]] = 20.0,
    max_settle_steps: int = 0,
    resample_settle: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter a trajectory through Ruckig to enforce jerk constraints.

    Stateless: all necessary state is passed in, all results are returned.

    Args:
        targets: (N, n_dof) desired waypoints.
        dt: Control timestep in seconds.
        init_position: (n_dof,) start position.  Defaults to targets[0].
        init_velocity: (n_dof,) start velocity.  Defaults to zeros.
        init_acceleration: (n_dof,) start acceleration.  Defaults to zeros.
        max_velocity: Per-DOF velocity limit.  Scalar is broadcast.
        max_acceleration: Per-DOF acceleration limit.  Scalar is broadcast.
        max_jerk: Per-DOF jerk limit.  Scalar is broadcast.
        max_settle_steps: Maximum extra steps after the last target to
            continue converging toward the final position at rest.
            0 (default) means no extra steps.
        resample_settle: Keep False to preserve extra settle points at
            the original dt. True is accepted only when no extra points
            are produced; compressing a longer trajectory breaks limits.
    """
    if Ruckig is None:
        raise ImportError(
            'ruckig package is required. Install with: pip install ruckig')

    if targets.ndim != 2 or not targets.shape[0] or not targets.shape[1]:
        raise ValueError('targets must be a nonempty [N, dof] array')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')

    n_dof = targets.shape[1]

    otg = Ruckig(n_dof, dt)
    inp = InputParameter(n_dof)
    out = OutputParameter(n_dof)

    if init_position is None:
        init_position = targets[0]

    inp.current_position = np.asarray(init_position, dtype=float).tolist()
    inp.current_velocity = (
        np.asarray(init_velocity, dtype=float).tolist()
        if init_velocity is not None else [0.0] * n_dof)
    inp.current_acceleration = (
        np.asarray(init_acceleration, dtype=float).tolist()
        if init_acceleration is not None else [0.0] * n_dof)

    inp.max_velocity = broadcast_limits(max_velocity, n_dof)
    inp.max_acceleration = broadcast_limits(max_acceleration, n_dof)
    inp.max_jerk = broadcast_limits(max_jerk, n_dof)

    # positions[0] = init state
    pos_list = [np.array(inp.current_position)]
    vel_list = [np.array(inp.current_velocity)]
    acc_list = [np.array(inp.current_acceleration)]

    n_targets = len(targets)
    for i in range(1, n_targets):
        inp.target_position = targets[i].tolist()
        inp.target_velocity = [0.0] * n_dof
        inp.target_acceleration = [0.0] * n_dof

        otg.update(inp, out)
        pos_list.append(list(out.new_position))
        vel_list.append(list(out.new_velocity))
        acc_list.append(list(out.new_acceleration))
        out.pass_to_input(inp)

    # Settle: keep stepping on the final target until reached or budget used
    if max_settle_steps > 0:
        inp.target_position = targets[-1].tolist()
        inp.target_velocity = [0.0] * n_dof
        inp.target_acceleration = [0.0] * n_dof
        for _ in range(max_settle_steps):
            result = otg.update(inp, out)
            pos_list.append(list(out.new_position))
            vel_list.append(list(out.new_velocity))
            acc_list.append(list(out.new_acceleration))
            out.pass_to_input(inp)
            if result == Result.Finished:
                break

    positions = np.array(pos_list)
    velocities = np.array(vel_list)
    accelerations = np.array(acc_list)

    # Native samples retain the velocity/acceleration/jerk time grid.
    if resample_settle and len(positions) > n_targets:
        raise ValueError(
            'Cannot resample extra settle points at unchanged dt. '
            'Use resample_settle=False and retain the full '
            'trajectory, or use tracking with a fixed horizon.')

    return positions, velocities, accelerations
