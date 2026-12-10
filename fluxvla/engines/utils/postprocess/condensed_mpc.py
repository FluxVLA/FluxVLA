# Copyright 2026 Limx Dynamics
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Algebraic elimination of PR20's q/v/(a*dt)/(j*dt) tracking QP.

Only the QP coordinates change. Initial-state clipping, costs, derivative
bounds, terminal/settle weights, and default OSQP settings follow joint_mpc.py.
Initialization, stitching and execution stay in the original postprocessor.
The bound rows keep the original v, a*dt and j*dt units (no new row scaling).
"""
from __future__ import annotations
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse

from .limits import broadcast_limits

try:
    import osqp
except ImportError:
    osqp = None

_cache = {}
_cache_lock = threading.Lock()


def _template(T, dt, tracking_weight, reg_weight, terminal_weight,
              settle_weight):
    L = T + 2
    d1 = sparse.diags([-np.ones(T), np.ones(T)], [0, 1],
                      shape=(T, L),
                      format='csc')
    d2 = sparse.diags(
        [np.ones(T), -2 * np.ones(T), np.ones(T)], [0, 1, 2],
        shape=(T, L),
        format='csc')
    d3 = sparse.diags([
        -np.ones(T - 1), 3 * np.ones(T - 1), -3 * np.ones(T - 1),
        np.ones(T - 1)
    ], [0, 1, 2, 3],
                      shape=(T - 1, L),
                      format='csc')
    diagonal = np.zeros(L)
    diagonal[:T] = tracking_weight + reg_weight
    if terminal_weight > 0:
        diagonal[T - 1] += terminal_weight
    P = sparse.diags(diagonal) + reg_weight * (
        d1.T @ d1 / dt**2 + d2.T @ d2 / dt**2 + d3.T @ d3 / dt**4)
    if settle_weight > 0:
        last_velocity = d1[-1:] / dt
        P += settle_weight * (last_velocity.T @ last_velocity)
    initial = sparse.csc_matrix(([1.], ([0], [0])), shape=(1, L))
    A = sparse.vstack([d1 / dt, d2 / dt, d3 / dt**2, initial], format='csc')
    return sparse.triu(P, format='csc'), A, d1, d2


def joint_mpc(targets,
              dt,
              init_position=None,
              init_velocity=None,
              init_acceleration=None,
              max_velocity=5.,
              max_acceleration=20.,
              max_jerk=20.,
              tracking_weight=3.,
              reg_weight=1e-4,
              terminal_weight=0.,
              settle_weight=0.,
              parallel=True,
              solver_settings=None,
              require_converged=False):
    if osqp is None:
        raise ImportError('osqp is required. Install with: pip install osqp')
    targets = np.asarray(targets, dtype=float)
    T, D = targets.shape
    q0 = np.asarray(
        targets[0] if init_position is None else init_position, dtype=float)
    v0 = None if init_velocity is None else np.asarray(
        init_velocity, dtype=float)
    a0 = None if init_acceleration is None else np.asarray(
        init_acceleration, dtype=float)
    limits = [
        broadcast_limits(value, D)
        for value in (max_velocity, max_acceleration, max_jerk)
    ]
    settings = dict(
        verbose=False, max_iter=2000, polishing=False, eps_abs=1e-2)
    settings.update(solver_settings or {})
    key = (T, dt, tracking_weight, reg_weight, terminal_weight, settle_weight,
           tuple(sorted(settings.items())))
    with _cache_lock:
        if key not in _cache:
            P, A, d1, d2 = _template(T, dt, tracking_weight, reg_weight,
                                     terminal_weight, settle_weight)
            _cache[key] = dict(P=P, A=A, d1=d1, d2=d2, entries=[])
        cache = _cache[key]
        while len(cache['entries']) < D:
            cache['entries'].append(dict(lock=threading.Lock(), solver=None))

    def solve(d):
        vl, al, jl = [values[d] for values in limits]
        initial_v = None if v0 is None else float(v0[d])
        initial_a = None if a0 is None else float(a0[d])
        # Preserve the original clipping policy verbatim, not independent
        # velocity/acceleration clipping or a measured-state replacement.
        if initial_a is not None:
            room = vl - abs(initial_v) if initial_v is not None else vl
            limit_a = min(al, np.sqrt(2. * jl * room))
            initial_a = float(np.clip(initial_a, -limit_a, limit_a))
        if initial_v is not None:
            brake = initial_a**2 / (2. * jl) if initial_a is not None else 0.
            initial_v = float(np.clip(initial_v, -(vl - brake), vl - brake))
        lower = np.r_[np.full(T, -vl),
                      np.full(T, -al * dt),
                      np.full(T - 1, -jl * dt), q0[d]]
        upper = -lower.copy()
        upper[-1] = q0[d]
        if initial_v is not None:
            lower[0] = upper[0] = initial_v
        if initial_a is not None:
            lower[T] = upper[T] = initial_a * dt
        cost = np.zeros(T + 2)
        cost[:T] = -(tracking_weight + reg_weight) * targets[:, d]
        if terminal_weight > 0:
            cost[T - 1] -= terminal_weight * targets[-1, d]
        guess = np.r_[targets[:, d], targets[-1, d], targets[-1, d]]
        guess[0] = q0[d]
        if initial_v is not None:
            guess[1] = q0[d] + dt * initial_v
        if initial_v is not None and initial_a is not None:
            guess[2] = q0[d] + 2 * dt * initial_v + dt**2 * initial_a
        entry = cache['entries'][d]
        with entry['lock']:
            if entry['solver'] is None:
                prob = osqp.OSQP()
                prob.setup(
                    P=cache['P'],
                    q=cost,
                    A=cache['A'],
                    l=lower,
                    u=upper,
                    **settings)
                entry['solver'] = prob
            else:
                prob = entry['solver']
                prob.update(q=cost, l=lower, u=upper)
            prob.warm_start(x=guess, y=np.zeros(cache['A'].shape[0]))
            result = prob.solve()
            solution = None if result.x is None else result.x.copy()
        if require_converged and (result.info.status != 'solved'
                                  or result.x is None
                                  or not np.isfinite(result.x).all()):
            raise RuntimeError(
                'Condensed joint MPC did not converge for DOF %d: %s' %
                (d, result.info.status))
        if result.info.status not in ('solved', 'solved inaccurate'):
            print('[OSQP] suboptimal solution: %s (iter=%d), '
                  'using best-effort result' %
                  (result.info.status, result.info.iter))
        p = solution
        q = p[:T]
        if np.any(np.abs(q) > 1e6):
            return targets[:, d].copy(), np.zeros(T), np.zeros(T)
        return q, np.asarray(cache['d1'] @ p) / dt, np.asarray(
            cache['d2'] @ p) / dt**2

    if parallel and D > 1:
        with ThreadPoolExecutor(max_workers=min(D, 12)) as executor:
            result = list(executor.map(solve, range(D)))
    else:
        result = [solve(d) for d in range(D)]
    if D == 0:
        return tuple(np.zeros((T, 0)) for _ in range(3))
    return tuple(
        np.stack([item[i] for item in result], axis=1) for i in range(3))
