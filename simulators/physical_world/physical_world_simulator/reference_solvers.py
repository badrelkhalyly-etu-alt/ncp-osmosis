"""Baseline numerical predictors (B13), deliberately DISTINCT from the ground truth.

Ground truth: LSODA, rtol 1e-8, true (possibly drifting) parameters, true disturbances.
Reference solver: fixed-step explicit RK4 (or Euler) using the controller's *nominal*
parameter estimates and *assumed* (nominal) disturbances.  When it is run with true
parameters and true disturbances it becomes an oracle and must be labelled as such.
"""
from __future__ import annotations

import numpy as np


def rk4_rollout(env_cls, x0: np.ndarray, u: dict, horizon: float, h: float, params: dict,
                disturbance=None, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Predict states over [t0, t0+horizon] with fixed step h and frozen inputs u."""
    env = env_cls.__new__(env_cls)  # no ground-truth state, stateless use of rhs()
    env.p = params
    n = int(round(horizon / h))
    xs = np.empty((n + 1, len(x0)))
    ts = t0 + h * np.arange(n + 1)
    x = np.array(x0, dtype=float)
    xs[0] = x
    dist = disturbance or (lambda t: env_cls.default_disturbance(env, t))
    for k in range(n):
        t = ts[k]
        d = dist(t + 0.5 * h)
        k1 = env.rhs(t, x, u, d, params)
        k2 = env.rhs(t + h / 2, x + h / 2 * k1, u, d, params)
        k3 = env.rhs(t + h / 2, x + h / 2 * k2, u, d, params)
        k4 = env.rhs(t + h, x + h * k3, u, d, params)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if hasattr(env_cls, "project"):
            x = env_cls.project(env, x)
        xs[k + 1] = x
    return ts, xs


def euler_rollout(env_cls, x0, u, horizon, h, params, disturbance=None, t0=0.0):
    env = env_cls.__new__(env_cls)
    env.p = params
    n = int(round(horizon / h))
    xs = np.empty((n + 1, len(x0)))
    ts = t0 + h * np.arange(n + 1)
    x = np.array(x0, dtype=float)
    xs[0] = x
    dist = disturbance or (lambda t: env_cls.default_disturbance(env, t))
    for k in range(n):
        x = x + h * env.rhs(ts[k], x, u, dist(ts[k]), params)
        x = env_cls.project(env, x)
        xs[k + 1] = x
    return ts, xs
