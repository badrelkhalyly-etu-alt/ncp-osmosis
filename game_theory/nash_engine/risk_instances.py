"""Random synthetic instances for the risk-aware placement evaluation risk-aware game (EXPLORATORY; not representative workloads).

Tiers: n_ve fast, small Virtual-Edge nodes + one large Virtual-Fog node + each agent's own Physical Edge.
Critical agents (prob q_crit): high frozen pressure, tight deadline, finite conservative crossing time.
Admissibility (pioP v2 semantics): a NEW non-PE placement needs T_lo > T_mig + T_guard; staying is allowed;
PE always admissible. The reference placement is a risk-agnostic previous-epoch placement.
"""
from __future__ import annotations

import numpy as np

from .risk_game import RiskInstance


def random_instance(rng: np.random.Generator, N: int = 6, n_ve: int = 2, q_crit: float = 0.35,
                    ve_slots: float = 2.0, coeffs: dict | None = None, T_guard: float = 1.0) -> RiskInstance:
    K = n_ve + 1
    crit = rng.random(N) < q_crit
    pi = np.where(crit, rng.uniform(0.6, 1.0, N), rng.uniform(0.05, 0.4, N))
    D = np.where(crit, rng.uniform(0.6, 1.5, N), rng.uniform(1.5, 4.0, N))
    d = np.c_[rng.uniform(0.5, 1.5, N), rng.uniform(0.5, 2.0, N), rng.uniform(0.2, 1.0, N)]
    L_pe = D * rng.uniform(0.6, 0.95, N)
    net = np.c_[rng.uniform(0.01, 0.05, (N, n_ve)), rng.uniform(0.15, 0.4, (N, 1))]
    b = np.r_[np.full(n_ve, 0.08), 0.12]
    m = np.r_[np.full(n_ve, 0.05), 0.005]
    C = np.r_[np.tile([ve_slots * 1.0, ve_slots * 1.25, ve_slots * 0.6], (n_ve, 1)), [[N * 1.2, N * 2.0, N * 1.0]]]
    E = np.c_[rng.uniform(0.3, 0.6, N), rng.uniform(0.2, 0.5, (N, n_ve)), rng.uniform(0.1, 0.3, N)]
    S = np.c_[np.full(N, 0.3), np.full((N, n_ve), 0.1), np.full(N, 0.4)]
    T_mig = np.c_[np.full(N, 0.5), np.full((N, n_ve), 3.0), np.full(N, 10.0)]
    T_lo = np.where(crit, rng.uniform(5.0, 40.0, N), np.inf)
    # risk-agnostic previous placement (sequential random fill)
    ref = np.zeros(N, int)
    load = np.zeros((K, 3))
    for i in rng.permutation(N):
        s = int(rng.integers(0, K + 1))
        if s > 0 and np.all(load[s - 1] + d[i] <= C[s - 1]):
            ref[i] = s; load[s - 1] += d[i]
    adm = np.ones((N, K + 1), bool)
    new_ok = T_lo[:, None] > T_mig + T_guard
    adm[:, 1:] = new_ok[:, 1:] | (ref[:, None] == np.arange(1, K + 1)[None, :])
    kw = dict(lam=0.3, mu=0.5, nu=0.2, eta=0.05)
    kw.update(coeffs or {})
    return RiskInstance(pi=pi, D=D, d=d, L_pe=L_pe, net=net, b=b, m=m, C=C, E=E, S=S, T_mig=T_mig, ref=ref,
                        T_lo=T_lo, T_guard=T_guard, adm_ext=adm, **kw)
