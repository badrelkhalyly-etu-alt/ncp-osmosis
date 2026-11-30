"""risk-aware placement evaluation / R3: predictive resource reservation (headroom) aggregated by consensus. OPTIONAL extension.

Each agent i holds a forecast p_i of needing fast-tier capacity in the NEXT epoch (becoming urgent while
not already on the fast tier) and its demand vector d_i. Local contributions (zero if i already holds
fast-tier capacity: that demand is already in the ledger => no double counting):
    x_i = p_i d_i,   v_i = p_i (1 - p_i) d_i^2,   s_i = sqrt(v_i)
Average consensus gives every agent/Resource Agent the means; with N known from the membership service
    mean demand   M  = N * mean(x)
    variance      V  = N * mean(v) + rho * ((N * mean(s))^2 - N * mean(v))     (pairwise correlation rho >= 0)
    total headroom H = min(h_max * C_F, M + z * sqrt(V))   per resource, C_F = total fast-tier capacity
split over fast nodes in proportion to their capacity (node-specific), and further limited per node so that
reservation never evicts current non-eligible holders (it fills as capacity frees: no preemption by R3).
Headroom is a lease for ONE epoch (time-limited, recomputed and therefore released every epoch), usable only
by eligible (urgent) agents through the authoritative ledgers (VectorLedger.headroom / RiskInstance.Hd).
Independence (rho = 0) is an assumption; rho is a configured, conservative correlation allowance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class R3Config:
    z: float = 1.0               # safety factor on the predicted standard deviation
    rho: float = 0.0             # assumed pairwise correlation of urgency events
    h_max: float = 0.5           # max fraction of fast capacity that may be reserved
    rounds: int = 10             # consensus rounds per epoch

    def __post_init__(self):
        if self.z < 0 or not (0 <= self.rho <= 1) or not (0 <= self.h_max <= 1) or self.rounds < 0:
            raise ValueError("invalid R3 configuration")


def local_contributions(p: np.ndarray, d: np.ndarray, on_fast: np.ndarray):
    p = np.clip(np.asarray(p, float), 0, 1) * (~np.asarray(on_fast, bool))
    x = p[:, None] * d
    v = (p * (1 - p))[:, None] * d ** 2
    return x, v, np.sqrt(v)


def aggregate_exact(x, v, s, rho: float):
    M = x.sum(0)
    V = v.sum(0) + rho * (s.sum(0) ** 2 - v.sum(0))
    return M, np.maximum(V, 0)


def aggregate_from_means(xm, vm, sm, N: int, rho: float):
    M = N * xm
    V = N * vm + rho * ((N * sm) ** 2 - N * vm)
    return M, np.maximum(V, 0)


def headroom(M, V, C_fast: np.ndarray, load_nonelig: np.ndarray, cfg: R3Config) -> np.ndarray:
    """C_fast: (F, R) capacities of fast nodes; load_nonelig: (F, R) current non-eligible load.
    Returns (F, R) node-specific headroom, 0 <= H_k <= min(h_max C_k, C_k - load_nonelig_k)."""
    CF = C_fast.sum(0)
    Htot = np.minimum(cfg.h_max * CF, M + cfg.z * np.sqrt(V))
    share = C_fast[:, :1] / C_fast[:, :1].sum()
    H = share * Htot[None, :]
    H = np.minimum(H, cfg.h_max * C_fast)
    H = np.minimum(H, np.maximum(C_fast - load_nonelig, 0))
    return np.maximum(H, 0)
