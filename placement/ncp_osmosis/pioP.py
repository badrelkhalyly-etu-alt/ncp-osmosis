"""Physics-Informed Osmotic Pressure (PIOP), deadlines and admissible sets (formal_model.pdf S3-S5).

Predictor-agnostic: consumes only the predictor's central interval [lo, hi] (and mean) of the
monitored variable over the horizon. Hard constraints (admissibility) and soft costs (PIOP)
are kept separate: a low PIOP never makes a tier admissible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PIOPConfig:
    alpha: float = 0.4    # risk
    beta: float = 0.2     # uncertainty
    gamma: float = 0.2    # QoS urgency
    delta: float = 0.2    # workload
    kappa: float = 0.5    # deadline fraction of conservative time-to-threshold
    combine: str = "additive"     # or "noisy_or"

    def __post_init__(self):
        w = (self.alpha, self.beta, self.gamma, self.delta)
        if min(w) < 0 or abs(sum(w) - 1) > 1e-9:
            raise ValueError("PIOP weights must be non-negative and sum to 1")


@dataclass(frozen=True)
class SystemRisk:
    Tr: float             # logging period [s]
    H: int                # horizon steps
    low: float | None
    high: float | None
    band: float           # reference safe-band width for U normalisation [unit of monitored var]
    D_ctl: float          # nominal control deadline [s]
    T_guard: float        # guard time [s]


SYSTEM_RISK = {
    "water_tank": SystemRisk(2.0, 60, 0.05, 1.90, 1.85, D_ctl=4.0, T_guard=4.0),
    "dc_motor": SystemRisk(1.0, 60, None, 393.15, 95.0, D_ctl=2.0, T_guard=2.0),
    "hvac": SystemRisk(300.0, 24, 288.15, 303.15, 15.0, D_ctl=600.0, T_guard=600.0),
    "thermal_process": SystemRisk(10.0, 60, 278.15, 368.15, 90.0, D_ctl=20.0, T_guard=20.0),
}


def time_to_threshold(lo, hi, sr: SystemRisk):
    """Conservative first-crossing time from interval bounds; lo, hi: (N, H). inf if none."""
    N, H = hi.shape
    t = np.full(N, np.inf)
    k = np.arange(1, H + 1) * sr.Tr
    if sr.high is not None:
        c = hi >= sr.high
        t = np.minimum(t, np.where(c.any(1), k[c.argmax(1)], np.inf))
    if sr.low is not None:
        c = lo <= sr.low
        t = np.minimum(t, np.where(c.any(1), k[c.argmax(1)], np.inf))
    return t


def components(lo, hi, sr: SystemRisk, latency_obs, workload, kappa: float = 0.5):
    """kappa = deadline fraction (formal_model S3). physical prediction benchmark v1 used the literal 0.5 (= PIOPConfig default)."""
    T = time_to_threshold(lo, hi, sr)
    Hs = sr.H * sr.Tr
    R = np.where(np.isfinite(T), 1 - np.exp(-Hs / np.maximum(T, 1e-9)), 0.0)
    U = np.clip((hi[:, -1] - lo[:, -1]) / sr.band, 0, 1)
    D = np.minimum(sr.D_ctl, kappa * (T - sr.T_guard))
    Q = np.where(D > 0, np.clip(latency_obs / np.maximum(D, 1e-9), 0, 1), 1.0)
    W = np.clip(workload, 0, 1)
    return {"T_lo": T, "R": R, "U": U, "Q": Q, "W": W, "D": D, "emergency": D <= 0}


def pressure(c, cfg: PIOPConfig):
    parts = np.stack([c["R"], c["U"], c["Q"], c["W"]])
    w = np.array([cfg.alpha, cfg.beta, cfg.gamma, cfg.delta])[:, None]
    if cfg.combine == "additive":
        return (w * parts).sum(0)
    if cfg.combine == "noisy_or":
        return 1 - np.prod((1 - parts) ** w, axis=0)
    raise ValueError(cfg.combine)


def admissible_v1(c, tier_latency: dict, tier_migration: dict, current: np.ndarray | None = None):
    """physical prediction benchmark v1 rule, FROZEN for reproducibility of results/prediction_benchmark/full/decision_benchmark.json.
    DIVERGES from formal_model S5 (audit risk-aware placement evaluation, item A-1): the migration guard omits T_guard.
    Do not use for new experiments; use admissible()."""
    N = len(c["D"])
    out = {"PE": np.ones(N, bool)}
    for tier, L in tier_latency.items():
        ok = (c["D"] >= L) & ~c["emergency"]
        mig_ok = c["T_lo"] > tier_migration[tier]
        if current is not None:
            mig_ok = mig_ok | (current == tier)
        out[tier] = ok & mig_ok
    return out


def age_components(c, sr: SystemRisk, age: float, kappa: float = 0.5):
    """Re-express components for a forecast issued `age` seconds ago: crossing times are measured
    from the issue time, so the remaining conservative time is T_lo - age; D and the emergency flag
    are recomputed (formal_model S5, )."""
    if age < 0:
        raise ValueError("forecast age must be >= 0")
    out = dict(c)
    T = c["T_lo"] - age
    out["T_lo"] = T
    out["D"] = np.minimum(sr.D_ctl, kappa * (T - sr.T_guard))
    out["emergency"] = out["D"] <= 0
    return out


def admissible(c, sr: SystemRisk, tier_latency: dict, tier_migration: dict,
               current: np.ndarray | None = None, age: float = 0.0, max_age: float = np.inf,
               kappa: float = 0.5):
    """Hard admissibility (formal_model S5 condition 2, ), per tier:
      PE  : always admissible (Lemma L1 / assumption A1).
      tier: requires  fresh forecast (age <= max_age)            [stale => fail-safe: PE only]
                and   not emergency  (D_i > 0 on the age-corrected forecast)
                and   worst-case loop latency L_tier <= D_i
                and   (staying on the tier  OR  T_lo - age > T_mig,tier + T_guard)   [strict]
    A low pressure never makes a tier admissible (hard/soft separation)."""
    c = age_components(c, sr, age, kappa) if age > 0 else c
    N = len(c["D"])
    out = {"PE": np.ones(N, bool)}
    fresh = age <= max_age
    for tier, L in tier_latency.items():
        ok = (c["D"] >= L) & ~c["emergency"] & fresh
        mig_ok = c["T_lo"] > tier_migration[tier] + sr.T_guard
        if current is not None:
            mig_ok = mig_ok | (np.asarray(current) == tier)
        out[tier] = ok & mig_ok
    return out
