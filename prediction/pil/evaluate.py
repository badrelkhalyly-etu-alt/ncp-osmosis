"""Common split-conformal uncertainty layer and physical prediction benchmark metrics.

Conformal: for every predictor, horizon step k and observed variable v, on the CALIBRATION split
    score = |y_cf - mu| / s      (s = predictor's own scale, or 1)
    q_alpha = finite-sample (1-alpha) quantile; interval = mu +- q_alpha * s.
Coverage is reported w.r.t. the noisy observable target y_cf (what calibration guarantees,
marginally, under exchangeability) and w.r.t. the noise-free truth x_cf (informative only).
Exchangeability does NOT hold for the OOD split; OOD coverage is an empirical stress result.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import psutil
import torch

from physical_world_simulator.datasets import SYSTEMS

from .data import thresholds
from .models import MODELS

ALPHAS = (0.5, 0.2, 0.1, 0.05)
MAIN_ALPHA = 0.1


def conformal_quantiles(mu, sd, y, alphas=ALPHAS):
    s = torch.ones_like(mu) if sd is None else sd
    score = (y - mu).abs() / s
    q = {}
    for a in alphas:
        qa = torch.empty(mu.shape[1:])
        for k in range(mu.shape[1]):
            for v in range(mu.shape[2]):
                sc = score[:, k, v]
                sc = sc[~torch.isnan(sc)]
                n = len(sc)
                level = min(math.ceil((n + 1) * (1 - a)) / max(n, 1), 1.0)
                qa[k, v] = torch.quantile(sc, level) if n else float("inf")
        q[a] = qa
    return q


def intervals(mu, sd, q):
    s = torch.ones_like(mu) if sd is None else sd
    return {a: (mu - qa * s, mu + qa * s) for a, qa in q.items()}


def _traj_mean(values, win_traj):
    """Average a per-window metric within each trajectory (trajectory = experimental unit)."""
    out = []
    for t in np.unique(win_traj):
        v = values[win_traj == t]
        v = v[~np.isnan(v)]
        if len(v):
            out.append(float(v.mean()))
    return np.array(out)


def bootstrap_ci(x, n=2000, seed=0):
    if len(x) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x))).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def evaluate(ws, mu, sd, q, latency):
    system = ws.system
    model = MODELS[system]
    obs = list(model.observed)
    mon = REGISTRY_MON[system]
    vi = obs.index(mon)
    Tr = SYSTEMS[system].Tr
    res = {"n_windows": int(len(mu)), "n_trajectories": int(len(np.unique(ws.win_traj)))}
    err_true = (mu - ws.xcf_obs).numpy()
    err_obs = (mu - ws.ycf).numpy()
    for j, v in enumerate(obs):
        e = err_true[:, :, j]
        w_rmse = np.sqrt(np.nanmean(e ** 2, axis=1))
        w_mae = np.nanmean(np.abs(e), axis=1)
        tr_rmse = _traj_mean(w_rmse, ws.win_traj)
        res[f"rmse_{v}"] = float(np.sqrt(np.nanmean(e ** 2)))
        res[f"rmse_{v}_traj_mean"] = float(tr_rmse.mean())
        res[f"rmse_{v}_traj_ci95"] = bootstrap_ci(tr_rmse)
        res[f"rmse_{v}_per_traj"] = tr_rmse.tolist()      # experimental unit = trajectory (paired tests)
        res[f"mae_{v}"] = float(np.nanmean(np.abs(e)))
        res[f"mae_{v}_traj_mean"] = float(_traj_mean(w_mae, ws.win_traj).mean())
        res[f"rmse_{v}_vs_noisy_obs"] = float(np.sqrt(np.nanmean(err_obs[:, :, j] ** 2)))
        res[f"rmse_{v}_by_horizon"] = np.sqrt(np.nanmean(e ** 2, axis=0)).tolist()
    # coverage & calibration
    iv = intervals(mu, sd, q)
    cov_obs, cov_true = {}, {}
    for a, (lo, hi) in iv.items():
        y = ws.ycf[:, :, vi]
        m = ~torch.isnan(y)
        cov_obs[a] = float(((y >= lo[:, :, vi]) & (y <= hi[:, :, vi]))[m].double().mean())
        xt = ws.xcf_obs[:, :, vi]
        cov_true[a] = float(((xt >= lo[:, :, vi]) & (xt <= hi[:, :, vi])).double().mean())
    res["coverage_obs"] = {str(a): c for a, c in cov_obs.items()}
    res["coverage_true"] = {str(a): c for a, c in cov_true.items()}
    res["calibration_error_obs"] = float(np.mean([abs(cov_obs[a] - (1 - a)) for a in ALPHAS]))
    lo, hi = iv[MAIN_ALPHA]
    res["interval_width_mean"] = float((hi - lo)[:, :, vi].mean())
    # critical events on the monitored variable (counterfactual crossing within horizon)
    t_lo, t_hi = thresholds(system)[mon]
    up = hi[:, :, vi]; dn = lo[:, :, vi]; mm = mu[:, :, vi]
    flag_c = torch.zeros(len(mu), dtype=torch.bool); flag_m = torch.zeros_like(flag_c)
    t_pred = torch.full((len(mu),), float("inf"))
    if t_hi is not None:
        cross = up >= t_hi
        flag_c |= cross.any(1); flag_m |= (mm >= t_hi).any(1)
        first = torch.where(cross.any(1), cross.double().argmax(1).double() + 1, torch.full_like(t_pred, float("inf")))
        t_pred = torch.minimum(t_pred, first * Tr)
    if t_lo is not None:
        cross = dn <= t_lo
        flag_c |= cross.any(1); flag_m |= (mm <= t_lo).any(1)
        first = torch.where(cross.any(1), cross.double().argmax(1).double() + 1, torch.full_like(t_pred, float("inf")))
        t_pred = torch.minimum(t_pred, first * Tr)
    ev = torch.as_tensor(ws.event)
    for tag, fl in (("conservative", flag_c), ("mean", flag_m)):
        tp = int((fl & ev).sum()); fp = int((fl & ~ev).sum()); fn = int((~fl & ev).sum()); tn = int((~fl & ~ev).sum())
        res[f"event_{tag}"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                               "precision": tp / (tp + fp) if tp + fp else float("nan"),
                               "recall": tp / (tp + fn) if tp + fn else float("nan"),
                               "false_alarm_rate": fp / (fp + tn) if fp + tn else float("nan")}
    det = (flag_c & ev).numpy()
    lead = ws.t_cross[det] - t_pred.numpy()[det]
    res["early_warning_margin_s"] = {"mean": float(np.mean(lead)) if len(lead) else float("nan"),
                                     "median": float(np.median(lead)) if len(lead) else float("nan"),
                                     "frac_late": float(np.mean(lead < 0)) if len(lead) else float("nan")}
    res.update(latency)
    return res


REGISTRY_MON = {"water_tank": "h", "dc_motor": "T_w", "hvac": "T_in", "thermal_process": "T"}


def measure_latency(pred, ws, n_rep=10):
    """CPU inference latency: batched (per window, amortised) and single-window (batch of 1).
    For predictors with trajectory-level state estimation (observer/EKF), the measured time
    includes re-running the estimator over the provided history (an upper bound on the
    incremental on-line cost)."""
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    t = time.perf_counter()
    pred.predict(ws)
    batched = (time.perf_counter() - t) / len(ws.win_row)
    rss1 = proc.memory_info().rss
    param_bytes = 8 * int(pred.n_params)
    return {"latency_batched_ms_per_window": 1e3 * batched, "rss_delta_mb_predict": (rss1 - rss0) / 2 ** 20,
            "model_size_bytes": param_bytes, "n_params": int(pred.n_params),
            "train_seconds": float(pred.train_seconds)}
