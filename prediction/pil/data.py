"""Window tensors for the predictor benchmark, built ONLY from observable + known-metadata
columns (enforced via data_access.assert_no_leakage). Hidden columns are loaded through a
separate, explicitly-flagged path used for labels and for the oracle P11.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from physical_world_simulator import REGISTRY
from physical_world_simulator.data_access import assert_no_leakage, observable_columns
from physical_world_simulator.datasets import SYSTEMS

from .models import MODELS, param_tensors

DT = torch.float64


@dataclass
class WindowSet:
    system: str
    regime: str
    split: str
    traj_ids: list
    win_traj: np.ndarray          # (Nw,) index into traj_ids
    win_row: np.ndarray           # (Nw,) start row
    t0: torch.Tensor              # (Nw,)
    y_hist: torch.Tensor          # (Nw, L, n_obs) forward-filled observed values
    m_hist: torch.Tensor          # (Nw, L, n_obs) masks
    u_hist: torch.Tensor          # (Nw, L, n_in)
    u0: torch.Tensor              # (Nw, n_in) held input
    y_last: torch.Tensor          # (Nw, n_obs) last available measurement (ffill)
    ycf: torch.Tensor             # (Nw, H, n_obs) noisy counterfactual measurement (NaN = missing)
    xcf_obs: torch.Tensor         # (Nw, H, n_obs) true counterfactual of observed vars (LABEL)
    event: np.ndarray             # (Nw,) bool: monitored crosses a threshold within H (LABEL)
    t_cross: np.ndarray           # (Nw,) seconds (inf if none) (LABEL)
    traj_obs: list                # per trajectory dict(t, y, mask, u) - observable only
    hidden: dict | None = None    # oracle-only: x_true at start, p_true at start


def root_dir(profile: str) -> Path:
    import ncp_paths
    return ncp_paths.ROOT / "datasets" / "generated" / profile


def nominal_params(system: str) -> dict:
    cls = REGISTRY[system]
    return cls.default_params(cls.__new__(cls))


def thresholds(system: str) -> dict:
    p = nominal_params(system)
    env = REGISTRY[system]("tmp", params=p)
    return {t.variable: (t.low, t.high) for t in env.thresholds()}


def load_split(profile, system, regime, split, with_hidden=False) -> WindowSet:
    spec = SYSTEMS[system]
    d = root_dir(profile) / system / regime
    tr_all = pd.read_parquet(d / "trajectories.parquet")
    tr_all = tr_all[tr_all.split == split]
    obs_cols = observable_columns(tr_all.columns)
    assert_no_leakage(obs_cols)
    tr = tr_all[obs_cols]
    w = pd.read_parquet(d / "windows.parquet")
    wi = pd.read_parquet(d / "window_index.parquet")
    traj_ids = sorted(tr.trajectory_id.unique())
    w = w[w.trajectory_id.isin(traj_ids)]
    wi = wi[wi.trajectory_id.isin(traj_ids)].set_index("window_id")
    model = MODELS[system]
    obs = list(model.observed)
    inp = list(model.inputs)
    L, H = spec.L, spec.H
    traj_obs = []
    for tid in traj_ids:
        g = tr[tr.trajectory_id == tid].sort_values("simulation_time")
        y = g[[f"y_{v}" for v in obs]].to_numpy(float)
        traj_obs.append({"t": g.simulation_time.to_numpy(float), "y": y,
                         "mask": g[[f"mask_{v}" for v in obs]].to_numpy(float),
                         "u": g[[f"u_{k[2:]}" for k in inp]].to_numpy(float),
                         "noise": g[[f"noise_std_{v}" for v in obs]].to_numpy(float)[0],   # known metadata
                         "yff": pd.DataFrame(y).ffill().bfill().to_numpy(float)})
    w = w.sort_values(["trajectory_id", "row", "k"])
    wids = w.window_id.to_numpy()[::H]
    Nw = len(wids)
    tix = {t: i for i, t in enumerate(traj_ids)}
    win_traj = np.array([tix[t] for t in w.trajectory_id.to_numpy()[::H]])
    win_row = w.row.to_numpy()[::H].astype(int)
    yh = np.empty((Nw, L, len(obs))); mh = np.empty_like(yh); uh = np.empty((Nw, L, len(inp)))
    u0 = np.empty((Nw, len(inp))); yl = np.empty((Nw, len(obs))); t0 = np.empty(Nw)
    for j, (ti, n) in enumerate(zip(win_traj, win_row)):
        to = traj_obs[ti]
        yh[j] = to["yff"][n - L + 1:n + 1]
        mh[j] = to["mask"][n - L + 1:n + 1]
        uh[j] = to["u"][n - L + 1:n + 1]
        u0[j] = to["u"][n]
        yl[j] = to["yff"][n]
        t0[j] = to["t"][n]
    ycf = w[[f"ycf_{v}" for v in obs]].to_numpy(float).reshape(Nw, H, len(obs))
    xcf = w[[f"xcf_{v}" for v in obs]].to_numpy(float).reshape(Nw, H, len(obs))
    ev = (wi.loc[wids, "event_high"].to_numpy() | wi.loc[wids, "event_low"].to_numpy())
    tc = wi.loc[wids, "t_cross"].to_numpy(float)
    hidden = None
    if with_hidden:   # ORACLE / LABEL PATH ONLY
        hidden = {"x0": [], "p0": []}
        xs = [c for c in tr_all if c.startswith("x_")]
        ps = [c for c in tr_all if c.startswith("p_")]
        for ti, n in zip(win_traj, win_row):
            g = tr_all[tr_all.trajectory_id == traj_ids[ti]].sort_values("simulation_time")
            hidden["x0"].append(g[xs].iloc[n].to_dict())
            hidden["p0"].append(g[ps].iloc[n].to_dict())
    T = lambda a: torch.as_tensor(np.array(a), dtype=DT)
    return WindowSet(system, regime, split, traj_ids, win_traj, win_row, T(t0), T(yh), T(mh), T(uh), T(u0), T(yl),
                     T(ycf), T(xcf), ev, tc, traj_obs, hidden)


def run_observer(ws: WindowSet, p: dict) -> torch.Tensor:
    """Direct-injection observer with the given (nominal or calibrated) parameters, run along each
    trajectory using observable data only. Returns the model state at each window start (Nw, n_dyn)."""
    model = MODELS[ws.system]
    spec = SYSTEMS[ws.system]
    obs = list(model.observed)
    out = torch.empty((len(ws.win_row), len(model.dyn)), dtype=DT)
    # batch all trajectories (same length within a system)
    Y = torch.as_tensor(np.stack([t["y"] for t in ws.traj_obs]), dtype=DT)       # (B,N,n_obs)
    U = torch.as_tensor(np.stack([t["u"] for t in ws.traj_obs]), dtype=DT)
    Tm = torch.as_tensor(np.stack([t["t"] for t in ws.traj_obs]), dtype=DT)
    Yff = torch.as_tensor(np.stack([t["yff"] for t in ws.traj_obs]), dtype=DT)
    B, N, _ = Y.shape
    x = initial_state(ws.system, Yff[:, 0], U[:, 0], p)
    inj = [(model.dyn.index(v), obs.index(v)) for v in obs if v in model.dyn]
    states = torch.empty((B, N, len(model.dyn)), dtype=DT)
    for n in range(N):
        if n > 0:
            x = model.rk4(x, U[:, n - 1], Tm[:, n - 1], spec.Tr, p, n_sub=model.n_sub)
        yn = Y[:, n]
        for di, oi in inj:
            ok = ~torch.isnan(yn[:, oi])
            x = x.clone()
            x[ok, di] = yn[ok, oi]
        states[:, n] = x
    for j, (ti, n) in enumerate(zip(ws.win_traj, ws.win_row)):
        out[j] = states[ti, n]
    return out


def initial_state(system, y0, u0, p):
    if system == "water_tank":
        return torch.stack([y0[:, 0], u0[:, 0], u0[:, 1]], 1)
    if system == "dc_motor":
        return y0[:, 2:3]
    if system == "hvac":
        return torch.stack([y0[:, 0], y0[:, 0], y0[:, 1], torch.zeros_like(y0[:, 0])], 1)
    if system == "thermal_process":
        return torch.stack([y0[:, 0], y0[:, 1], u0[:, 0] * p["Q_max"]], 1)
    raise KeyError(system)


def rollout(system, x0, u0, t0, p, H, d_fn=None):
    """Hold-input model rollout; returns observed outputs (Nw, H, n_obs) on the logging grid."""
    model = MODELS[system]
    Tr = SYSTEMS[system].Tr
    outs = []
    x, t = x0, t0
    for _ in range(H):
        x = model.rk4(x, u0, t, Tr, p, n_sub=model.n_sub, d_fn=d_fn)
        t = t + Tr
        d = (d_fn or model.d_nom)(t, p)
        o = model.outputs(x, u0, d, p)
        outs.append(torch.stack([o[v] for v in model.observed], -1))
    return torch.stack(outs, 1)


def uncertain_params(system):
    return list(SYSTEMS[system].uncertain)


def params_learnable(regime):
    return regime in ("B", "D")
