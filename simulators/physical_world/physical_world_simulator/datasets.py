"""physical simulation and dataset validation - reproducible synthetic cyber-physical dataset generator.

Two tables per (system, regime):

* trajectories : one row per logging instant (closed-loop operation under the Physical
  Edge application controller + local safety filter, randomized setpoints, disturbance
  events, faults, parameter regimes).
* windows      : forecasting task. For window start n, the HOLD-INPUT COUNTERFACTUAL
  x_cf(t_n + k*Tr), k = 1..H: the true plant (true parameters at t_n, replayed true
  disturbances) integrated by the ground-truth integrator with the effective input u(t_n)
  frozen. Targets are counterfactual because closed-loop future inputs depend on future
  states (giving them to predictors would leak the future). It is also the quantity the
  risk model needs: time-to-threshold if actuation stays frozen (e.g. stale remote command).
  Training labels are NOISY synthetic measurements y_cf (same sensor model); evaluation uses
  both y_cf and the noise-free x_cf.

Column access classes (data_dictionary): observable | known_metadata | hidden_state |
hidden_parameter | hidden_disturbance | label.  Deployed predictors may only read
observable + known_metadata columns (enforced by `observable_columns`).
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .core import SIMULATOR_VERSION, ScenarioEvent
from .environments import REGISTRY

REGIMES = {
    "A": "known equations and parameters (true = nominal)",
    "B": "known equations, uncertain parameters (true ~ nominal x U[1-r, 1+r])",
    "C": "true = nominal, sparse + noisy + missing + delayed observations",
    "D": "uncertain parameters + slow parameter drift + unmodeled OU disturbance",
}
DATASET_GENERATOR_VERSION = "dsgen-0.2.1"   # 0.2.1: hardware thermal protection (motor, process)
SPLITS_FULL = {"train": 16, "val": 4, "calib": 4, "test_id": 6, "test_ood": 6}
SPLITS_SMOKE = {"train": 2, "val": 1, "calib": 1, "test_id": 1, "test_ood": 1}


@dataclass
class SystemSpec:
    kind: str
    Tc: float                      # control period [s]
    Tr: float                      # logging period [s]
    duration: float                # trajectory length [s]
    H: int                         # forecast horizon [logging steps]
    stride: int                    # window stride [logging steps]
    L: int                         # history length available to predictors [logging steps]
    observed: dict                 # var -> (noise_std, range_min, range_max)
    uncertain: tuple               # parameter names subject to uncertainty
    setpoint: tuple                # (controller attribute, low, high, ood_low, ood_high)
    sp_interval: tuple             # (min, max) seconds between setpoint changes
    unmodeled: tuple               # (disturbance key, ou theta, ou sigma)
    drift: dict = field(default_factory=dict)   # param -> relative end-of-trajectory change


SYSTEMS = {
    "water_tank": SystemSpec(
        "water_tank", Tc=1.0, Tr=2.0, duration=1800.0, H=60, stride=5, L=10,
        observed={"h": (0.005, 0.0, 2.5)}, uncertain=("A", "Cd", "q_max", "tau_p"),
        setpoint=("h_ref", 0.4, 1.7, 0.2, 1.85), sp_interval=(120, 400),
        unmodeled=("q_d", 0.02, 0.0012), drift={"eta_p": -0.30, "c_leak": 4.0e-4}),
    "dc_motor": SystemSpec(
        "dc_motor", Tc=0.05, Tr=1.0, duration=600.0, H=60, stride=5, L=10,
        observed={"i": (0.05, -20.0, 20.0), "w": (1.0, -100.0, 700.0), "T_w": (0.3, 273.15, 473.15)},
        uncertain=("R0", "Ke", "Rth", "Cth", "b"),
        setpoint=("w_ref", 150.0, 420.0, 80.0, 470.0), sp_interval=(40, 120),
        unmodeled=("tau_L", 0.05, 0.03), drift={"Rth": 0.5, "b": 2.0}),
    "hvac": SystemSpec(
        "hvac", Tc=60.0, Tr=300.0, duration=2 * 86400.0, H=24, stride=3, L=12,
        observed={"T_in": (0.1, 263.15, 323.15), "W": (3e-4, 0.0, 0.03)},
        uncertain=("C_in", "C_w", "R_iw", "R_wo", "R_win", "COP0"),
        setpoint=("T_ref", 293.15, 299.15, 290.15, 301.15), sp_interval=(3 * 3600, 10 * 3600),
        unmodeled=("Q_sol", 2e-4, 400.0), drift={"COP0": -0.35}),
    "thermal_process": SystemSpec(
        "thermal_process", Tc=5.0, Tr=10.0, duration=3 * 3600.0, H=60, stride=5, L=10,
        observed={"T": (0.2, 273.15, 423.15), "T_j": (0.2, 273.15, 423.15)},
        uncertain=("m_cp", "UA", "h_a", "Q_max"),
        setpoint=("T_ref", 318.15, 361.15, 308.15, 366.15), sp_interval=(900, 2400),
        unmodeled=("Q_d", 1e-3, 1500.0), drift={"UA": -0.40}),
}


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "little")


def regime_config(regime: str, ood: bool) -> dict:
    cfg = {"param_rel": 0.0, "param_band": None, "noise_mult": 1.0, "p_missing": 0.0, "sparse_every": 1,
           "delay": 0, "drift_mult": 0.0, "unmodeled_mult": 0.0, "dist_mult": 1.0, "ood_setpoints": False}
    if regime == "B":
        cfg.update(param_rel=0.2)
    if regime == "C":
        cfg.update(noise_mult=3.0, p_missing=0.2, sparse_every=3, delay=1)
    if regime == "D":
        cfg.update(param_rel=0.2, drift_mult=1.0, unmodeled_mult=1.0)
    if ood:
        if regime == "A":
            cfg.update(dist_mult=2.0, ood_setpoints=True)
        elif regime == "B":
            cfg.update(param_band=(0.2, 0.4))
        elif regime == "C":
            cfg.update(noise_mult=5.0, p_missing=0.4)
        elif regime == "D":
            cfg.update(drift_mult=2.0, unmodeled_mult=2.0)
    return cfg


def _sample_params(spec, p_nom, cfg, rng):
    p = dict(p_nom)
    rel = {}
    for name in spec.uncertain:
        if cfg["param_band"] is not None:
            lo, hi = cfg["param_band"]
            r = rng.uniform(lo, hi) * rng.choice([-1, 1])
        else:
            r = rng.uniform(-cfg["param_rel"], cfg["param_rel"]) if cfg["param_rel"] else 0.0
        p[name] = p_nom[name] * (1 + r)
        rel[name] = r
    if spec.kind == "dc_motor":   # the motor constant is shared physically: Kt == Ke (SI)
        p["Kt"] = p["Ke"]
    return p, rel


def _disturbance_events(spec, rng, cfg, duration):
    """Discrete disturbance/fault events (physically plausible, randomized)."""
    m = cfg["dist_mult"]
    ev = []
    n = rng.integers(2, 5)
    for _ in range(n):
        t = rng.uniform(0.15, 0.85) * duration
        span = rng.uniform(0.08, 0.3) * duration
        if spec.kind == "water_tank":
            v = m * rng.uniform(0.002, 0.006)
            ev += [ScenarioEvent(t, "disturbance", "q_d", v), ScenarioEvent(t + span, "disturbance", "q_d", 0.0)]
        elif spec.kind == "dc_motor":
            v = min(m * rng.uniform(0.25, 0.50), 0.7)
            ev += [ScenarioEvent(t, "disturbance", "tau_L", v), ScenarioEvent(t + span, "disturbance", "tau_L", 0.10)]
        elif spec.kind == "hvac":
            v = 303.15 + m * rng.uniform(3.0, 8.0)
            ev += [ScenarioEvent(t, "disturbance", "T_out", v), ScenarioEvent(t + span, "disturbance", "T_out", None)]
        elif spec.kind == "thermal_process":
            v = m * rng.uniform(8e3, 2.5e4)
            ev += [ScenarioEvent(t, "disturbance", "Q_d", v), ScenarioEvent(t + span, "disturbance", "Q_d", 0.0)]
    if rng.random() < 0.35:  # actuator fault: partial loss of actuation
        act = {"water_tank": "u_valve", "dc_motor": "u_v", "hvac": "u_cool", "thermal_process": "u_c"}[spec.kind]
        t = rng.uniform(0.3, 0.8) * duration
        ev.append(ScenarioEvent(t, "actuator_fault", act, float(rng.uniform(0.3, 0.7))))
    return ev


def _drift_events(spec, p_true, cfg, duration, n_steps=12):
    ev = []
    for name, rel_end in spec.drift.items():
        for j in range(1, n_steps + 1):
            frac = j / n_steps
            if name == "c_leak":
                val = cfg["drift_mult"] * rel_end * frac
            else:
                val = p_true[name] * (1 + cfg["drift_mult"] * rel_end * frac)
            ev.append(ScenarioEvent(frac * duration * 0.999, "param", name, val))
    return ev


class _OU:
    def __init__(self, key, theta, sigma, rng):
        self.key, self.theta, self.sigma, self.rng = key, theta, sigma, rng
        self.v, self.t = 0.0, None

    def __call__(self, t, _rng):
        if self.t is None or t > self.t:
            h = 0.0 if self.t is None else t - self.t
            a = np.exp(-self.theta * h)
            self.v = a * self.v + self.sigma * np.sqrt(max(1 - a * a, 0.0)) * self.rng.standard_normal()
            self.t = t
        return {self.key: self.v}


def generate_trajectory(system: str, regime: str, split: str, index: int, version_tag: str = SIMULATOR_VERSION):
    """Return (trajectory rows: dict of arrays, windows: dict of arrays, metadata dict)."""
    from physical_edge_simulator.controllers import APP_CONTROLLERS, SAFETY_FILTERS  # World-A controller

    spec = SYSTEMS[system]
    ood = split == "test_ood"
    cfg = regime_config(regime, ood)
    seed = _seed(system, regime, split, index, version_tag)
    rng = np.random.default_rng(seed)
    cls = REGISTRY[system]
    p_nom = cls.default_params(cls.__new__(cls))
    p_true, rel = _sample_params(spec, p_nom, cfg, rng)

    events = _disturbance_events(spec, rng, cfg, spec.duration)
    if cfg["drift_mult"]:
        events += _drift_events(spec, p_true, cfg, spec.duration)
    ou_key = spec.unmodeled[0]
    plant = cls(f"{system}-{regime}-{split}-{index}", params=p_true, seed=seed, events=events)
    if cfg["unmodeled_mult"]:   # unmodeled OU disturbance ADDED to the nominal disturbance channel
        ou = _OU(ou_key, spec.unmodeled[1], cfg["unmodeled_mult"] * spec.unmodeled[2],
                 np.random.default_rng(seed + 1))
        base_dist = plant.default_disturbance

        def default_plus_ou(t, _base=base_dist, _ou=ou):
            d = _base(t)
            d[ou_key] = d[ou_key] + _ou(t, None)[ou_key]
            return d
        plant.default_disturbance = default_plus_ou
    # "None" disturbance-override values mean "release override"
    _orig_apply = plant._apply_events

    def _apply(t_end, _orig=_orig_apply, _plant=plant):
        _orig(t_end)
        for k in [k for k, v in _plant.dist_override.items() if v is None]:
            del _plant.dist_override[k]
    plant._apply_events = _apply

    # initial state randomization (within the safe band)
    x0 = plant.x.copy()
    if system == "water_tank":
        x0[0] = rng.uniform(0.5, 1.4)
    elif system == "dc_motor":
        x0[2] = rng.uniform(298.15, 340.15)
    elif system == "hvac":
        x0[0] = rng.uniform(294.15, 300.15); x0[1] = x0[0] + rng.uniform(-1, 2); x0[2] = rng.uniform(0.008, 0.012)
    elif system == "thermal_process":
        x0[0] = rng.uniform(300.15, 340.15); x0[1] = x0[0] - rng.uniform(2, 12)
    plant.x = x0

    app = APP_CONTROLLERS[system]()
    safety_enabled = bool(rng.random() < 0.75)
    safety = SAFETY_FILTERS[system]()
    ctl_noise = {v: s[0] for v, s in spec.observed.items()}
    attr, lo, hi, olo, ohi = spec.setpoint
    sp_lo, sp_hi = (olo, ohi) if cfg["ood_setpoints"] else (lo, hi)
    setattr(app, attr, rng.uniform(sp_lo, sp_hi))
    next_sp = rng.uniform(*spec.sp_interval)

    n_ctl = int(round(spec.duration / spec.Tc))
    rec_every = int(round(spec.Tr / spec.Tc))
    obs_vars = list(spec.observed)
    rows = {k: [] for k in ["t", "setpoint", "safety_tripped"]}
    d_log, u_log, p_snap = [], [], []
    th = {t_.variable: t_ for t_ in plant.thresholds()}
    meas_rng = np.random.default_rng(seed + 2)
    ctl_rng = np.random.default_rng(seed + 3)
    tripped = False
    hw_latched = False
    for kstep in range(n_ctl):
        t = plant.t
        if t >= next_sp:
            setattr(app, attr, rng.uniform(sp_lo, sp_hi))
            next_sp = t + rng.uniform(*spec.sp_interval)
        truth = plant.outputs(plant.x)
        y_ctl = {v: truth[v] + ctl_noise[v] * ctl_rng.standard_normal() for v in obs_vars}
        u = app.compute(y_ctl, spec.Tc)
        if safety_enabled:
            u, tripped = safety.filter(u, y_ctl)
        # independent HARDWARE protection, always present (bimetal thermal protector / high-limit
        # cutout acting on the actual temperature), separate from the software safety filter;
        # it bounds the dataset to physically meaningful states (no burn-out / boiling model).
        if system == "dc_motor" and (plant.x[2] >= 453.15 or hw_latched):
            hw_latched = plant.x[2] > 413.15          # bimetal protector: auto-reset after cooling
            u = {"u_v": 0.0}
        if system == "thermal_process" and (plant.x[0] >= 383.15 or hw_latched):
            hw_latched = plant.x[0] > 363.15
            u = {"u_h": 0.0, "u_c": 1.0}
        if kstep % rec_every == 0:
            rows["t"].append(t)
            rows["setpoint"].append(getattr(app, attr))
            rows["safety_tripped"].append(bool(tripped))
            for name, val in truth.items():
                rows.setdefault(f"x_{name}", []).append(val)
            p_snap.append(copy.deepcopy(plant.p))
        plant.step(u, spec.Tc)
        d_log.append(plant.last_disturbance)
        u_log.append(plant.last_effective_input)
    # inputs & disturbances aligned to logging instants (the interval starting at that instant)
    idx = np.arange(0, n_ctl, rec_every)
    N = len(idx)
    for name in plant.input_names:
        rows[f"u_{name[2:] if name.startswith('u_') else name}"] = [u_log[i][name] for i in idx]
    for name in plant.disturbance_names:
        rows[f"d_{name}"] = [d_log[i][name] for i in idx]
    for name in spec.uncertain + tuple(spec.drift):
        rows[f"p_{name}"] = [ps[name] for ps in p_snap]
    # logged measurements (sensor model at the logging rate)
    for v in obs_vars:
        std, rmin, rmax = spec.observed[v]
        std = std * cfg["noise_mult"]
        true_v = np.array(rows[f"x_{v}"])
        y = true_v + std * meas_rng.standard_normal(N)
        lsb = (rmax - rmin) / 4095.0
        y = np.clip(np.round((y - rmin) / lsb) * lsb + rmin, rmin, rmax)
        mask = meas_rng.random(N) >= cfg["p_missing"]
        if cfg["sparse_every"] > 1:
            mask &= (np.arange(N) % cfg["sparse_every"]) == 0
        if cfg["delay"]:
            y = np.concatenate([[np.nan] * cfg["delay"], y[:-cfg["delay"]]])
            mask = np.concatenate([[False] * cfg["delay"], mask[:-cfg["delay"]]])
        y = np.where(mask, y, np.nan)
        rows[f"y_{v}"] = y
        rows[f"mask_{v}"] = mask.astype(np.int8)
        rows[f"noise_std_{v}"] = np.full(N, std)
    for v, t_ in th.items():
        x = np.array(rows[f"x_{v}"])
        lab = np.zeros(N, bool)
        if t_.high is not None:
            lab |= x >= t_.high
        if t_.low is not None:
            lab |= x <= t_.low
        rows[f"viol_{v}"] = lab.astype(np.int8)
        rows[f"thr_{v}_high"] = np.full(N, np.nan if t_.high is None else t_.high)
        rows[f"thr_{v}_low"] = np.full(N, np.nan if t_.low is None else t_.low)

    # ---------------- counterfactual hold-input windows --------------------------------------
    win = {"window_id": [], "row": [], "t0": [], "k": [], "tau": []}
    windex = {"window_id": [], "row": [], "t0": [], "event_high": [], "event_low": [], "t_cross": []}
    mon = cls.monitored
    thr_m = th[mon]
    starts = range(spec.L, N - spec.H, spec.stride)
    p_true_at = p_snap
    cf_rng = np.random.default_rng(seed + 4)
    for wi, n in enumerate(starts):
        t0 = rows["t"][n]
        x_start = np.array([rows[f"x_{s}"][n] for s in plant.state_names])
        u_hold = {name: u_log[idx[n]][name] for name in plant.input_names}
        p_w = p_true_at[n]
        c0 = idx[n]

        # disturbance replay averaged over each logging interval (piecewise constant on the
        # logging grid), integrated segment-wise by the ground-truth integrator
        X = np.empty((spec.H, len(x_start)))
        xk = x_start
        for k in range(spec.H):
            j0 = c0 + k * rec_every
            seg = d_log[j0:j0 + rec_every]
            d_avg = {key: float(np.mean([d[key] for d in seg])) for key in seg[0]}
            ta = t0 + k * spec.Tr
            sol = solve_ivp(lambda t, x, _d=d_avg: plant.rhs(t, x, u_hold, _d, p_w), (ta, ta + spec.Tr), xk,
                            method="LSODA", rtol=1e-7, atol=1e-9)
            if not sol.success:
                raise RuntimeError(f"counterfactual solver failure: {sol.message}")
            xk = plant.project(sol.y[:, -1])
            X[k] = xk
        wid = f"{plant.env_id}-w{wi}"
        for k in range(spec.H):
            win["window_id"].append(wid); win["row"].append(n); win["t0"].append(t0)
            win["k"].append(k + 1); win["tau"].append((k + 1) * spec.Tr)
        for si, s in enumerate(plant.state_names):
            win.setdefault(f"xcf_{s}", []).extend(X[:, si].tolist())
        for v in obs_vars:
            std = spec.observed[v][0] * cfg["noise_mult"]
            vi = plant.state_names.index(v)
            ycf = X[:, vi] + std * cf_rng.standard_normal(spec.H)
            m = cf_rng.random(spec.H) >= cfg["p_missing"]
            win.setdefault(f"ycf_{v}", []).extend(np.where(m, ycf, np.nan).tolist())
            win.setdefault(f"ycfmask_{v}", []).extend(m.astype(np.int8).tolist())
        z = X[:, plant.state_names.index(mon)]
        hi_cross = np.nonzero(z >= thr_m.high)[0] if thr_m.high is not None else np.array([], int)
        lo_cross = np.nonzero(z <= thr_m.low)[0] if thr_m.low is not None else np.array([], int)
        first = [c[0] for c in (hi_cross, lo_cross) if len(c)]
        windex["window_id"].append(wid); windex["row"].append(n); windex["t0"].append(t0)
        windex["event_high"].append(bool(len(hi_cross))); windex["event_low"].append(bool(len(lo_cross)))
        windex["t_cross"].append(float((min(first) + 1) * spec.Tr) if first else float("inf"))

    meta = {"trajectory_id": plant.env_id, "physical_system_id": system, "regime": regime, "split": split,
            "scenario_id": f"{system}/{regime}/{'ood' if ood else 'id'}", "random_seed": seed,
            "simulator_version": version_tag, "dataset_generator_version": DATASET_GENERATOR_VERSION, "sampling_period": spec.Tr, "control_period": spec.Tc,
            "horizon_steps": spec.H, "history_steps": spec.L, "monitored": mon,
            "nominal_parameters": p_nom, "parameter_uncertainty_rel": rel,
            "regime_config": cfg, "safety_enabled": safety_enabled,
            "events": [e.__dict__ for e in events if e.kind != "param"],
            "n_param_drift_events": sum(e.kind == "param" for e in events),
            "thresholds": {v: {"high": t_.high, "low": t_.low} for v, t_ in th.items()},
            "hardware_protection": {"dc_motor": "T_w >= 453.15 K -> power cut until T_w < 413.15 K", "thermal_process": "T >= 383.15 K -> heater off until T < 363.15 K"}.get(system),
            "observed_variables": obs_vars, "state_names": list(plant.state_names),
            "input_names": list(plant.input_names), "synthetic": True}
    return rows, win, windex, meta
