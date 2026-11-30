"""local-versus-remote control evaluation discrete-event harness: World-A plant + sensors + Physical-Edge semantics, World-B remote
controllers, and a SIMULATED network (delay with jitter, loss, outage). Common random numbers: every
plant, sensor, disturbance, forecast and network draw is keyed by (seed, step, direction), so all
controllers face identical conditions.

Edge semantics (same as physical_edge_simulator.PhysicalEdge):
- the local fallback controller computes only when its output is used;
- a remote command is used only if its age is <= max_cmd_age; a remote plan only if its age is <= max_plan_age;
- the safety filter is always applied last, on the measured value.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np

from physical_edge_simulator.controllers import PI, HVACSafety, TankSafety
from physical_world_simulator import datasets as DS
from physical_world_simulator.environments import HVACZone, WaterTank
from physical_world_simulator.sensors import DEFAULT_SENSORS, Sensor, SensorSpec

from . import hvac as H
from . import tank as T

SPEC = {"water_tank": dict(Tc=1.0, duration=1800.0, warmup=0.0, max_cmd_age=3.0, max_plan_age=10.0, mpc_period=1.0),
        "hvac": dict(Tc=60.0, duration=2 * 86400.0, warmup=6 * 3600.0, max_cmd_age=600.0, max_plan_age=1800.0,
                     mpc_period=300.0)}


@dataclass
class RunCfg:
    system: str
    ctrl: str                    # C01..C06
    condition: str = "disturbed"
    seed: int = 0
    delay: float = 0.1           # one-way [s]
    loss: float = 0.0
    p_miss: float = 0.0
    outage: tuple | None = None  # (t_start, t_end): remote unreachable
    sigma_edge: float = 50.0
    gains: tuple = (2.0, 0.02)
    local_N: int = 20            # C03 horizon (from calibration)
    remote_N: int | None = None
    record: bool = False


def _rng(seed, *keys):
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, *[int(k) & 0xFFFFFFFF for k in keys]])


# ------------------------------------------------------------------ plants and forecasts
def make_tank(cond, seed):
    spec = DS.SYSTEMS["water_tank"]
    if cond == "nominal":
        return WaterTank("tank", seed=seed)
    rng = _rng(seed, 1)
    cfg = DS.regime_config("B", False); cfg["dist_mult"] = 1.0   # amendment 1 (x2 is uncontrollable)
    p_nom = WaterTank.default_params(WaterTank.__new__(WaterTank))
    p_true, _ = DS._sample_params(spec, p_nom, cfg, rng)
    ev = DS._disturbance_events(spec, rng, cfg, SPEC["water_tank"]["duration"])
    return WaterTank("tank", params=p_true, seed=seed, events=ev)


def make_hvac(cond, seed):
    if cond == "nominal":
        return HVACZone("hvac", seed=seed), {"occ_mult": [1.0, 1.0, 1.0], "shift": [0.0, 0.0, 0.0], "heat_wave": False}
    rng = _rng(seed, 2)
    spec = DS.SYSTEMS["hvac"]
    cfg = DS.regime_config("B", False)
    p_nom = HVACZone.default_params(HVACZone.__new__(HVACZone))
    p_true, _ = DS._sample_params(spec, p_nom, cfg, rng)
    dev = {"occ_mult": rng.uniform(0.7, 1.3, 3).tolist(), "shift": rng.uniform(-1800, 1800, (3, 2)).tolist(), "heat_wave": True}

    def dfn(t, _rng_unused):
        day = int(t // 86400)
        hour = (t % 86400) / 3600.0
        s0, s1 = dev["shift"][min(day, 2)]
        occ = 10.0 * dev["occ_mult"][min(day, 2)] if (8 + s0 / 3600) <= hour < (18 + s1 / 3600) else 0.0
        out = {"n_occ": occ}
        if day == 1 and 12 <= hour < 18:
            out["T_out"] = p_true["T_out_mean"] + p_true["T_out_amp"] * np.cos(2 * np.pi * (t / 86400 - 0.625)) + 4.0
        return out
    return HVACZone("hvac", params=p_true, seed=seed, disturbance_fn=dfn), dev


class Forecast:
    """Same forecast for every MPC (local and remote): nominal profile + AR(1) T_out error + daily solar error.
    Not privileged: it never uses the plant's true parameters or the unforecast events."""

    def __init__(self, cond, seed, duration):
        sd = 0.5 if cond == "nominal" else 1.0
        rng = _rng(seed, 3)
        n = int(duration / 300) + 400
        e = np.zeros(n)
        for k in range(1, n):
            e[k] = 0.95 * e[k - 1] + sd * np.sqrt(1 - 0.95 ** 2) * rng.standard_normal()
        self.e = e
        self.sol = rng.normal(0, 0.0 if cond == "nominal" else 0.2, 4)

    def __call__(self, t):
        To, Qi = H.nominal_disturbance(t)
        k = min(int(t // 300), len(self.e) - 1)
        hour = (t / 3600.0) % 24
        occ = (10.0 * H.NOM["q_occ"]) if 8 <= hour < 18 else 0.0
        sol = Qi - occ
        return To + self.e[k], occ + sol * (1 + self.sol[min(int(t // 86400), 3)])


# ------------------------------------------------------------------ controllers
class TankPI:
    """Split-range PI (v in [-1, 1]: pump, then valve), amendment 1."""

    def __init__(self, kp, ki):
        self.pi = PI(kp=kp, ki=ki, u_min=-1.0, u_max=1.0)

    def __call__(self, r, y, dt):
        return self.pi(r - y, dt)


class HVACPI:
    """Energy-aware setpoint schedule: upper comfort edge - 0.5 K (cooling-dominated climate)."""

    def __init__(self, kp, ki):
        self.pi = PI(kp=kp, ki=ki, u_min=-1.0, u_max=1.0)

    @staticmethod
    def sp(t):
        return H.comfort_band(t)[1] - 0.5

    def __call__(self, r, y, dt):
        v = self.pi(r - y, dt)
        return (max(v, 0.0), max(-v, 0.0))


def run(cfg: RunCfg) -> dict:
    S = SPEC[cfg.system]
    Tc, dur = S["Tc"], S["duration"]
    tank = cfg.system == "water_tank"
    if tank:
        plant = make_tank(cfg.condition, cfg.seed)
        sens = [Sensor(DEFAULT_SENSORS["water_tank"][0], _rng(cfg.seed, 4), Tc)]
        safety = TankSafety()
        ref = T.setpoint
        local_pi = TankPI(*cfg.gains)
    else:
        plant, _dev = make_hvac(cfg.condition, cfg.seed)
        sens = [Sensor(s, _rng(cfg.seed, 4 + i), Tc) for i, s in enumerate(DEFAULT_SENSORS["hvac"])]
        safety = HVACSafety()
        ref = HVACPI.sp
        local_pi = HVACPI(*cfg.gains)
        fc = Forecast(cfg.condition, cfg.seed, dur)
    n_steps = int(round(dur / Tc))
    y_last = {}
    u_app = (0.3,) if tank else (0.0, 0.0)
    queue, seq = [], 0
    cmd, plan = None, None            # remote single command (u, t_state) / plan dict
    stats = {"fallback": 0, "remote": 0, "local": 0, "deadline_miss": 0, "safety_trips": 0, "lost": 0,
             "compute_s": [], "local_compute_s": []}
    rec = {"t": [], "y": [], "r": [], "u": [], "W": []}

    # ---- remote service state (World B)
    rs = {"kf": T.TankEKF() if tank else H.HVACKF(), "kf_t": None, "u_hist": u_app, "pi": None, "next_solve": 0.0,
          "mpc": None}
    remote_N = cfg.remote_N or (60 if tank else 144)
    if cfg.ctrl in ("C04", "C05", "C06"):
        rs["mpc"] = T.TankMPC(N=remote_N, block=5) if tank else H.HVACMPC(N=remote_N)
    if cfg.ctrl == "C02":
        rs["pi"] = TankPI(*cfg.gains) if tank else HVACPI(*cfg.gains)
    # ---- local MPC state (C03, World A)
    ls = None
    if cfg.ctrl == "C03":
        N = cfg.local_N
        ls = {"kf": T.TankEKF() if tank else H.HVACKF(), "mpc": (T.TankMPC(N=N, block=5 if N > 10 else 1) if tank
                                                                  else H.HVACMPC(N=N)), "u": u_app, "next": 0.0,
              "plan": None}

    def kf_step(kf, t_last, t_now, u, y):
        dt = 0.0 if t_last is None else t_now - t_last
        if tank:
            kf.predict(u[0], dt)
        else:
            kf.predict(u[0] - u[1], fc(t_now - dt / 2) if dt else (0, 0), dt)
        kf.update(y)

    def remote_compute(msg, t_arr):
        """Returns (kind, payload) or None. Runs on the remote node at arrival time."""
        t_s, y, u_prev = msg["t"], msg["y"], msg["u"]
        if cfg.ctrl == "C02":
            if y is None:
                return None
            if tank:
                return "cmd", ((rs["pi"](ref(t_s), y, Tc),), t_s), 0.0
            return "cmd", (rs["pi"](ref(t_s), y, Tc), t_s), 0.0
        kf_step(rs["kf"], rs["kf_t"], t_s, u_prev, y)
        rs["kf_t"] = t_s
        if not tank and t_s + 1e-9 < rs["next_solve"]:
            return None
        rs["next_solve"] = t_s + S["mpc_period"]
        x0 = rs["kf"].x.copy()
        t0 = t_s
        if cfg.ctrl in ("C05", "C06"):              # propagate to the expected application time
            lag = 2 * max(t_arr - t_s, 0.0)
            t0 = t_s + lag
            if tank:
                x0 = T.step(x0, u_prev[0], lag) if lag > 0 else x0
            else:
                Ad, Bd, Ed = H.disc(float(round(lag, 3))) if lag > 0 else (np.eye(4), np.zeros((4, 1)), np.zeros((4, 2)))
                x0 = Ad @ x0 + Bd[:, 0] * (u_prev[0] - u_prev[1]) + Ed @ np.asarray(fc(t_s), float)
        if tank:
            r = [ref(t0 + k + 1) for k in range(remote_N)]
            U, hp = rs["mpc"].solve(x0, u_prev[0], r)
            cs = rs["mpc"].last_solve_s
            if cfg.ctrl == "C04":
                return "cmd", ((float(U[0]),), t_s), cs
            body = {"t_start": t0, "dt": 1.0, "U": [(float(u),) for u in U], "R": hp.tolist(), "t_state": t_s}
        else:
            uh, uc, Tp = rs["mpc"].solve(x0, t0, fc)
            cs = rs["mpc"].last_solve_s
            if cfg.ctrl == "C04":
                return "cmd", ((float(uh[0]), float(uc[0])), t_s), cs
            body = {"t_start": t0, "dt": 300.0, "U": list(zip(uh.tolist(), uc.tolist())), "R": Tp.tolist(), "t_state": t_s}
        return "plan", body, cs

    remote = cfg.ctrl in ("C02", "C04", "C05", "C06")
    for k in range(n_steps):
        t = k * Tc
        # 1) deliver due network messages (time-ordered)
        while queue and queue[0][0] <= t + 1e-9:
            ta, _, kind, payload = heapq.heappop(queue)
            if kind == "telemetry":
                out = remote_compute(payload, ta)
                if out is not None:
                    kd, body, cs = out
                    stats["compute_s"].append(cs)
                    r_ = _rng(cfg.seed, k, 2)
                    if cfg.outage and cfg.outage[0] <= ta < cfg.outage[1] or r_.random() < cfg.loss:
                        stats["lost"] += 1
                    else:
                        d = cfg.delay * (1 + 0.2 * (2 * r_.random() - 1))
                        seq += 1
                        heapq.heappush(queue, (ta + cs + d, seq, kd, body))
            elif kind == "cmd":
                if cmd is None or payload[1] > cmd[1]:
                    cmd = payload
            elif kind == "plan":
                if plan is None or payload["t_state"] > plan["t_state"]:
                    plan = payload
        # 2) sense
        truth = plant.outputs(plant.x)
        for s in sens:
            s.sample(t, truth[s.spec.variable])
            for m in s.read_available(t):
                miss = _rng(cfg.seed, k, 9 + ord(m.variable[0])).random() < cfg.p_miss
                if m.value is not None and not miss:
                    y_last[m.variable] = (m.value, t)
        yv = y_last.get("h" if tank else "T_in", (None, None))[0]
        y_fresh = yv if y_last.get("h" if tank else "T_in", (None, -1))[1] == t else None
        # 3) telemetry to World B
        if remote:
            r_ = _rng(cfg.seed, k, 1)
            if cfg.outage and cfg.outage[0] <= t < cfg.outage[1] or r_.random() < cfg.loss:
                stats["lost"] += 1
            else:
                d = cfg.delay * (1 + 0.2 * (2 * r_.random() - 1))
                seq += 1
                heapq.heappush(queue, (t + d, seq, "telemetry", {"t": t, "y": y_fresh, "u": u_app}))
        # 4) decide
        r_now = ref(t)
        u = None
        if cfg.ctrl in ("C02", "C04") and cmd is not None and t - cmd[1] <= S["max_cmd_age"]:
            u = cmd[0]
        elif cfg.ctrl in ("C05", "C06") and plan is not None and t - plan["t_state"] <= S["max_plan_age"]:
            idx = int(np.clip((t - plan["t_start"]) // plan["dt"], 0, len(plan["U"]) - 1))
            if cfg.ctrl == "C05":
                u = tuple(plan["U"][idx])
            else:
                r_now = plan["R"][idx]
                u = None                               # local PI tracks the remote reference
        if cfg.ctrl == "C03":
            if t + 1e-9 >= ls["next"] and yv is not None:
                kf_step(ls["kf"], ls.get("t"), t, ls["u"], y_fresh)
                ls["t"] = t
                ls["next"] = t + S["mpc_period"]
                if tank:
                    U, _ = ls["mpc"].solve(ls["kf"].x.copy(), ls["u"][0], [ref(t + j + 1) for j in range(ls["mpc"].N)])
                    cand = (float(U[0]),)
                else:
                    uh, uc, _ = ls["mpc"].solve(ls["kf"].x.copy(), t, fc)
                    cand = (float(uh[0]), float(uc[0]))
                cs = ls["mpc"].last_solve_s
                stats["local_compute_s"].append(cs)
                if cfg.sigma_edge * cs > 0.5 * S["mpc_period"]:
                    stats["deadline_miss"] += 1          # result not available in time: hold previous input
                else:
                    ls["u"] = cand
            elif not tank:
                kf_step(ls["kf"], ls.get("t"), t, ls["u"], y_fresh)
                ls["t"] = t
            u = ls["u"]
            stats["local"] += 1
        elif u is not None:
            stats["remote"] += 1
        else:
            if yv is None:
                u = (0.5,) if tank else (0.0, 0.0)
            else:
                o = local_pi(r_now, yv, Tc)
                u = (o,) if tank else o
            if cfg.ctrl == "C06":
                valid = plan is not None and t - plan["t_state"] <= S["max_plan_age"]
                stats["remote" if valid else "fallback"] += 1
            else:
                stats["fallback" if remote else "local"] += 1
        # 5) safety (non-migratable, World A) and actuation
        if tank:
            up, uv = T.split(u[0])
            ud = {"u_pump": up, "u_valve": uv}
        else:
            ud = {"u_heat": u[0], "u_cool": u[1]}
        ym = {"h": yv} if tank else {"T_in": yv}
        ud, tripped = safety.filter(ud, ym) if yv is not None else (ud, False)
        stats["safety_trips"] += int(tripped)
        u_app = (T.unsplit(ud["u_pump"], ud["u_valve"]),) if tank else (ud["u_heat"], ud["u_cool"])
        if cfg.ctrl == "C03":
            ls["u"] = u_app if tripped else ls["u"]
        plant.step(ud, Tc)
        out = plant.outputs(plant.x)
        rec["t"].append(t + Tc); rec["u"].append(u_app)
        rec["y"].append(out["h"] if tank else out["T_in"])
        rec["r"].append(ref(t + Tc))
        rec["W"].append(0.0 if tank else out["W"])
    return metrics(cfg, rec, stats, plant)


def metrics(cfg, rec, stats, plant):
    S = SPEC[cfg.system]
    t = np.array(rec["t"]); y = np.array(rec["y"]); u = np.array(rec["u"]); Tc = S["Tc"]
    m = t > S["warmup"]
    out = {"cfg": {k: v for k, v in cfg.__dict__.items() if k != "record"}}
    cs = np.array(stats["compute_s"] or [0.0]); lcs = np.array(stats["local_compute_s"] or [0.0])
    out.update({k: stats[k] for k in ("fallback", "remote", "local", "deadline_miss", "safety_trips", "lost")})
    out["compute_ms"] = {"remote_median": 1e3 * float(np.median(cs)), "remote_p95": 1e3 * float(np.quantile(cs, 0.95)),
                         "remote_max": 1e3 * float(cs.max()), "local_median": 1e3 * float(np.median(lcs)),
                         "local_p95": 1e3 * float(np.quantile(lcs, 0.95)), "local_max": 1e3 * float(lcs.max())}
    out["tv_u"] = float(np.abs(np.diff(u, axis=0)).sum())
    if cfg.system == "water_tank":
        r = np.array(rec["r"])
        e = y - r
        out["rmse"] = float(np.sqrt(np.mean(e[m] ** 2)))
        out["iae"] = float(np.sum(np.abs(e[m])) * Tc)
        out["crit_time_s"] = float(np.sum((y > 1.90) | (y < 0.05)) * Tc)
        out["energy_kJ"] = float(np.sum(np.maximum(u[:, 0], 0.0)) * Tc * 200.0 / 1e3)   # pump only
        steps = [300, 700, 1100, 1500]
        ov, st = [], []
        for ts in steps:
            seg = (t > ts) & (t <= ts + 400)
            r1, r0 = T.setpoint(ts + 1), T.setpoint(ts - 1)
            amp = abs(r1 - r0)
            dirn = np.sign(r1 - r0)
            ov.append(float(max(0.0, np.max(dirn * (y[seg] - r1))) / amp * 100))
            inside = np.abs(y[seg] - r1) <= 0.02 * amp
            idx = np.where(~inside)[0]
            st.append(float((idx[-1] + 1) * Tc) if len(idx) else 0.0)
        out["overshoot_pct_mean"] = float(np.mean(ov)); out["settling_s_mean"] = float(np.mean(st))
        if cfg.outage:
            a, b = cfg.outage
            out["iae_outage"] = float(np.sum(np.abs(e[(t > a) & (t <= b)])) * Tc)
            out["iae_after"] = float(np.sum(np.abs(e[(t > b) & (t <= b + 300)])) * Tc)
    else:
        lo = np.array([H.comfort_band(x - Tc)[0] for x in t]); hi = np.array([H.comfort_band(x - Tc)[1] for x in t])
        viol = np.maximum(0, lo - y) + np.maximum(0, y - hi)
        out["comfort_Kh"] = float(np.sum(viol[m]) * Tc / 3600)
        out["energy_kWh"] = float(np.sum(u[m].sum(1)) * 5.0e3 * Tc / 3.6e6)
        out["peak_kW"] = float(np.max(u[m].sum(1)) * 5.0)
        out["crit_time_s"] = float(np.sum(((y > 303.15) | (y < 288.15))[m]) * Tc)
        out["humid_time_s"] = float(np.sum((np.array(rec["W"]) > 0.016)[m]) * Tc)
        out["rmse_band"] = float(np.sqrt(np.mean(viol[m] ** 2)))
        if cfg.outage:
            a, b = cfg.outage
            out["comfort_outage_Kh"] = float(np.sum(viol[(t > a) & (t <= b)]) * Tc / 3600)
            out["comfort_after_Kh"] = float(np.sum(viol[(t > b) & (t <= b + 7200)]) * Tc / 3600)
    if cfg.record:
        out["trace"] = {"t": t.tolist(), "y": y.tolist(), "u": u.tolist()}
    return out
