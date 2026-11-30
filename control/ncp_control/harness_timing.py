"""local-versus-remote control evaluation timing replication harness (water tank only). Pre-registered in
timing replication protocol (docs/timing_replication_protocol.pdf).

Differences from the frozen pilot harness (harness.py, NOT modified):
  1. Load-independent timing: every solve costs a deterministic calibrated p95 (x sigma_edge locally, x1 remotely).
     Measured wall-clock (perf_counter) and CPU (process_time) times are recorded for reporting only.
  2. Command application semantics, identical for local and remote:
       "at_availability": a command computed from y(t) takes effect at t + delta (plant integrated piecewise),
       "step_legacy":     pilot rules (local applied at t if in budget; remote at first step >= arrival).
Everything else (plant, disturbances, sensors, controllers, gains, preview, Kalman filters, safety filter, metrics)
reuses the frozen code. Common random numbers are preserved: piecewise integration samples the disturbance and
applies scenario events exactly once per control period, as the pilot harness does.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np

from physical_edge_simulator.controllers import TankSafety
from physical_world_simulator.sensors import DEFAULT_SENSORS, Sensor

from . import tank as T
from .harness import SPEC, TankPI, _rng, make_tank, metrics


@dataclass
class TimingCfg:
    ctrl: str                       # C01, C03, C04, C05
    seed: int
    delay: float = 0.1
    loss: float = 0.0
    condition: str = "disturbed"
    sigma_edge: float = 50.0
    gains: tuple = (8, 0.5)
    local_N: int = 20
    remote_N: int = 60
    cal_p95_ms: dict = field(default_factory=dict)   # {N: p95 wall ms} calibrated
    semantics: str = "at_availability"              # or "step_legacy"
    system: str = "water_tank"                       # for metrics()
    outage: tuple | None = None                      # not used (metrics() compatibility)
    record: bool = False


def _step_piecewise(plant, segments, Tc):
    """Integrate one control period as consecutive (ud, duration) segments with ONE disturbance sample and ONE
    event application per period (identical random-number consumption to plant.step(ud, Tc))."""
    if len(segments) == 1:
        plant.step(segments[0][0], Tc)
        return
    t0 = plant.t
    plant._apply_events(t0)
    d = plant.disturbance(t0 + 0.5 * Tc)
    try:
        plant._apply_events = lambda _t: None
        plant.disturbance = lambda _t: dict(d)
        for ud, dur in segments:
            if dur > 1e-9:
                plant.step(ud, dur)
    finally:
        del plant._apply_events
        del plant.disturbance


def run_timing(cfg: TimingCfg) -> dict:
    S = SPEC["water_tank"]
    Tc, dur = S["Tc"], S["duration"]
    plant = make_tank(cfg.condition, cfg.seed)
    sens = [Sensor(DEFAULT_SENSORS["water_tank"][0], _rng(cfg.seed, 4), Tc)]
    safety = TankSafety()
    ref = T.setpoint
    local_pi = TankPI(*cfg.gains)
    at_av = cfg.semantics == "at_availability"
    c_rem = cfg.cal_p95_ms.get(cfg.remote_N, 0.0) / 1e3            # remote: x1
    c_loc = cfg.sigma_edge * cfg.cal_p95_ms.get(cfg.local_N, 0.0) / 1e3
    n_steps = int(round(dur / Tc))
    y_last = {}
    u_app = (0.3,)
    queue, seq = [], 0
    cmd, plan = None, None
    stats = {"fallback": 0, "remote": 0, "local": 0, "deadline_miss": 0, "safety_trips": 0, "lost": 0,
             "compute_s": [], "local_compute_s": [], "wall_s": [], "cpu_s": []}
    rec = {"t": [], "y": [], "r": [], "u": [], "W": []}
    remote = cfg.ctrl in ("C04", "C05")
    rs = {"kf": T.TankEKF(), "kf_t": None, "mpc": T.TankMPC(N=cfg.remote_N, block=5) if remote else None}
    ls = None
    if cfg.ctrl == "C03":
        N = cfg.local_N
        ls = {"kf": T.TankEKF(), "mpc": T.TankMPC(N=N, block=5 if N > 10 else 1), "u": u_app, "t": None}

    def kf_step(kf, t_last, t_now, u, y):
        dt = 0.0 if t_last is None else t_now - t_last
        kf.predict(u[0], dt)
        kf.update(y)

    def timed_solve(mpc, *a):
        w0, c0 = time.perf_counter(), time.process_time()
        out = mpc.solve(*a)
        stats["wall_s"].append(time.perf_counter() - w0); stats["cpu_s"].append(time.process_time() - c0)
        return out

    def remote_compute(msg, t_arr):
        t_s, y, u_prev = msg["t"], msg["y"], msg["u"]
        kf_step(rs["kf"], rs["kf_t"], t_s, u_prev, y)
        rs["kf_t"] = t_s
        x0, t0 = rs["kf"].x.copy(), t_s
        if cfg.ctrl == "C05":                       # frozen C05 logic: propagate to expected application time
            lag = 2 * max(t_arr - t_s, 0.0)
            t0 = t_s + lag
            x0 = T.step(x0, u_prev[0], lag) if lag > 0 else x0
        r = [ref(t0 + k + 1) for k in range(cfg.remote_N)]
        U, hp = timed_solve(rs["mpc"], x0, u_prev[0], r)
        stats["compute_s"].append(c_rem)
        if cfg.ctrl == "C04":
            return "cmd", ((float(U[0]),), t_s)
        return "plan", {"t_start": t0, "dt": 1.0, "U": [(float(u),) for u in U], "R": hp.tolist(), "t_state": t_s}

    def deliver(ta, kind, payload):
        nonlocal seq
        if kind == "telemetry":
            kd, body = remote_compute(payload, ta)
            r_ = _rng(cfg.seed, int(round(payload["t"] / Tc)) + 1, 2)   # = pilot key (processing step) for d < Tc
            if r_.random() < cfg.loss:
                stats["lost"] += 1
            else:
                d = cfg.delay * (1 + 0.2 * (2 * r_.random() - 1))
                seq += 1
                heapq.heappush(queue, (ta + c_rem + d, seq, kd, body))
            return None
        return (ta, kind, payload)

    def remote_u(tau):
        """Remote command valid at time tau (same stale rule as the pilot), or None."""
        if cfg.ctrl == "C04" and cmd is not None and tau - cmd[1] <= S["max_cmd_age"] + 1e-9:
            return cmd[0]
        if cfg.ctrl == "C05" and plan is not None and tau - plan["t_state"] <= S["max_plan_age"] + 1e-9:
            idx = int(np.clip((tau - plan["t_start"] + 1e-9) // plan["dt"], 0, len(plan["U"]) - 1))
            return tuple(plan["U"][idx])
        return None

    def apply_arrival(kind, payload):
        nonlocal cmd, plan
        if kind == "cmd" and (cmd is None or payload[1] > cmd[1]):
            cmd = payload
        elif kind == "plan" and (plan is None or payload["t_state"] > plan["t_state"]):
            plan = payload

    for k in range(n_steps):
        t = k * Tc
        arrivals = []                                  # (time, kind, payload) taking effect within this period
        if not at_av:                                  # pilot rule: deliver everything due by t, then decide at t
            while queue and queue[0][0] <= t + 1e-9:
                ta, _, kind, payload = heapq.heappop(queue)
                a = deliver(ta, kind, payload)
                if a:
                    apply_arrival(a[1], a[2])
        # sense
        truth = plant.outputs(plant.x)
        for s in sens:
            s.sample(t, truth[s.spec.variable])
            for m in s.read_available(t):
                miss = False
                if m.value is not None and not miss:
                    y_last[m.variable] = (m.value, t)
        yv = y_last.get("h", (None, None))[0]
        y_fresh = yv if y_last.get("h", (None, -1))[1] == t else None
        # telemetry
        if remote:
            r_ = _rng(cfg.seed, k, 1)
            if r_.random() < cfg.loss:
                stats["lost"] += 1
            else:
                d = cfg.delay * (1 + 0.2 * (2 * r_.random() - 1))
                seq += 1
                heapq.heappush(queue, (t + d, seq, "telemetry", {"t": t, "y": y_fresh, "u": u_app}))
        if at_av:                                      # process every event of this period in time order
            while queue and queue[0][0] < t + Tc - 1e-9:
                ta, _, kind, payload = heapq.heappop(queue)
                a = deliver(ta, kind, payload)
                if a:
                    arrivals.append(a)
        r_now = ref(t)
        fb_cache = {}

        def fallback():
            if "u" not in fb_cache:
                fb_cache["u"] = (0.5,) if yv is None else (local_pi(r_now, yv, Tc),)
            return fb_cache["u"]

        # build command segments [(start_offset, u, source)]
        segs = []
        if cfg.ctrl == "C01":
            segs = [(0.0, fallback(), "local")]
        elif cfg.ctrl == "C03":
            u_prev = ls["u"]
            new = None
            if yv is not None:
                kf_step(ls["kf"], ls["t"], t, ls["u"], y_fresh)
                ls["t"] = t
                U, _ = timed_solve(ls["mpc"], ls["kf"].x.copy(), ls["u"][0], [ref(t + j + 1) for j in range(ls["mpc"].N)])
                stats["local_compute_s"].append(c_loc)
                if c_loc > 0.5 * S["mpc_period"] + 1e-12:
                    stats["deadline_miss"] += 1
                else:
                    new = (float(U[0]),)
            if new is None:
                segs = [(0.0, u_prev, "local")]
            elif at_av and c_loc > 1e-12:
                segs = [(0.0, u_prev, "local"), (c_loc, new, "local")]
            else:
                segs = [(0.0, new, "local")]
        else:
            if at_av:
                u0 = remote_u(t)
                segs = [(0.0, u0 if u0 is not None else fallback(), "remote" if u0 is not None else "fallback")]
                for ta, kind, payload in arrivals:
                    apply_arrival(kind, payload)
                    off = ta - t
                    ux = remote_u(ta)
                    segs.append((off, ux if ux is not None else fallback(), "remote" if ux is not None else "fallback"))
            else:
                u0 = remote_u(t)
                segs = [(0.0, u0 if u0 is not None else fallback(), "remote" if u0 is not None else "fallback")]
        # safety (World A, last, on the measured value) and actuation, piecewise
        pieces, tripped_any = [], False
        for i, (off, u, src) in enumerate(segs):
            end = segs[i + 1][0] if i + 1 < len(segs) else Tc
            up, uv = T.split(u[0])
            ud = {"u_pump": up, "u_valve": uv}
            ud, tripped = safety.filter(ud, {"h": yv}) if yv is not None else (ud, False)
            tripped_any = tripped_any or tripped
            pieces.append((ud, max(end - off, 0.0)))
        last_src = segs[-1][2]
        stats[last_src] += 1
        stats["safety_trips"] += int(tripped_any)
        ud_last = pieces[-1][0]
        u_app = (T.unsplit(ud_last["u_pump"], ud_last["u_valve"]),)
        if cfg.ctrl == "C03":
            ls["u"] = u_app if tripped_any else (segs[-1][1])
        _step_piecewise(plant, [p for p in pieces if p[1] > 1e-9] or [(ud_last, Tc)], Tc)
        out = plant.outputs(plant.x)
        rec["t"].append(t + Tc); rec["u"].append(u_app)
        rec["y"].append(out["h"]); rec["r"].append(ref(t + Tc)); rec["W"].append(0.0)
    res = metrics(cfg, rec, stats, plant)
    w, c = np.array(stats["wall_s"] or [0.0]), np.array(stats["cpu_s"] or [0.0])
    res["measured_ms"] = {"wall_median": 1e3 * float(np.median(w)), "wall_p95": 1e3 * float(np.quantile(w, 0.95)),
                          "wall_max": 1e3 * float(w.max()), "cpu_median": 1e3 * float(np.median(c)),
                          "cpu_p95": 1e3 * float(np.quantile(c, 0.95)), "cpu_max": 1e3 * float(c.max()), "n": int(len(w))}
    res["timing_model"] = {"c_local_s": c_loc, "c_remote_s": c_rem, "semantics": cfg.semantics}
    return res
