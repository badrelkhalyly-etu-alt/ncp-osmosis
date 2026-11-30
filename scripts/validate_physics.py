"""physical simulation and dataset validation - physical model validation.

Checks (all must pass):
  1. Tolerance convergence: final state differences shrink as rtol tightens (1e-5 -> 1e-8 -> 1e-11).
  2. Analytic special cases:
       tank  : gravity drain sqrt(h) = sqrt(h0) - k t/2
       motor : coupled electro-thermal steady state
       HVAC  : 2R2C steady state with constant disturbances
       process: jacketed-vessel steady state
  3. Independent fixed-step RK4 (reference_solvers) agrees with LSODA ground truth when given
     identical parameters (verifies rhs consistency; such a run is an ORACLE, not a baseline).
  4. Step-size independence: integrating 1 x dt vs 10 x dt/10 gives the same state (ZOH inputs).
Writes results/physics_validation/physics_validation.json.  Exit code 1 on any failure.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402

from physical_world_simulator import DCMotor, HVACZone, ThermalProcess, WaterTank  # noqa: E402
from physical_world_simulator.reference_solvers import rk4_rollout  # noqa: E402

ROOT = ncp_paths.ROOT
CASES = {
    "water_tank": (WaterTank, {"u_pump": 0.3, "u_valve": 0.8}, 1.0, 600),
    "dc_motor": (DCMotor, {"u_v": 0.8}, 0.05, 2000),
    "hvac": (HVACZone, {"u_cool": 0.4}, 60.0, 1440),
    "thermal_process": (ThermalProcess, {"u_h": 0.6, "u_c": 0.5}, 5.0, 1440),
}
results, failures = {}, []


def check(name, ok, **info):
    results[name] = {"pass": bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                          for k, v in info.items()}}
    if not ok:
        failures.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


def run(cls, u, dt, n, rtol, **kw):
    e = cls("v", rtol=rtol, atol=rtol * 1e-2, **kw)
    for _ in range(n):
        e.step(u, dt)
    return e


# 1. tolerance convergence
for name, (cls, u, dt, n) in CASES.items():
    xs = [run(cls, u, dt, n, r).x for r in (1e-5, 1e-8, 1e-11)]
    scale = np.maximum(np.abs(xs[2]), 1e-6)
    e1 = np.max(np.abs(xs[0] - xs[2]) / scale)
    e2 = np.max(np.abs(xs[1] - xs[2]) / scale)
    check(f"convergence/{name}", e2 <= max(e1, 1e-12) and e2 < 1e-5, err_rtol1e5=e1, err_rtol1e8=e2)

# 2a. tank analytic drain (pump off, valve open, start with actuator states at steady value)
tank = WaterTank("t", x0={"h": 1.5, "pump": 0.0, "valve": 1.0})
ts, hs = [0.0], [1.5]
for _ in range(200):
    tank.step({"u_pump": 0.0, "u_valve": 1.0}, 1.0)
    ts.append(tank.t)
    hs.append(tank.x[0])
p = tank.p
h_an = WaterTank.analytic_drain(1.5, np.array(ts), p["A"], p["Cd"], p["a_o"], 1.0)
err = np.max(np.abs(np.array(hs) - h_an))
check("analytic/water_tank_drain", err < 1e-6, max_abs_err_m=err)

# 2b. motor steady state
mot = run(DCMotor, {"u_v": 1.0}, 0.5, 4000, 1e-9)  # 2000 s >> thermal time constant 100 s
i_ss, w_ss, T_ss = mot.steady_state(24.0, mot.p["tau_L0"], mot.p["T_amb0"])
rel = max(abs(mot.x[0] - i_ss) / abs(i_ss), abs(mot.x[1] - w_ss) / abs(w_ss), abs(mot.x[2] - T_ss) / T_ss)
check("analytic/dc_motor_steady_state", rel < 1e-3, rel_err=rel, T_ss_K=T_ss, sim_T_K=mot.x[2])

# 2c. HVAC 2R2C steady state with frozen disturbances
hv = HVACZone("h", rtol=1e-9, atol=1e-11)
hv.dist_override = {"T_out": 305.15, "n_occ": 0.0, "Q_sol": 0.0, "W_out": 0.012}
for _ in range(24 * 60):   # 10 days at 600 s
    hv.step({"u_cool": 0.3}, 600.0)
pp = hv.p
P_ss = -pp["COP0"] * pp["P_el_max"] * 0.3
M = np.array([[-(1 / pp["R_iw"] + 1 / pp["R_win"]), 1 / pp["R_iw"]],
              [1 / pp["R_iw"], -(1 / pp["R_iw"] + 1 / pp["R_wo"])]])
b = -np.array([305.15 / pp["R_win"] + P_ss, 305.15 / pp["R_wo"]])
Ti_ss, Tw_ss = np.linalg.solve(M, b)
err = max(abs(hv.x[0] - Ti_ss), abs(hv.x[1] - Tw_ss))
check("analytic/hvac_steady_state", err < 1e-3, abs_err_K=err, Ti_ss_K=Ti_ss)

# 2d. thermal process steady state
tp = run(ThermalProcess, {"u_h": 0.6, "u_c": 0.5}, 10.0, 2000, 1e-9)
T_ss, Tj_ss, _ = tp.steady_state(0.6, 0.5)
err = max(abs(tp.x[0] - T_ss), abs(tp.x[1] - Tj_ss))
check("analytic/thermal_process_steady_state", err < 1e-3, abs_err_K=err, T_ss_K=T_ss)

# 3. independent RK4 vs ground truth (identical parameters => oracle agreement)
for name, (cls, u, dt, n) in CASES.items():
    gt = cls("g", rtol=1e-10, atol=1e-12)
    x0 = gt.x.copy()
    nn = min(n, 200)
    for _ in range(nn):
        gt.step(u, dt)
    h = dt / 20 if name == "dc_motor" else dt / 4
    if name == "dc_motor":
        h = min(h, 2.0e-4)  # explicit RK4 stability: electrical time constant L/R = 2 ms
    _, xs = rk4_rollout(cls, x0, gt.effective_inputs(u), nn * dt, h, gt.p,
                        disturbance=lambda t, g=gt: cls.default_disturbance(g, t))
    scale = np.maximum(np.abs(gt.x), 1e-3)
    rel = float(np.max(np.abs(xs[-1] - gt.x) / scale))
    check(f"rk4_crosscheck/{name}", rel < 1e-4, rel_err=rel, rk4_step=h)

# 4. step-size independence under ZOH
for name, (cls, u, dt, n) in CASES.items():
    a = cls("a", rtol=1e-10, atol=1e-12)
    bb = cls("b", rtol=1e-10, atol=1e-12)
    for _ in range(50):
        a.step(u, dt)
        for _ in range(10):
            bb.step(u, dt / 10)
    rel = float(np.max(np.abs(a.x - bb.x) / np.maximum(np.abs(a.x), 1e-3)))
    check(f"step_independence/{name}", rel < 1e-6, rel_err=rel)

out = ROOT / "results" / "physics_validation"
out.mkdir(parents=True, exist_ok=True)
(out / "physics_validation.json").write_text(json.dumps({"failures": failures, "checks": results}, indent=2))
print(f"\n{len(results) - len(failures)}/{len(results)} checks passed -> {out / 'physics_validation.json'}")
sys.exit(1 if failures else 0)
