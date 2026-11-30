"""local-versus-remote control evaluation step 1 (tuning seeds 100-102 ONLY): PI grid tuning (C01) and the local-MPC horizon calibration (C03)
under edge compute budgets. Output results/control_evaluation/tuning.json. Pre-specified in docs/control_evaluation_protocol.pdf section 5."""
import itertools
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from ncp_control import RunCfg, run  # noqa: E402

TUNE_SEEDS = (100, 101, 102)
GRID = {"water_tank": list(itertools.product((0.5, 1, 2, 4, 8, 16, 32, 64), (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0))),
        "hvac": list(itertools.product((0.1, 0.3, 1, 3), (5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3)))}   # amendment 2
LADDER = {"water_tank": (5, 10, 20, 40, 60), "hvac": (6, 12, 24, 48, 96, 144)}
WORKERS = int(__import__("os").environ.get("NCP_WORKERS", "3"))
PERIOD = {"water_tank": 1.0, "hvac": 300.0}


def score(task):
    system, g = task
    vals = []
    for s in TUNE_SEEDS:
        r = run(RunCfg(system, "C01", "disturbed", s, gains=g))
        vals.append(r["iae"] + 0.1 * r["tv_u"] if system == "water_tank" else r["energy_kWh"] + 10.0 * r["comfort_Kh"])
    return system, g, float(np.mean(vals))


def calib(task):
    system, N, gains = task
    r = run(RunCfg(system, "C03", "disturbed", 100, gains=gains, local_N=N, sigma_edge=0.0))
    return system, N, r["compute_ms"]["local_p95"], r["compute_ms"]["local_max"]


def main():
    out = {"host": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(score, [(s, g) for s in GRID for g in GRID[s]]))
    best = {}
    for s in GRID:
        rs = sorted([r for r in res if r[0] == s], key=lambda r: r[2])
        best[s] = rs[0][1]
        out[f"pi_grid_{s}"] = [{"kp": r[1][0], "ki": r[1][1], "objective": r[2]} for r in rs]
    out["pi_best"] = {s: {"kp": g[0], "ki": g[1]} for s, g in best.items()}
    prev = ncp_paths.ROOT / "results" / "control_evaluation" / "tuning_initial_grid.json"
    if prev.exists():                       # amendment 2: keep the amendment 1 solve-time calibration (protocol amendment)
        pj = json.loads(prev.read_text())
        out["mpc_solve_ms_p95"], out["mpc_solve_ms_max"] = pj["mpc_solve_ms_p95"], pj["mpc_solve_ms_max"]
        out["calibration_source"] = "tuning_initial_grid.json"
    else:
        with ProcessPoolExecutor(WORKERS) as ex:
            cal = list(ex.map(calib, [(s, N, best[s]) for s in LADDER for N in LADDER[s]]))
        out["mpc_solve_ms_p95"] = {s: {str(N): p for (ss, N, p, mx) in cal if ss == s} for s in LADDER}
        out["mpc_solve_ms_max"] = {s: {str(N): mx for (ss, N, p, mx) in cal if ss == s} for s in LADDER}
    sel = {}
    for s in LADDER:
        sel[s] = {}
        for sigma in (1.0, 50.0, 500.0):
            feas = [N for N in LADDER[s] if sigma * out["mpc_solve_ms_p95"][s][str(N)] / 1e3 <= 0.5 * PERIOD[s]]
            sel[s][str(sigma)] = max(feas) if feas else None
    out["local_N_by_sigma"] = sel
    (ncp_paths.ROOT / "results" / "control_evaluation" / "tuning.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("pi_best", "mpc_solve_ms_p95", "local_N_by_sigma")}, indent=1))


if __name__ == "__main__":
    main()
