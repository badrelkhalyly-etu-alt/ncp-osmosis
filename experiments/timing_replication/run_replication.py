"""local-versus-remote control evaluation timing replication runner (pre-registered: timing replication protocol (docs/timing_replication_protocol.pdf)).
Order: A (primary semantics) -> B calibration (1 worker) -> B -> A step-legacy sensitivity. Hard cap 3600 s.
Outputs results/timing_replication/{A,B,A_legacy}/*.json, calibration_B.json, run_log.json."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from ncp_control.harness_timing import TimingCfg, run_timing  # noqa: E402

OUT = ncp_paths.ROOT / "results" / "timing_replication"
SEEDS = range(10, 20)
DELAYS = (0.02, 0.1)
LADDER = (5, 10, 20, 40, 60)
CAP_S = 3600.0
START_MARGIN_S = 100.0          # no new run is started later than CAP - margin (longest run ~ 90 s)
WORKERS = 4
T0 = time.time()
LOG = {"protocol": "timing replication protocol (docs/timing_replication_protocol.pdf)", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "cpu_load_samples": [], "phases": {}}


def cpu_load(tag):
    try:
        v = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                     "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\").PercentProcessorTime"],
                                    text=True, timeout=30).strip()
        LOG["cpu_load_samples"].append({"tag": tag, "t_s": round(time.time() - T0, 1), "cpu_pct": int(v)})
    except Exception as e:  # noqa: BLE001
        LOG["cpu_load_samples"].append({"tag": tag, "error": str(e)})


def one(item):
    name, cfg, deadline = item
    if time.time() > deadline:
        return {"name": name, "skipped_budget": True}
    t = time.time()
    r = run_timing(cfg)
    r["name"], r["wall_s"] = name, time.time() - t
    return r


def phase(label, tasks):
    d = OUT / label
    d.mkdir(parents=True, exist_ok=True)
    deadline = T0 + CAP_S - START_MARGIN_S
    done, skipped = 0, []
    t_ph = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(one, [(n, c, deadline) for n, c in tasks]):
            if r.get("skipped_budget"):
                skipped.append(r["name"])
                continue
            (d / f"{r['name']}.json").write_text(json.dumps(r, default=float))
            done += 1
    LOG["phases"][label] = {"planned": len(tasks), "completed": done, "skipped_budget": skipped,
                            "wall_s": round(time.time() - t_ph, 1)}
    print(label, LOG["phases"][label], flush=True)


def tasks(cal, local_N, semantics, include_c01, suffix=""):
    T = []
    for s in SEEDS:
        if include_c01:
            T.append((f"C01__local__s{s}", TimingCfg("C01", s, semantics=semantics, cal_p95_ms=cal)))
        T.append((f"C03__N{local_N}__s{s}", TimingCfg("C03", s, local_N=local_N, semantics=semantics, cal_p95_ms=cal)))
        for c in ("C04", "C05"):
            for dly in DELAYS:
                T.append((f"{c}__d{dly}__s{s}", TimingCfg(c, s, delay=dly, semantics=semantics, cal_p95_ms=cal)))
    # heaviest first for load balance
    T.sort(key=lambda x: (x[1].ctrl not in ("C04", "C05"), x[1].ctrl != "C03"))
    return T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tun = json.loads((ncp_paths.ROOT / "results" / "control_evaluation" / "tuning.json").read_text())
    cal_A = {int(k): v for k, v in tun["mpc_solve_ms_p95"]["water_tank"].items()}
    LOG["calibration_A"] = {"source": "results/control_evaluation/tuning.json (original amendment 1 calibration)", "p95_ms": cal_A, "local_N": 20}
    cpu_load("start")
    # ---------------- Analysis A (primary semantics, N = 20, original calibration)
    phase("A", tasks(cal_A, 20, "at_availability", True))
    cpu_load("after_A")
    # ---------------- Analysis B calibration: 1 worker, tuning seed 100, no other experiment running
    cal = {"seed": 100, "workers": 1, "per_N": {}}
    cpu_load("calibration_start")
    for N in LADDER:
        if time.time() > T0 + CAP_S - START_MARGIN_S:
            cal["incomplete"] = True
            break
        r = run_timing(TimingCfg("C03", 100, local_N=N, semantics="step_legacy", cal_p95_ms={}))
        cal["per_N"][N] = r["measured_ms"]
        cpu_load(f"calibration_N{N}")
    p95_B = {N: v["wall_p95"] for N, v in cal["per_N"].items()}
    feas = [N for N in LADDER if N in p95_B and 50.0 * p95_B[N] / 1e3 <= 0.8 * 0.5 * 1.0]
    N_B = max(feas) if feas else None
    cal["p95_wall_ms"], cal["rule"], cal["N_B"] = p95_B, "largest N with 50*p95 <= 0.8*0.5*Tc", N_B
    (OUT / "calibration_B.json").write_text(json.dumps(cal, indent=1))
    LOG["calibration_B"] = {"p95_wall_ms": p95_B, "N_B": N_B}
    print("calibration B", p95_B, "N_B =", N_B, flush=True)
    # ---------------- Analysis B (primary semantics, revised horizon rule, new calibration)
    if N_B is not None and 60 in p95_B:
        phase("B", tasks(p95_B, N_B, "at_availability", False))
    else:
        LOG["phases"]["B"] = {"not_run": "no feasible horizon or calibration incomplete"}
    cpu_load("after_B")
    # ---------------- Analysis A sensitivity: step-legacy semantics
    phase("A_legacy", tasks(cal_A, 20, "step_legacy", False))
    cpu_load("end")
    LOG["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG["total_wall_s"] = round(time.time() - T0, 1)
    LOG["cap_s"] = CAP_S
    (OUT / "run_log.json").write_text(json.dumps(LOG, indent=1, default=float))
    print(json.dumps({k: LOG[k] for k in ("phases", "total_wall_s")}, indent=1, default=float))


if __name__ == "__main__":
    main()
