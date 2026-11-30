"""mechanism-level analysis — mechanism-level SHADOW diagnostics (EXPLORATORY; no new placement algorithm).

The closed loop runs exactly as in closed-loop evaluation with the B03 decision (or B01) driving the trajectory. At every
epoch the FROZEN snapshot (RiskInstance) actually seen by the decision engine is evaluated OFFLINE by all
methods (B01, B02, B03, B07, B07s, B08 MILP optimum). Their alternative decisions are recorded, NOT applied.
The trajectory decisions are unchanged.

Per epoch it records:
- contention: CPU demand of agents whose best admissible option is a VE node, against VE capacity;
- urgent agents (pi >= 0.5) and their admissible tiers;
- priority inversion in each method's profile (swappable inversions);
- whether B01's profile is a priority-inverted GNE of the risk-aware game (unilateral-stable for Phi,
  with a swappable inversion);
- R1 activity: exchanges accepted, candidate rejections by reason, Phi gain, and the migration share of
  the exchange cost;
- Phi gap to the optimum, risk-weighted latency, critical-agent latency and migrations for each method.

Scenarios: the closed-loop evaluation scenarios (same seeds) plus a CONTENTION SWEEP with more objects on the same
infrastructure (12 and 18 objects). The sweep is practically motivated: edge consolidation, where several
control loops share a small edge node. It is reported whatever its outcome.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from nash_engine.baselines_extra import run_priority_sticky  # noqa: E402
from nash_engine.risk_game import (is_unilateral_stable, metrics, run_b01, run_greedy, run_milp, run_r1,  # noqa: E402
                                   swappable_inversions)
from osmotic_orchestrator import ClosedLoop, LoopConfig  # noqa: E402

BASE_OBJ = (("tank", "water_tank"), ("motor", "dc_motor"), ("proc", "thermal_process"))


def objects(mult):
    """Same ordering as closed-loop evaluation (LoopConfig default for mult = 1): all tanks, then motors, then processes."""
    return tuple((f"{p}{k + 1}", s) for p, s in BASE_OBJ for k in range(2 * mult))


def diag_epoch(inst):
    N = inst.N
    ve = [k + 1 for k in range(inst.K) if inst.net[0, k] < 0.1]            # VE columns (rtt 20 ms)
    lt_best = []
    for i in range(N):
        best = min(np.flatnonzero(inst.adm[i]), key=lambda s: (inst.L_pe[i] if s == 0 else inst.net[i, s - 1]) / inst.D[i])
        lt_best.append(best)
    want_ve = np.isin(lt_best, ve)
    ve_cap = inst.C[[s - 1 for s in ve], 0].sum()
    out = {"N": N, "urgent": int((inst.pi >= 0.5).sum()), "ve_demand_cpu": float(inst.d[want_ve, 0].sum()),
           "ve_capacity_cpu": float(ve_cap), "contention": bool(inst.d[want_ve, 0].sum() > ve_cap + 1e-9),
           "urgent_ve_admissible": int(((inst.pi >= 0.5) & inst.adm[:, ve].any(1)).sum())}
    sols = {"B01": run_b01(inst), "B02": run_r1(inst, exchanges=False), "B03": run_r1(inst),
            "B07": run_greedy(inst, "priority"), "B07s": run_priority_sticky(inst), "B08": run_milp(inst, time_limit=30)}
    opt = sols["B08"].phi
    for m, r in sols.items():
        mm = metrics(inst, r.profile, opt)
        out[m] = {k: mm[k] for k in ("phi", "gap", "risk_weighted_latency", "critical_mean_Lt", "migrations",
                                     "swappable_inversions")}
    b01 = sols["B01"].profile
    out["B01_inverted_gne"] = bool(is_unilateral_stable(inst, b01) and swappable_inversions(inst, b01) > 0)
    out["B01_eq_B03"] = bool(np.array_equal(b01, sols["B03"].profile))
    r3 = sols["B03"]
    out["R1"] = {"exchanges": r3.exchanges, "rejections": dict(r3.rejected_exchanges),
                 "phi_gain_vs_B02": float(sols["B02"].phi - r3.phi),
                 "exchange_log": [{"dphi": x["dphi"], "dLt_i": x["dLt_i"], "dLt_j": x["dLt_j"],
                                   "individually_rational": x["individually_rational"]} for x in r3.exchange_log]}
    # migration share of B03's accepted moves relative to the reference: mu * sum M
    out["B03_migration_cost"] = float(inst.mu * inst.M[np.arange(N), r3.profile].sum())
    out["B07s_preemptions"] = sols["B07s"].rejected_exchanges.get("preemptions", 0)
    return out


def run(task):
    scen, mult, seed, duration, driver = task
    import torch
    torch.set_num_threads(1)
    cfg = LoopConfig(objects=objects(mult), method=driver, seed=seed, duration=duration)
    if scen == "nominal":
        cfg = replace(cfg, regime="A", dist_mult=1.0)
    elif scen == "disturbed":
        cfg = replace(cfg, regime="B", dist_mult=2.0)
    elif scen == "node_failure":
        cfg = replace(cfg, regime="B", dist_mult=2.0, node_failure=("vf1", 0.4 * duration))
    loop = ClosedLoop(cfg)
    rows = []
    orig = loop._decide

    def shadow(inst, now):
        p, nex = orig(inst, now)
        try:
            rows.append({"t": now, **diag_epoch(inst)})
        except Exception as e:  # diagnostics must never alter the run
            rows.append({"t": now, "error": repr(e)})
        return p, nex
    loop._decide = shadow
    t0 = time.time()
    summ = loop.run()
    return {"scenario": scen, "objects": len(cfg.objects), "seed": seed, "driver": driver, "wall_s": time.time() - t0,
            "loop_summary": {k: summ[k] for k in ("migrations", "exchanges", "emergency_fallbacks", "violations_steps",
                                                  "commit_failures")}, "epochs": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tasks = [(s, 1, seed, 600.0, "B03") for s in ("nominal", "disturbed", "node_failure") for seed in range(a.seeds)]
    tasks += [(s, m, seed, 300.0, "B03") for s in ("disturbed",) for m in (2, 3) for seed in range(a.seeds)]
    out = ncp_paths.ROOT / "results" / "mechanism_analysis"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run, tasks):
            name = f"shadow__{r['scenario']}__n{r['objects']}__s{r['seed']}.json"
            (out / name).write_text(json.dumps(r, default=float))
            print(name, f"{r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
