"""Run closed-loop NCP-Osmosis scenarios (integration study demonstration, closed-loop evaluation exploratory experiments).

Scenarios (subset of the original research specification S01-S20, synthetic infrastructure). Plants use regime-B parameter
uncertainty (+-20 %) except `nominal`; dist = multiplier of the dataset's disturbance-event magnitudes:
  nominal       regime A (nominal parameters), dist 1
  disturbed     regime B, dist 2
  stress        regime B, dist 3
  node_failure  regime B, dist 2, fog node vf1 crashes at 40 % of the run
  degraded_net  regime B, dist 2, VE/VF round-trip latency x4
Outputs results/<out>/<scenario>__<method>__s<seed>.json. EXPLORATORY.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from osmotic_orchestrator import ClosedLoop, LoopConfig  # noqa: E402
from osmotic_orchestrator.closed_loop import DEFAULT_NODES  # noqa: E402


def scenario_cfg(name, method, seed, duration, distributed):
    base = LoopConfig(method=method, seed=seed, duration=duration, distributed=distributed)
    if name == "nominal":
        return replace(base, regime="A", dist_mult=1.0)
    if name == "disturbed":
        return replace(base, regime="B", dist_mult=2.0)
    if name == "stress":
        return replace(base, regime="B", dist_mult=3.0)
    if name == "node_failure":
        return replace(base, regime="B", dist_mult=2.0, node_failure=("vf1", 0.4 * duration))
    if name == "degraded_net":
        return replace(base, regime="B", dist_mult=2.0, nodes=tuple(replace(n, rtt=4 * n.rtt) for n in DEFAULT_NODES))
    raise ValueError(name)


def one(task):
    scen, method, seed, duration, distributed, out = task
    import torch
    torch.set_num_threads(1)
    t = time.time()
    r = ClosedLoop(scenario_cfg(scen, method, seed, duration, distributed)).run()
    r["scenario"], r["method"], r["seed"] = scen, method, seed
    p = Path(out) / f"{scen}__{method}{'_dist' if distributed else ''}__s{seed}.json"
    p.write_text(json.dumps(r, indent=1, default=str))
    return p.name, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["nominal", "disturbed", "stress", "node_failure", "degraded_net"])
    ap.add_argument("--methods", nargs="+", default=["local", "static_ve", "static_vf", "B01", "B03", "B05", "B07"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--distributed", action="store_true")
    ap.add_argument("--out", default="results/closed_loop_evaluation")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = ncp_paths.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, m, seed, a.duration, a.distributed, str(out)) for s in a.scenarios for m in a.methods
             for seed in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, sec in ex.map(one, tasks):
            print(f"{name} {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
