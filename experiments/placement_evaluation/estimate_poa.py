"""mathematical formalization - EXPLORATORY empirical Price of Anarchy / Stability on small random instances.

No PoA bound is claimed (proofs/formalization_audit.pdf, item PoA). Social cost = sum_i J_i.
For each instance we enumerate ALL feasible profiles (brute force), find every pure GNE
(feasible-deviation exploitability == 0), and report:
  PoA_hat = max_GNE SC / OPT,  PoS_hat = min_GNE SC / OPT,  ratio of the protocol's outcome.
Instance distribution: nash_engine.random_instances (synthetic, not a workload model).
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

from nash_engine import conflict_free_rounds, random_game  # noqa: E402


def analyse(g):
    best, gne = None, []
    for prof in itertools.product(*[range(len(a.strategies)) for a in g.agents]):
        prof = list(prof)
        if not g.feasible(prof):
            continue
        sc = g.social_cost(prof)
        best = sc if best is None else min(best, sc)
        if g.exploitability(prof) <= 1e-9:
            gne.append(sc)
    res = conflict_free_rounds(g, g.all_local_profile(), eps=1e-9)
    return best, gne, g.social_cost(res.profile)


def main(seeds=40):
    rows = []
    t0 = time.time()
    for n, K in [(3, 2), (4, 2), (4, 3), (5, 2)]:
        for seed in range(seeds):
            g = random_game(n, K, seed=10_000 * n + 100 * K + seed, max_replicas=1)
            opt, gne, proto = analyse(g)
            rows.append({"n": n, "K": K, "seed": seed, "opt": opt, "n_gne": len(gne),
                         "poa": max(gne) / opt, "pos": min(gne) / opt, "protocol_ratio": proto / opt})
    summary = {}
    for n, K in sorted({(r["n"], r["K"]) for r in rows}):
        sub = [r for r in rows if r["n"] == n and r["K"] == K]
        summary[f"n{n}_K{K}"] = {k: {"mean": float(np.mean([r[k] for r in sub])),
                                     "max": float(np.max([r[k] for r in sub]))}
                                 for k in ("poa", "pos", "protocol_ratio", "n_gne")}
    out = ncp_paths.ROOT / "results" / "formalization_checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "poa_empirical.json").write_text(json.dumps(
        {"status": "EXPLORATORY", "runtime_s": time.time() - t0, "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
