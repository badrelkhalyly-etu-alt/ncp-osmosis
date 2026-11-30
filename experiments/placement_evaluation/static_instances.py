"""risk-aware placement evaluation experiment E1 (EXPLORATORY): static single-epoch comparison on random synthetic instances.

Methods (risk-aware placement evaluation numbering, distinct from the original research specification B01-B18):
  B01 original theta-weighted NCP game (selfish own cost), sequential BR from the reference placement
  B02 risk-aware marginal-contribution game, unilateral BR only
  B03 B02 + R1 bilateral exchanges (policy RM, time guard)
  B06 greedy earliest-deadline-first        B07 priority-based preemptive (pressure descending)
  B08 centralised exact MILP (HiGHS)        B09 exhaustive enumeration (small N only)
B04/B05 (R3 reservation) are multi-epoch and evaluated in experiments/coordination_evaluation/multi_epoch_reservation.py.
Outputs results/risk_aware_placement/static/*.json and summary.txt.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from nash_engine.risk_game import (is_exchange_stable, is_unilateral_stable, metrics, run_b01,  # noqa: E402
                                   run_exhaustive, run_greedy, run_milp, run_r1, swappable_inversions)
from nash_engine.risk_instances import random_instance  # noqa: E402

METHODS = ("B01", "B02", "B03", "B06", "B07", "B08")


def solve_all(inst):
    out = {}
    for name, f in (("B01", lambda: run_b01(inst)), ("B02", lambda: run_r1(inst, exchanges=False)),
                    ("B03", lambda: run_r1(inst)), ("B06", lambda: run_greedy(inst, "edf")),
                    ("B07", lambda: run_greedy(inst, "priority")), ("B08", lambda: run_milp(inst, time_limit=120))):
        t = time.perf_counter()
        r = f()
        out[name] = (r, time.perf_counter() - t)
    return out


def one(task):
    N, seed, mode, coeffs, classify = task
    rng = np.random.default_rng(seed)
    inst = random_instance(rng, N=N, coeffs=coeffs)
    sols = solve_all(inst)
    opt = None
    rec = {"N": N, "seed": seed, "mode": mode, "coeffs": coeffs, "n_critical": int((inst.pi >= 0.6).sum())}
    if mode == "exhaustive":
        ex = run_exhaustive(inst)
        opt = ex["opt_phi"]
        rec["B09"] = {**metrics(inst, ex["opt_profile"], opt), "seconds": ex["seconds"]}
        rec["n_feasible_profiles"] = ex["n_feasible"]
        if classify:
            us, xs, inv_us, gaps_us, gaps_xs = 0, 0, 0, [], []
            for p, v in zip(ex["profiles"], ex["phi"]):
                if is_unilateral_stable(inst, p):
                    us += 1; gaps_us.append(v / opt - 1)
                    inv_us += swappable_inversions(inst, p) > 0
                    if is_exchange_stable(inst, p):
                        xs += 1; gaps_xs.append(v / opt - 1)
            rec["classification"] = {"n_unilateral_stable": us, "n_exchange_stable": xs,
                                     "n_unilateral_stable_with_inversion": int(inv_us),
                                     "worst_gap_unilateral_stable": float(max(gaps_us)),
                                     "worst_gap_exchange_stable": float(max(gaps_xs))}
    else:
        opt = sols["B08"][0].phi
        rec["milp_status"] = sols["B08"][0].rejected_exchanges
    for name, (r, sec) in sols.items():
        rec[name] = {**metrics(inst, r.profile, opt), "seconds": sec, "exchanges": r.exchanges,
                     "unilateral_moves": r.unilateral_moves, "evaluations": r.evaluations}
        if name == "B03" and r.exchange_log:
            rec[name]["exchange_ir"] = sum(x["individually_rational"] for x in r.exchange_log)
            rec[name]["exchange_compensable"] = sum(x["compensable"] for x in r.exchange_log)
    return rec


def summarise(recs, methods):
    rows = {}
    for m in methods:
        rs = [r[m] for r in recs if m in r]
        if not rs:
            continue
        g = np.array([x["gap"] for x in rs])
        rows[m] = {"n": len(rs), "mean_gap": float(g.mean()), "p95_gap": float(np.quantile(g, 0.95)),
                   "max_gap": float(g.max()), "frac_optimal": float(np.mean(g < 1e-9)),
                   "mean_inversions": float(np.mean([x["swappable_inversions"] for x in rs])),
                   "frac_with_inversion": float(np.mean([x["swappable_inversions"] > 0 for x in rs])),
                   "critical_mean_Lt": float(np.mean([x["critical_mean_Lt"] for x in rs])),
                   "risk_weighted_latency": float(np.mean([x["risk_weighted_latency"] for x in rs])),
                   "migrations": float(np.mean([x["migrations"] for x in rs])),
                   "energy": float(np.mean([x["energy"] for x in rs])),
                   "deadline_violations": int(sum(x["deadline_violations"] for x in rs)),
                   "infeasible": int(sum(not x["feasible"] for x in rs)),
                   "seconds_mean": float(np.mean([x["seconds"] for x in rs])),
                   "exchanges_mean": float(np.mean([x.get("exchanges", 0) for x in rs]))}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-inst", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = ncp_paths.ROOT / "results" / "risk_aware_placement" / "static"
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for N in (4, 5, 6, 7, 8):
        tasks += [(N, 10_000 * N + s, "exhaustive", {}, N <= 6) for s in range(a.n_inst)]
    for N in (12, 16, 24):
        tasks += [(N, 10_000 * N + s, "milp", {}, False) for s in range(a.n_inst // 2)]
    for lam in (0.0, 0.3, 1.0):
        for mu in (0.0, 0.5, 2.0):
            tasks += [(6, 900_000 + s, "exhaustive", {"lam": lam, "mu": mu}, False) for s in range(a.n_inst // 2)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(one, tasks, chunksize=4))
    (out / "records.json").write_text(json.dumps(recs, default=float))
    groups = {}
    for r in recs:
        key = f"{r['mode']}/N={r['N']}" if not r["coeffs"] else f"sens/N=6/lam={r['coeffs']['lam']}/mu={r['coeffs']['mu']}"
        groups.setdefault(key, []).append(r)
    summ = {k: summarise(v, METHODS + ("B09",)) for k, v in groups.items()}
    cls = {k: {q: float(np.mean([r["classification"][q] for r in v])) for q in v[0]["classification"]}
           for k, v in groups.items() if "classification" in v[0]}
    # conditions where B03 offers no advantage over B07 (priority) or is not optimal
    cond = {}
    for k, v in groups.items():
        cond[k] = {"B03_not_better_than_B07_phi": float(np.mean([r["B03"]["phi"] >= r["B07"]["phi"] - 1e-12 for r in v])),
                   "B03_more_critical_latency_than_B07": float(np.mean([r["B03"]["critical_mean_Lt"] > r["B07"]["critical_mean_Lt"] + 1e-9 for r in v])),
                   "B03_suboptimal": float(np.mean([r["B03"]["gap"] > 1e-9 for r in v])),
                   "B03_exchange_individually_rational": int(sum(r["B03"].get("exchange_ir", 0) for r in v)),
                   "B03_exchange_compensable": int(sum(r["B03"].get("exchange_compensable", 0) for r in v)),
                   "B03_exchanges_total": int(sum(r["B03"]["exchanges"] for r in v))}
    (out / "summary.json").write_text(json.dumps({"status": "EXPLORATORY", "seconds": time.time() - t0,
                                                  "summary": summ, "classification": cls, "conditions": cond}, indent=1))
    lines = ["# risk-aware placement evaluation E1 — static comparison (EXPLORATORY, random synthetic instances)", "",
             "gap = Phi/Phi* - 1 (Phi* from B09 exhaustive or B08 MILP). Inversions = swappable priority inversions.", ""]
    for k, rows in summ.items():
        lines += [f"## {k} (n = {len(groups[k])})", "",
                  "| method | mean gap | p95 gap | max gap | optimal | inversions (mean / share>0) | critical Lt | migrations | energy | exch. | s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, x in rows.items():
            lines.append(f"| {m} | {x['mean_gap']:.4f} | {x['p95_gap']:.3f} | {x['max_gap']:.3f} | {x['frac_optimal']:.2f} | "
                         f"{x['mean_inversions']:.2f} / {x['frac_with_inversion']:.2f} | {x['critical_mean_Lt']:.3f} | "
                         f"{x['migrations']:.2f} | {x['energy']:.2f} | {x['exchanges_mean']:.2f} | {x['seconds_mean']:.3f} |")
        if k in cls:
            c = cls[k]
            lines += ["", f"Equilibrium classification (means per instance): unilateral-stable (GNE) {c['n_unilateral_stable']:.1f}, "
                          f"of which with a swappable inversion {c['n_unilateral_stable_with_inversion']:.1f}; exchange-stable "
                          f"{c['n_exchange_stable']:.1f}; worst GNE gap {c['worst_gap_unilateral_stable']:.3f}; worst exchange-stable gap "
                          f"{c['worst_gap_exchange_stable']:.3f}."]
        cd = cond[k]
        lines += ["", f"Failure/no-advantage conditions: B03 Phi >= B07 Phi in {cd['B03_not_better_than_B07_phi']:.2f} of instances; "
                      f"B03 critical latency > B07 in {cd['B03_more_critical_latency_than_B07']:.2f}; B03 suboptimal in "
                      f"{cd['B03_suboptimal']:.2f}; exchanges individually rational {cd['B03_exchange_individually_rational']}/"
                      f"{cd['B03_exchanges_total']}, compensable {cd['B03_exchange_compensable']}/{cd['B03_exchanges_total']}.", ""]
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:60]))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
