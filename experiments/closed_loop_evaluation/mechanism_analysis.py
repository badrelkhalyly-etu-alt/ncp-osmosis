"""mechanism-level analysis: aggregate the shadow diagnostics -> results/mechanism_analysis/shadow_summary.{json,md}. EXPLORATORY.

Each epoch snapshot is a counterfactual single-epoch comparison: every method starts from the same
reference placement on the same frozen snapshot. Groups = (scenario, number of objects); 3 seeds each.
Non-interference check: the shadow runs must reproduce the closed-loop evaluation B03 runs exactly (same migrations,
exchanges and violation steps).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

D = ncp_paths.ROOT / "results" / "mechanism_analysis"
G8 = ncp_paths.ROOT / "results" / "closed_loop_evaluation"
METHODS = ("B01", "B02", "B03", "B07", "B07s", "B08")


def main():
    groups = defaultdict(list)
    consistency = []
    for f in sorted(D.glob("shadow__*.json")):
        r = json.loads(f.read_text())
        groups[(r["scenario"], r["objects"])].append(r)
        if r["objects"] == 6:
            g = json.loads((G8 / f"{r['scenario']}__B03__s{r['seed']}.json").read_text())
            consistency.append(all(r["loop_summary"][k] == g[k] for k in ("migrations", "exchanges", "violations_steps")))
    out = {"non_interference_identical_to_gate8": f"{sum(consistency)}/{len(consistency)}", "groups": {}}
    lines = ["# mechanism-level analysis — shadow mechanism diagnostics (EXPLORATORY)", "",
             f"Non-interference: shadow trajectories identical to closed-loop evaluation B03 runs in {out['non_interference_identical_to_gate8']} runs.",
             "Per-epoch counterfactual comparison on the frozen snapshots actually seen by the B03 trajectory.", ""]
    for (scen, n), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        ep = [e for r in rs for e in r["epochs"] if "error" not in e]
        errs = sum(1 for r in rs for e in r["epochs"] if "error" in e)
        rej = Counter()
        for e in ep:
            rej.update(e["R1"]["rejections"])
        xlog = [x for e in ep for x in e["R1"]["exchange_log"]]
        g = {"seeds": len(rs), "epochs": len(ep), "diag_errors": errs,
             "contention_share": float(np.mean([e["contention"] for e in ep])),
             "ve_demand_over_capacity_mean": float(np.mean([e["ve_demand_cpu"] / e["ve_capacity_cpu"] for e in ep])),
             "urgent_mean": float(np.mean([e["urgent"] for e in ep])),
             "B01_inverted_gne_share": float(np.mean([e["B01_inverted_gne"] for e in ep])),
             "B01_equals_B03_share": float(np.mean([e["B01_eq_B03"] for e in ep])),
             "R1_epochs_with_exchange_share": float(np.mean([e["R1"]["exchanges"] > 0 for e in ep])),
             "R1_exchanges_total": int(sum(e["R1"]["exchanges"] for e in ep)),
             "R1_candidate_rejections": dict(rej),
             "R1_exchange_individually_rational": int(sum(x["individually_rational"] for x in xlog)),
             "R1_phi_gain_vs_B02_mean": float(np.mean([e["R1"]["phi_gain_vs_B02"] for e in ep])),
             "B03_migration_cost_mean": float(np.mean([e["B03_migration_cost"] for e in ep]))}
        for m in METHODS:
            g[m] = {k: float(np.mean([e[m][k] for e in ep])) for k in ("gap", "risk_weighted_latency", "critical_mean_Lt",
                                                                       "migrations", "swappable_inversions")}
            g[m]["optimal_share"] = float(np.mean([e[m]["gap"] < 1e-9 for e in ep]))
        out["groups"][f"{scen}/n{n}"] = g
        lines += [f"## {scen}, {n} objects ({len(rs)} seeds, {len(ep)} epochs, {errs} diagnostic errors)", "",
                  f"- VE contention (demand of agents whose best option is VE > VE capacity): {g['contention_share']:.2f} of epochs; "
                  f"mean demand/capacity {g['ve_demand_over_capacity_mean']:.2f}; urgent agents per epoch {g['urgent_mean']:.2f}",
                  f"- B01 (original game) profile is a priority-inverted GNE of the risk-aware game: {g['B01_inverted_gne_share']:.2f} of epochs; "
                  f"B01 = B03: {g['B01_equals_B03_share']:.2f}",
                  f"- R1: exchanges in {g['R1_epochs_with_exchange_share']:.2f} of epochs ({g['R1_exchanges_total']} total); "
                  f"individually rational {g['R1_exchange_individually_rational']}; mean Phi gain over B02 {g['R1_phi_gain_vs_B02_mean']:.4f}; "
                  f"candidate rejections {dict(rej)}", "",
                  "| method | Phi gap | optimal share | risk-weighted latency | critical Lt | migrations | swappable inversions |",
                  "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            x = g[m]
            lines.append(f"| {m} | {x['gap']:.4f} | {x['optimal_share']:.2f} | {x['risk_weighted_latency']:.4f} | "
                         f"{x['critical_mean_Lt']:.4f} | {x['migrations']:.2f} | {x['swappable_inversions']:.2f} |")
        lines.append("")
    (D / "shadow_summary.json").write_text(json.dumps(out, indent=1))
    (D / "shadow_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
