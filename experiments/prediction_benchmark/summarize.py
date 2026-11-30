"""Summarise physical prediction benchmark results into results/prediction_benchmark/<profile>/summary.{md,json} (EXPLORATORY).

Exploratory H5-style comparison: for each system x regime x split, the best non-oracle PINN
variant (P09/P10) vs the best non-oracle, non-PINN predictor on monitored-variable RMSE,
paired by test trajectory (same trajectories), exact two-sided Wilcoxon signed-rank test and
Holm correction across the 32 comparisons. n = 6 trajectories per split => low power; these
p-values are descriptive only and NOT confirmatory (protocol not frozen, a confirmatory study (not conducted)).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

MON = {"water_tank": "h", "dc_motor": "T_w", "hvac": "T_in", "thermal_process": "T"}
UNIT = {"water_tank": "m", "dc_motor": "K", "hvac": "K", "thermal_process": "K"}


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    m = len(pvals)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * pvals[i]))
        adj[i] = running
    return adj


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    a = ap.parse_args()
    d = ncp_paths.ROOT / "results" / "prediction_benchmark" / a.profile
    lines = [f"# physical prediction benchmark summary — profile `{a.profile}` (EXPLORATORY, not confirmatory)", "",
             "RMSE: monitored variable vs noise-free counterfactual truth, mean over test trajectories [95% bootstrap CI over trajectories].",
             "cov90: empirical coverage of the 90% conformal interval vs noisy observations. Rec/Prec/FAR: conservative (upper-bound) event detection.",
             "Lead: median early-warning margin (true crossing time minus predicted conservative crossing time) for detected events; negative = late.",
             "P11 is an ORACLE (true state & parameters), not deployable.", ""]
    comps, out = [], {}
    dec = {}
    if (d / "decision_benchmark.json").exists():
        dec = json.loads((d / "decision_benchmark.json").read_text())["results"]
    for f in sorted(d.glob("*_[ABCD].json")):
        r = json.loads(f.read_text())
        system, regime = r["system"], r["regime"]
        v = MON[system]
        for split in ("test_id", "test_ood"):
            lines += [f"## {system} / regime {regime} / {split}", "",
                      f"| code | predictor | RMSE {v} [{UNIT[system]}] | cov90 | calib.err | Rec | Prec | FAR | Lead [s] | ms/window | train [s] | params |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            per = {}
            for code, rec in r["predictors"].items():
                if "error" in rec:
                    lines.append(f"| {code} | {rec['name']} | FAILED: {rec['error'][:60]} |||||||||| ")
                    continue
                m = rec[split]
                ci = m[f"rmse_{v}_traj_ci95"]
                ev = m["event_conservative"]
                lines.append(
                    f"| {code} | {rec['name']}{' (ORACLE)' if rec['oracle'] else ''} | {m[f'rmse_{v}_traj_mean']:.4g} [{ci[0]:.3g}, {ci[1]:.3g}] | "
                    f"{m['coverage_obs']['0.1']:.2f} | {m['calibration_error_obs']:.3f} | {ev['recall']:.2f} | {ev['precision']:.2f} | "
                    f"{ev['false_alarm_rate']:.2f} | {m['early_warning_margin_s']['median']:.3g} | "
                    f"{m['latency_batched_ms_per_window']:.3g} | {m['train_seconds']:.3g} | {m['n_params']} |")
                if not rec["oracle"] and f"rmse_{v}_per_traj" in m:
                    per[code] = np.array(m[f"rmse_{v}_per_traj"])
            lines.append("")
            key = f"{system}/{regime}/{split}"
            if key in dec:
                lines += ["Decision-aware (same PIOP + admissibility + game; reference = truth-informed decisions):", "",
                          "| code | R MAE | Π rank corr | false emerg. | missed emerg. (true) | unsafe admissions | over-restrictions | placement agreement |",
                          "|---|---|---|---|---|---|---|---|"]
                for code, x in dec[key].items():
                    rc = x["pi_rank_corr_mean"]
                    lines.append(f"| {code} | {x['R_mae']:.3f} | {rc if rc is None else round(rc, 2)} | {x['false_emergency']} | "
                                 f"{x['missed_emergency']} ({x['n_true_emergency']}) | {x['unsafe_admissions']} | {x['over_restrictions']} | "
                                 f"{x['placement_agreement_with_truth']:.2f} |")
                lines.append("")
            pinn = {c: x for c, x in per.items() if c in ("P09", "P10")}
            other = {c: x for c, x in per.items() if c not in ("P09", "P10")}
            if pinn and other:
                bp = min(pinn, key=lambda c: pinn[c].mean())
                bo = min(other, key=lambda c: other[c].mean())
                diff = pinn[bp] - other[bo]
                p = float(wilcoxon(pinn[bp], other[bo]).pvalue) if np.any(diff != 0) else 1.0
                comps.append({"key": key, "best_pinn": bp, "best_other": bo, "rmse_pinn": float(pinn[bp].mean()),
                              "rmse_other": float(other[bo].mean()), "mean_diff": float(diff.mean()),
                              "n_traj": int(len(diff)), "p_wilcoxon": p})
    if comps:
        adj = holm(np.array([c["p_wilcoxon"] for c in comps]))
        for c, pa in zip(comps, adj):
            c["p_holm"] = float(pa)
        lines += ["## Exploratory PINN vs best non-PINN (monitored RMSE, paired by trajectory, Wilcoxon, Holm over all rows)", "",
                  "| system/regime/split | best PINN | RMSE | best other | RMSE | PINN − other | p | p_Holm |", "|---|---|---|---|---|---|---|---|"]
        for c in comps:
            lines.append(f"| {c['key']} | {c['best_pinn']} | {c['rmse_pinn']:.4g} | {c['best_other']} | {c['rmse_other']:.4g} | "
                         f"{c['mean_diff']:+.3g} | {c['p_wilcoxon']:.3f} | {c['p_holm']:.3f} |")
        wins = sum(c["mean_diff"] < 0 for c in comps)
        sig = sum(c["mean_diff"] < 0 and c["p_holm"] < 0.05 for c in comps)
        lines += ["", f"PINN variant has lower mean RMSE in {wins}/{len(comps)} cells; significant after Holm in {sig}/{len(comps)} "
                      f"(n = 6 trajectories per cell: minimum attainable exact two-sided p = 0.031)."]
    out["comparisons"] = comps
    (d / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
