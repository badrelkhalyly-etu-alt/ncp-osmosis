"""local-versus-remote control evaluation timing-integrity audit (READ-ONLY post-hoc analysis of the archived pilot; no new simulation).

Reads results/control_evaluation/pilot/*.json and results/control_evaluation/tuning.json, never modifies them.
Writes results/control_evaluation/timing_audit.{json,md}.

Questions: how the C03 horizon was selected; whether deadline enforcement used measured or calibrated
times; local vs remote timing consistency; per-run deadline misses; association with IAE;
sensitivity excluding evaluation seed 0 (exposed in the amendment 1 smoke test). POST-HOC: does not revise criterion not met.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

D = ncp_paths.ROOT / "results" / "control_evaluation"
SIGMA = 50.0
PERIOD = {"water_tank": 1.0, "hvac": 300.0}
STEPS = {"water_tank": 1800, "hvac": None}


def load():
    return {json.loads(f.read_text())["name"]: json.loads(f.read_text()) for f in (D / "pilot").glob("*.json")}


def main():
    runs = load()
    tun = json.loads((D / "tuning.json").read_text())
    out = {"post_hoc": True, "note": "Read-only analysis of archived results; criterion not met decision not revised.", "selection": {}, "c03": [], "remote": {}, "seed_sensitivity": {}}
    L = ["# local-versus-remote control evaluation timing audit — generated tables (POST-HOC, read-only)", ""]

    # 1) horizon selection from calibration
    L += ["## 1. Horizon selection (calibration, tuning seed 100, sigma_edge = 0 run, host measured)", "",
          "| system | N | p95 solve [ms] | sigma*p95 [ms] | budget 0.5*Tc [ms] | margin | feasible |", "|---|---|---|---|---|---|---|"]
    for s in ("water_tank", "hvac"):
        bud = 0.5 * PERIOD[s] * 1e3
        for N, p in tun["mpc_solve_ms_p95"][s].items():
            m = 1 - SIGMA * p / bud
            L.append(f"| {s} | {N} | {p:.2f} | {SIGMA * p:.0f} | {bud:.0f} | {100 * m:+.1f} % | {'yes' if m >= 0 else 'no'} |")
            out["selection"].setdefault(s, {})[N] = {"p95_ms": p, "scaled_ms": SIGMA * p, "budget_ms": bud, "margin": m}
        out["selection"][s]["selected_N"] = tun["local_N_by_sigma"][s]["50.0"]
        thr = bud / SIGMA
        out["selection"][s]["per_call_threshold_ms"] = thr
        L.append(f"| {s} | **selected N = {tun['local_N_by_sigma'][s]['50.0']}** | per-call miss threshold = budget/sigma = {thr:.3g} ms | | | | |")
    L.append("")

    # 2) C03 deadline misses per run
    L += ["## 2. C03 (local MPC) deadline misses per run — enforcement uses the MEASURED per-call solve time x sigma", "",
          "| run | decisions | deadline misses | miss % | local median [ms] | local p95 [ms] | local max [ms] | IAE / comfort |", "|---|---|---|---|---|---|---|---|"]
    for name in sorted(n for n in runs if "__C03__" in n):
        r = runs[name]
        s = r["cfg"]["system"]
        n_dec = len_dec = r.get("local", 0)
        cm = r["compute_ms"]
        key = "iae" if s == "water_tank" else "comfort_Kh"
        # number of MPC solves: tank one per step; hvac one per 300 s
        n_solve = r["local"] if s == "water_tank" else None
        row = {"name": name, "system": s, "deadline_miss": r["deadline_miss"], "decisions": n_dec,
               "local_median_ms": cm["local_median"], "local_p95_ms": cm["local_p95"], "local_max_ms": cm["local_max"], key: r[key]}
        if s == "water_tank":
            row["miss_frac"] = r["deadline_miss"] / n_dec
        out["c03"].append(row)
        L.append(f"| {name} | {n_dec} | {r['deadline_miss']} | {100 * row.get('miss_frac', 0):.1f} | {cm['local_median']:.2f} | {cm['local_p95']:.2f} | {cm['local_max']:.2f} | {r[key]:.4g} |")
    L.append("")
    td = [x for x in out["c03"] if x["name"].startswith("water_tank__disturbed__C03__local")]
    tot = sum(x["deadline_miss"] for x in td); dec = sum(x["decisions"] for x in td)
    rho = float(np.corrcoef([x["deadline_miss"] for x in td], [x["iae"] for x in td])[0, 1])
    out["tank_disturbed_c03"] = {"total_miss": tot, "total_decisions": dec, "miss_frac": tot / dec, "pearson_miss_iae": rho}
    L += [f"Tank, disturbed, C03 (5 seeds): **{tot} / {dec} decisions were deadline misses ({100 * tot / dec:.1f} %)**; "
          f"Pearson r(misses, IAE) across the 5 seeds = {rho:.2f} (n = 5, descriptive only).", ""]

    # 3) remote timing
    L += ["## 3. Remote timing (C04/C05): measured per-call solve time added to message latency, NOT scaled", "",
          "| setting | remote median [ms] | remote p95 [ms] | remote max [ms] | share of max_cmd_age (3 s) at p95 |", "|---|---|---|---|---|"]
    for c in ("C04", "C05"):
        for st in ("d0.02_p0.0", "d0.1_p0.0"):
            rs = [runs.get(f"water_tank__disturbed__{c}__{st}__s{k}") for k in range(5)]
            rs = [r for r in rs if r]
            md = float(np.mean([r["compute_ms"]["remote_median"] for r in rs])); p95 = float(np.mean([r["compute_ms"]["remote_p95"] for r in rs]))
            mx = float(np.max([r["compute_ms"]["remote_max"] for r in rs]))
            out["remote"][f"{c}/{st}"] = {"median_ms": md, "p95_ms": p95, "max_ms": mx}
            L.append(f"| {c}/{st} | {md:.1f} | {p95:.1f} | {mx:.1f} | {100 * p95 / 3000:.1f} % |")
    L.append("")

    # 4) seed sensitivity (pre-specified criterion met metric recomputed on seeds 1-4)
    L += ["## 4. Sensitivity: pre-specified criterion met metric with and without evaluation seed 0", "",
          "| system | comparison | seeds | mean reduction | per-seed | sign-consistent |", "|---|---|---|---|---|---|"]
    def g(sys_, c, st, k):
        return runs.get(f"{sys_}__disturbed__{c}__{st}__s{k}")
    for seeds, lab in ((range(5), "0-4"), (range(1, 5), "1-4")):
        for c in ("C04", "C05"):
            for base in ("C03", "C01"):
                red = [1 - g("water_tank", c, "d0.1_p0.0", k)["iae"] / g("water_tank", base, "local", k)["iae"] for k in seeds]
                out["seed_sensitivity"][f"tank/{c}_vs_{base}/{lab}"] = {"mean": float(np.mean(red)), "per_seed": red}
                L.append(f"| tank (IAE) | {c} d=0.1 vs {base} | {lab} | {100 * np.mean(red):.1f} % | {', '.join(f'{100 * x:.1f}' for x in red)} | {sum(x > 0 for x in red)}/{len(red)} |")
        for c in ("C04", "C05"):
            e = [1 - g("hvac", c, "d5.0_p0.0", k)["energy_kWh"] / g("hvac", "C03", "local", k)["energy_kWh"] for k in seeds]
            dc = (np.mean([g("hvac", c, "d5.0_p0.0", k)["comfort_Kh"] for k in seeds]) - np.mean([g("hvac", "C03", "local", k)["comfort_Kh"] for k in seeds])) / 1.75
            out["seed_sensitivity"][f"hvac/{c}_vs_C03/{lab}"] = {"energy_red_mean": float(np.mean(e)), "comfort_change_Kh_day": float(dc)}
            L.append(f"| hvac (energy) | {c} d=5 vs C03 | {lab} | {100 * np.mean(e):.2f} % | comfort change {dc:+.3f} K·h/day | {sum(x > 0 for x in e)}/{len(e)} |")
    L += ["", "Threshold for criterion met: tank >= 20 % IAE reduction vs best local; HVAC >= 10 % energy at <= 0.2 K·h/day or >= 30 % comfort at <= 3 % energy.", ""]
    (D / "timing_audit.json").write_text(json.dumps(out, indent=1))
    (D / "timing_audit.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
