"""local-versus-remote control evaluation analysis: statistics, regime maps and the PRE-SPECIFIED criterion met/criterion not met criteria (protocol section 9).
Paired by seed. Descriptive only (pilot). Output results/control_evaluation/summary.{md,json}."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

D = ncp_paths.ROOT / "results" / "control_evaluation"
REMOTE = ("C02", "C04", "C05", "C06")
DAYS_EVAL = 2 - 0.25


def load():
    runs = {}
    for f in (D / "pilot").glob("*.json"):
        r = json.loads(f.read_text())
        runs[r["name"]] = r
    return runs


def get(runs, system, cond, ctrl, setting, seed):
    return runs.get(f"{system}__{cond}__{ctrl}__{setting}__s{seed}")


def agg(rs, key):
    v = [r[key] for r in rs if r is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


def main():
    runs = load()
    out = {"n_runs": len(runs), "tables": {}, "criterion": {}}
    L = [f"# local-versus-remote control evaluation pilot — controller comparison (EXPLORATORY; amendment 1)", "", f"Runs analysed: {len(runs)}.", ""]
    seeds = range(5)
    for system, delays, keys in (("water_tank", (0.02, 0.1, 0.5, 2.0), ("iae", "rmse", "overshoot_pct_mean", "settling_s_mean", "crit_time_s", "safety_trips", "tv_u", "energy_kJ", "fallback")),
                                 ("hvac", (0.5, 5.0, 60.0), ("comfort_Kh", "energy_kWh", "peak_kW", "crit_time_s", "humid_time_s", "safety_trips", "tv_u", "fallback"))):
        for cond in ("nominal", "disturbed"):
            L += [f"## {system} — {cond}", "", "| controller | setting | " + " | ".join(keys) + " | compute ms (p95) |",
                  "|---" * (len(keys) + 3) + "|"]
            settings = [("C01", "local"), ("C03", "local")] + [(c, f"d{d}_p{p}") for c in REMOTE for d in delays for p in (0.0, 0.2)]
            tab = {}
            for c, st in settings:
                rs = [get(runs, system, cond, c, st, s) for s in seeds]
                if not any(rs):
                    continue
                row = {k: agg(rs, k) for k in keys}
                cm = [r["compute_ms"]["local_p95" if c == "C03" else "remote_p95"] for r in rs if r]
                row["compute_p95_ms"] = float(np.mean(cm)) if cm else None
                tab[f"{c}/{st}"] = row
                L.append(f"| {c} | {st} | " + " | ".join(f"{row[k][0]:.3g}±{row[k][1]:.2g}" if row[k][0] is not None else "–" for k in keys)
                         + f" | {row['compute_p95_ms']:.3g} |")
            out["tables"][f"{system}/{cond}"] = tab
            L.append("")
        # ---------------- pre-specified pre-specified criterion (disturbed, loss 0, small delays)
        cond = "disturbed"
        if system == "water_tank":
            loc_mean = {c: np.mean([get(runs, system, cond, c, "local", s)["iae"] for s in seeds if get(runs, system, cond, c, "local", s)]) for c in ("C01", "C03")}
            best = min(loc_mean, key=loc_mean.get)
            res = []
            for c in ("C04", "C05", "C06"):
                for d in (0.02, 0.1):
                    st = f"d{d}_p0.0"
                    pairs = [(get(runs, system, cond, c, st, s), get(runs, system, cond, best, "local", s)) for s in seeds]
                    pairs = [p for p in pairs if p[0] and p[1]]
                    if not pairs:
                        continue
                    red = [1 - a["iae"] / b["iae"] for a, b in pairs]
                    ok_crit = np.mean([a["crit_time_s"] for a, _ in pairs]) <= np.mean([b["crit_time_s"] for _, b in pairs]) + 1e-9
                    ok_trip = np.mean([a["safety_trips"] for a, _ in pairs]) <= np.mean([b["safety_trips"] for _, b in pairs]) + 1e-9
                    ok_tv = np.mean([a["tv_u"] for a, _ in pairs]) <= 1.5 * np.mean([b["tv_u"] for _, b in pairs])
                    sign = sum(x > 0 for x in red)
                    met = bool(np.mean(red) >= 0.20 and ok_crit and ok_trip and ok_tv and sign >= 4)
                    res.append({"ctrl": c, "delay": d, "best_local": best, "iae_reduction_mean": float(np.mean(red)),
                                "iae_reduction_per_seed": red, "crit_ok": bool(ok_crit), "trips_ok": bool(ok_trip),
                                "tv_ok": bool(ok_tv), "sign_consistent": int(sign), "n": len(pairs), "criterion_met": met})
        else:
            obj = lambda r: r["energy_kWh"] + 10 * r["comfort_Kh"]  # noqa: E731  (tuning objective selects best local)
            loc_mean = {c: np.mean([obj(get(runs, system, cond, c, "local", s)) for s in seeds if get(runs, system, cond, c, "local", s)]) for c in ("C01", "C03")}
            best = min(loc_mean, key=loc_mean.get)
            res = []
            for c in ("C04", "C05", "C06"):
                for d in (0.5, 5.0):
                    st = f"d{d}_p0.0"
                    pairs = [(get(runs, system, cond, c, st, s), get(runs, system, cond, best, "local", s)) for s in seeds]
                    pairs = [p for p in pairs if p[0] and p[1]]
                    if not pairs:
                        continue
                    e_red = [1 - a["energy_kWh"] / b["energy_kWh"] for a, b in pairs]
                    c_red = [1 - a["comfort_Kh"] / max(b["comfort_Kh"], 1e-9) for a, b in pairs]
                    dcomf_day = (np.mean([a["comfort_Kh"] for a, _ in pairs]) - np.mean([b["comfort_Kh"] for _, b in pairs])) / DAYS_EVAL
                    de = np.mean([a["energy_kWh"] for a, _ in pairs]) / np.mean([b["energy_kWh"] for _, b in pairs]) - 1
                    crit_energy = np.mean(e_red) >= 0.10 and dcomf_day <= 0.2 and sum(x > 0 for x in e_red) >= 4
                    crit_comfort = np.mean(c_red) >= 0.30 and de <= 0.03 and sum(x > 0 for x in c_red) >= 4
                    res.append({"ctrl": c, "delay": d, "best_local": best, "energy_reduction_mean": float(np.mean(e_red)),
                                "comfort_change_Kh_per_day": float(dcomf_day), "comfort_reduction_mean": float(np.mean(c_red)),
                                "energy_change": float(de), "criterion_energy": bool(crit_energy), "criterion_comfort": bool(crit_comfort),
                                "criterion_met": bool(crit_energy or crit_comfort), "n": len(pairs)})
        out["criterion"][system] = {"best_local": best, "best_local_objective_means": {k: float(v) for k, v in loc_mean.items()},
                             "candidates": res, "criterion_met": any(x["criterion_met"] for x in res)}
        L += [f"### Pre-specified pre-specified criterion — {system} (disturbed, loss 0, small delay)", "",
              f"Best local controller: **{best}** (means {', '.join(f'{k}={v:.4g}' for k, v in loc_mean.items())}).", ""]
        for x in res:
            L.append("- " + ", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in x.items() if not isinstance(v, list)))
        L += ["", f"**{system}: {'criterion met' if out['criterion'][system]['criterion_met'] else 'criterion not met'}**", ""]
        # sensitivity
        L += [f"### Sensitivity — {system} (disturbed)", "", "| controller | missing obs 30 % | outage |", "|---|---|---|"]
        key = "iae" if system == "water_tank" else "comfort_Kh"
        k2 = ("iae_outage", "iae_after") if system == "water_tank" else ("comfort_outage_Kh", "comfort_after_Kh")
        for c in ("C01", "C02", "C03", "C04", "C05", "C06"):
            m = agg([get(runs, system, "disturbed", c, "miss0.3", s) for s in seeds], key)
            o = [get(runs, system, "disturbed", c, "outage", s) for s in seeds]
            oo = agg(o, k2[0]); oa = agg(o, k2[1])
            L.append(f"| {c} | {key} {m[0]:.4g}±{m[1]:.2g} | during {oo[0]:.4g}, after {oa[0]:.4g} |" if m[0] is not None and oo[0] is not None else f"| {c} | – | – |")
        L.append("")
    out["criterion_met_overall"] = any(v["criterion_met"] for v in out["criterion"].values())
    L += [f"## Overall pre-specified decision: **{'criterion met' if out['criterion_met_overall'] else 'criterion not met'}**"]
    (D / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (D / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-60:]))


if __name__ == "__main__":
    main()
