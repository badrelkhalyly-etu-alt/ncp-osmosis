"""Analysis of the pre-registered local-versus-remote control evaluation timing replication (original protocol, section 2 criterion unchanged).
Read-only over results/timing_replication/. Writes summary.{md,json} and results/timing_replication/replication_tables.tex."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

D = ncp_paths.ROOT / "results" / "timing_replication"
GEN = ncp_paths.ROOT / "results" / "timing_replication"
SEEDS = list(range(10, 20))
KEYS = ("iae", "safety_trips", "crit_time_s", "tv_u")


def load(label):
    d = D / label
    return {json.loads(f.read_text())["name"]: json.loads(f.read_text()) for f in d.glob("*.json")} if d.exists() else {}


def ms(v):
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


def analyse(label, runs, c01_runs, local_N):
    out = {"label": label, "local_N": local_N, "controllers": {}, "candidates": []}
    def get(src, name):
        return src.get(name)
    rows = {"C01": {s: get(c01_runs, f"C01__local__s{s}") for s in SEEDS},
            "C03": {s: get(runs, f"C03__N{local_N}__s{s}") for s in SEEDS}}
    for c in ("C04", "C05"):
        for d in (0.02, 0.1):
            rows[f"{c}/d{d}"] = {s: get(runs, f"{c}__d{d}__s{s}") for s in SEEDS}
    for k, r in rows.items():
        rs = [x for x in r.values() if x]
        out["controllers"][k] = {m: ms([x[m] for x in rs]) for m in KEYS}
        out["controllers"][k]["n"] = len(rs)
        out["controllers"][k]["deadline_miss"] = int(sum(x["deadline_miss"] for x in rs))
        if rs and "measured_ms" in rs[0]:
            out["controllers"][k]["wall_p95_ms_mean"] = float(np.mean([x["measured_ms"]["wall_p95"] for x in rs]))
            out["controllers"][k]["cpu_p95_ms_mean"] = float(np.mean([x["measured_ms"]["cpu_p95"] for x in rs]))
            out["controllers"][k]["c_model_s"] = rs[0]["timing_model"]
    loc = {c: out["controllers"][c]["iae"][0] for c in ("C01", "C03") if out["controllers"][c]["iae"][0] is not None}
    best = min(loc, key=loc.get) if loc else None
    out["best_local"], out["local_means"] = best, loc
    for k in [x for x in rows if x.startswith("C0") and "/" in x]:
        for base in ("C01", "C03"):
            pairs = [(rows[k][s], rows[base][s]) for s in SEEDS if rows[k][s] and rows[base][s]]
            if not pairs:
                continue
            red = [1 - a["iae"] / b["iae"] for a, b in pairs]
            crit = np.mean([a["crit_time_s"] for a, _ in pairs]) <= np.mean([b["crit_time_s"] for _, b in pairs]) + 1e-9
            trip = np.mean([a["safety_trips"] for a, _ in pairs]) <= np.mean([b["safety_trips"] for _, b in pairs]) + 1e-9
            tv = np.mean([a["tv_u"] for a, _ in pairs]) <= 1.5 * np.mean([b["tv_u"] for _, b in pairs])
            sign = int(sum(x > 0 for x in red))
            met = bool(np.mean(red) >= 0.20 and sign >= 0.8 * len(pairs) and crit and trip and tv)
            out["candidates"].append({"remote": k, "vs": base, "is_best_local": base == best, "n_pairs": len(pairs),
                                      "complete": len(pairs) == len(SEEDS), "iae_reduction_mean": float(np.mean(red)),
                                      "iae_reduction_min": float(min(red)), "iae_reduction_max": float(max(red)),
                                      "sign_consistent": sign, "crit_ok": bool(crit), "trips_ok": bool(trip),
                                      "tv_ok": bool(tv), "criterion_met": met if base == best else None})
    vs_best = [c for c in out["candidates"] if c["is_best_local"]]
    out["verdict"] = ("INCOMPLETE" if not vs_best or not all(c["complete"] for c in vs_best)
                      else ("criterion met" if any(c["criterion_met"] for c in vs_best) else "criterion not met"))
    return out


def fmt(m):
    return "–" if m[0] is None else f"{m[0]:.1f} ± {m[1]:.1f}"


def main():
    log = json.loads((D / "run_log.json").read_text()) if (D / "run_log.json").exists() else {}
    A, B, AL = load("A"), load("B"), load("A_legacy")
    nB = (log.get("calibration_B") or {}).get("N_B")
    res = {"run_log": log, "analyses": {}}
    res["analyses"]["A"] = analyse("A", A, A, 20)
    if nB:
        res["analyses"]["B"] = analyse("B", B, A, nB)
    res["analyses"]["A_legacy"] = analyse("A_legacy", AL, A, 20)
    (D / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# local-versus-remote control evaluation timing replication — results (generated; EXPLORATORY; separate from the historical negative decision)", ""]
    tex = []
    for lab, a in res["analyses"].items():
        L += [f"## Analysis {lab} (local N = {a['local_N']}) — verdict under the unchanged 20 % criterion: **{a['verdict']}**", "",
              "| controller | n | IAE | safety trips | critical time [s] | TV(u) | deadline misses | measured wall p95 [ms] | measured CPU p95 [ms] |",
              "|---|---|---|---|---|---|---|---|---|"]
        tex += [r"\begin{table}[h]\centering\small", rf"\caption{{Timing replication, analysis {lab.replace('_', '-')} (local $N={a['local_N']}$; seeds 10--19; mean $\pm$ SD). Verdict under the unchanged 20\% criterion: {('conditional positive result (five-step horizon selected from a calibration affected by host load; sensitivity result)' if lab == 'B' and a['verdict'] == 'criterion met' else a['verdict'].replace('_', ' '))}.}}",
                r"\begin{tabular}{lrrrrr}\toprule", r"Controller & $n$ & IAE [m$\cdot$s] & Safety trips & TV($u$) & Misses\\\midrule"]
        for k, c in a["controllers"].items():
            L.append(f"| {k} | {c['n']} | {fmt(c['iae'])} | {fmt(c['safety_trips'])} | {fmt(c['crit_time_s'])} | {fmt(c['tv_u'])} | {c['deadline_miss']} | "
                     f"{c.get('wall_p95_ms_mean', float('nan')):.1f} | {c.get('cpu_p95_ms_mean', float('nan')):.1f} |")
            tex.append(f"{k.replace('/d', ', $d$=')} & {c['n']} & {fmt(c['iae'])} & {fmt(c['safety_trips'])} & {fmt(c['tv_u'])} & {c['deadline_miss']}\\\\")
        tex += [r"\bottomrule\end{tabular}\end{table}", ""]
        L += ["", f"Best local: **{a['best_local']}** (means {a['local_means']}).", "",
              "| remote | vs | pairs | mean IAE reduction | range | sign | crit ok | trips ok | TV ok | criterion met (vs best local) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in a["candidates"]:
            L.append(f"| {c['remote']} | {c['vs']} | {c['n_pairs']} | {100 * c['iae_reduction_mean']:.1f} % | [{100 * c['iae_reduction_min']:.1f}, {100 * c['iae_reduction_max']:.1f}] | "
                     f"{c['sign_consistent']}/{c['n_pairs']} | {c['crit_ok']} | {c['trips_ok']} | {c['tv_ok']} | {c['criterion_met'] if c['is_best_local'] else '–'} |")
        L.append("")
    L += ["## Execution", "", "```", json.dumps({k: log.get(k) for k in ("phases", "calibration_B", "cpu_load_samples", "total_wall_s")}, indent=1, default=float), "```", "",
          "**Caveat (mandatory):** a deterministic p95 timing model does not represent the full distribution of execution-time variability."]
    (D / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "replication_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
