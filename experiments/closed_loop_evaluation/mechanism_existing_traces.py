"""mechanism-level analysis part A: analysis of EXISTING traces only (closed-loop evaluation closed loop, risk-aware placement evaluation E1/E2). No new runs."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

R = ncp_paths.ROOT / "results"
KEYS = ("violations_steps", "migrations", "exchanges", "emergency_fallbacks")


def obj_sum(r, k):
    return sum(v[k] for v in r["objects"].values())


def main():
    runs = defaultdict(dict)
    for f in (R / "closed_loop_evaluation").glob("*__s*.json"):
        r = json.loads(f.read_text())
        runs[(r["scenario"], r["seed"])][r["method"]] = r
    out = {"closed_loop_evaluation": {}}
    # 1) B01 vs B03 vs B05: identical runs?
    ident = defaultdict(list)
    for (s, seed), ms in runs.items():
        sig = lambda r: (r["tier_share"], r["migrations"], obj_sum(r, "safety_trips"), r["violations_steps"])  # noqa: E731
        ident[s].append({"B01==B03": sig(ms["B01"]) == sig(ms["B03"]), "B03==B05": sig(ms["B03"]) == sig(ms["B05"]),
                         "B03_exchanges": ms["B03"]["exchanges"]})
    out["closed_loop_evaluation"]["identical_runs"] = {s: {k: int(sum(x[k] for x in v)) if k != "B03_exchanges" else int(sum(x[k] for x in v))
                                          for k in v[0]} | {"n": len(v)} for s, v in ident.items()}
    # 2) variance decomposition of safety indicators: share of variance explained by method within scenario
    dec = {}
    for metric in ("violations_steps", "safety_trips"):
        rows = []
        for (s, seed), ms in runs.items():
            for m, r in ms.items():
                rows.append((s, seed, m, r[metric] if metric == "violations_steps" else obj_sum(r, metric)))
        res = {}
        for s in sorted({x[0] for x in rows}):
            y = np.array([x[3] for x in rows if x[0] == s], float)
            meth = [x[2] for x in rows if x[0] == s]
            seeds = [x[1] for x in rows if x[0] == s]
            tot = y.var() if y.var() > 0 else 1e-12
            mm = {m: y[[i for i, z in enumerate(meth) if z == m]].mean() for m in set(meth)}
            sm = {k: y[[i for i, z in enumerate(seeds) if z == k]].mean() for k in set(seeds)}
            res[s] = {"share_method": float(np.var([mm[m] for m in meth]) / tot),
                      "share_seed": float(np.var([sm[k] for k in seeds]) / tot),
                      "range_over_methods_mean": float(max(mm.values()) - min(mm.values())),
                      "local_mean": float(mm["local"])}
        dec[metric] = res
    out["closed_loop_evaluation"]["variance_decomposition"] = dec
    # 3) E1: exchange IR / compensable, sub-optimality of exchange-stable profiles
    s1 = json.loads((R / "risk_aware_placement" / "static" / "summary.json").read_text())
    out["E1"] = {k: {"B03_gap": v["B03"]["mean_gap"], "B03_suboptimal": s1["conditions"][k]["B03_suboptimal"],
                     "B07_gap": v["B07"]["mean_gap"], "B03_critical_Lt": v["B03"]["critical_mean_Lt"],
                     "B07_critical_Lt": v["B07"]["critical_mean_Lt"], "B03_migr": v["B03"]["migrations"],
                     "B07_migr": v["B07"]["migrations"]} for k, v in s1["summary"].items() if not k.startswith("sens")}
    s2 = json.loads((R / "risk_aware_placement" / "dynamic" / "summary.json").read_text())["summary"]["base"]
    out["E2_base"] = {m: {k: s2[m][k] for k in ("urgent_service_rate", "migrations", "exchanges", "idle_reserved")}
                      for m in ("B02", "B03", "B04", "B05", "B05c", "B05s", "B07")}
    out["E2_base"]["consensus_messages_per_epoch"] = s2["_consensus_messages_per_epoch"]
    (R / "mechanism_analysis" / "existing_traces.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["closed_loop_evaluation"], indent=1))


if __name__ == "__main__":
    main()
