"""Summarise closed-loop evaluation exploratory closed-loop runs -> results/closed_loop_evaluation/summary.{md,json}.

Unit of replication = (scenario, seed): one closed-loop run of 6 objects. Per object metrics are summed over
objects, then averaged over seeds (n = 3 per cell; descriptive only, no hypothesis tests: a confirmatory study (not conducted) not frozen).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

D = ncp_paths.ROOT / "results" / "closed_loop_evaluation"
METHODS = ["local", "static_ve", "static_vf", "B01", "B03", "B05", "B07"]


def per_run(r):
    o = r["objects"].values()
    steps = sum(x["local_steps"] + x["remote_steps"] + x["fallback_steps"] for x in o)
    return {"violation_steps": r["violations_steps"],
            "objects_in_violation_at_end": sum(any(x["violations"].values()) for x in o),
            "safety_trips": sum(x["safety_trips"] for x in o),
            "fallback_share": sum(x["fallback_steps"] for x in o) / steps,
            "remote_share": sum(x["remote_steps"] for x in o) / steps,
            "edge_energy_j": sum(x["energy_j"] for x in o),
            "migrations": r["migrations"], "emergency_fallbacks": r["emergency_fallbacks"],
            "commit_failures": r["commit_failures"], "exchanges": r["exchanges"],
            "rejected_cmds": sum(sum(v for k, v in x["cmd_validation"].items() if k != "accepted") for x in o),
            "decision_ms": r["decision_ms_median"] or 0.0, "messages": r["bus"]["published"]}


def main():
    runs = defaultdict(list)
    for f in sorted(D.glob("*__s*.json")):
        r = json.loads(f.read_text())
        runs[(r["scenario"], r["method"])].append(per_run(r))
    scen = sorted({s for s, _ in runs}, key=["nominal", "disturbed", "stress", "node_failure", "degraded_net"].index)
    cols = ["violation_steps", "objects_in_violation_at_end", "safety_trips", "fallback_share", "remote_share", "edge_energy_j",
            "migrations", "emergency_fallbacks", "exchanges", "rejected_cmds", "commit_failures", "decision_ms"]
    out, lines = {}, ["# closed-loop evaluation — exploratory end-to-end closed-loop experiments (EXPLORATORY)", "",
                      "6 objects (2 tanks, 2 DC motors, 2 thermal processes), 600 s simulated, epoch 20 s, P04 twins, "
                      "synthetic VE/VF infrastructure. Mean over 3 seeds (sum over objects). No hypothesis tests.", ""]
    for s in scen:
        lines += [f"## {s}", "", "| method | n | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
        for m in METHODS:
            rs = runs.get((s, m), [])
            if not rs:
                continue
            agg = {c: float(np.mean([x[c] for x in rs])) for c in cols}
            agg["sd_safety_trips"] = float(np.std([x["safety_trips"] for x in rs], ddof=1)) if len(rs) > 1 else None
            out[f"{s}/{m}"] = {"n": len(rs), **agg}
            lines.append(f"| {m} | {len(rs)} | " + " | ".join(
                f"{agg[c]:.3f}" if c.endswith("share") else f"{agg[c]:.1f}" for c in cols) + " |")
        lines.append("")
    (D / "summary.json").write_text(json.dumps({"status": "EXPLORATORY", "cells": out}, indent=1))
    (D / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
