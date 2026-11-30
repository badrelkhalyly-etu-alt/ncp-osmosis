"""physical simulation and dataset validation - generate the synthetic cyber-physical datasets (all systems x regimes x splits).

    python scripts/generate_datasets.py            # full (36 trajectories per system/regime)
    python scripts/generate_datasets.py --smoke    # tiny CPU smoke dataset (6 per system/regime)

Outputs (datasets/generated/<profile>/<system>/<regime>/):
    trajectories.parquet / trajectories.csv.gz   closed-loop logs
    windows.parquet / windows.csv.gz             hold-input counterfactual forecasting targets
    window_index.parquet                         per-window event labels
    metadata.json                                per-trajectory metadata
and datasets/generated/<profile>/split_manifest.json (frozen trajectory->split map + SHA-256).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402

from physical_world_simulator.core import SIMULATOR_VERSION  # noqa: E402
from physical_world_simulator.datasets import REGIMES, SPLITS_FULL, SPLITS_SMOKE, SYSTEMS, generate_trajectory  # noqa: E402


def _job(args):
    system, regime, split, idx = args
    t0 = time.time()
    rows, win, windex, meta = generate_trajectory(system, regime, split, idx)
    tid = meta["trajectory_id"]
    tr = pd.DataFrame(rows)
    for col, val in [("trajectory_id", tid), ("scenario_id", meta["scenario_id"]), ("physical_system_id", system),
                     ("regime", regime), ("split", split), ("random_seed", meta["random_seed"]),
                     ("sampling_period", meta["sampling_period"]), ("simulator_version", SIMULATOR_VERSION),
                     ("safety_enabled", meta["safety_enabled"])]:
        tr.insert(0, col, val)
    tr = tr.rename(columns={"t": "simulation_time"})
    w = pd.DataFrame(win)
    w.insert(0, "trajectory_id", tid)
    wi = pd.DataFrame(windex)
    wi.insert(0, "trajectory_id", tid)
    meta["generation_seconds"] = time.time() - t0
    return system, regime, tr, w, wi, meta


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--regimes", nargs="*", default=list(REGIMES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-csv", action="store_true")
    a = ap.parse_args()
    profile = "smoke" if a.smoke else "full"
    splits = SPLITS_SMOKE if a.smoke else SPLITS_FULL
    out = ncp_paths.ROOT / "datasets" / "generated" / profile
    jobs = [(s, r, sp, i) for s in a.systems for r in a.regimes for sp, n in splits.items() for i in range(n)]
    print(f"{len(jobs)} trajectories, {a.workers} workers -> {out}")
    t0 = time.time()
    buckets = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (system, regime, tr, w, wi, meta) in enumerate(ex.map(_job, jobs, chunksize=1)):
            buckets.setdefault((system, regime), []).append((tr, w, wi, meta))
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    manifest = {"simulator_version": SIMULATOR_VERSION, "profile": profile, "splits": splits,
                "regimes": REGIMES, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "wall_seconds": None, "files": {}, "trajectories": {}}
    for (system, regime), items in sorted(buckets.items()):
        d = out / system / regime
        d.mkdir(parents=True, exist_ok=True)
        tr = pd.concat([i[0] for i in items], ignore_index=True)
        w = pd.concat([i[1] for i in items], ignore_index=True)
        wi = pd.concat([i[2] for i in items], ignore_index=True)
        metas = [i[3] for i in items]
        tr.to_parquet(d / "trajectories.parquet", index=False)
        w.to_parquet(d / "windows.parquet", index=False)
        wi.to_parquet(d / "window_index.parquet", index=False)
        if not a.no_csv:
            tr.to_csv(d / "trajectories.csv.gz", index=False)
            w.to_csv(d / "windows.csv.gz", index=False)
        (d / "metadata.json").write_text(json.dumps(metas, indent=1, default=float))
        for f in sorted(d.iterdir()):
            manifest["files"][str(f.relative_to(out)).replace("\\", "/")] = {"sha256": sha256(f), "bytes": f.stat().st_size}
        for m in metas:
            manifest["trajectories"][m["trajectory_id"]] = {"system": system, "regime": regime, "split": m["split"],
                                                            "seed": m["random_seed"]}
    manifest["wall_seconds"] = time.time() - t0
    mpath = out / "split_manifest.json"
    if mpath.exists():   # partial regeneration: merge, keeping entries of systems not regenerated
        old = json.loads(mpath.read_text())
        regen = set(a.systems)
        for k, v in old.get("files", {}).items():
            if k.split("/")[0] not in regen:
                manifest["files"][k] = v
        for k, v in old.get("trajectories", {}).items():
            if v["system"] not in regen:
                manifest["trajectories"][k] = v
        manifest["partial_regenerations"] = old.get("partial_regenerations", []) + [
            {"systems": sorted(regen), "utc": manifest["generated_utc"]}]
    mpath.write_text(json.dumps(manifest, indent=1))
    print(f"done in {manifest['wall_seconds']:.0f}s; {len(manifest['trajectories'])} trajectories")


if __name__ == "__main__":
    main()
