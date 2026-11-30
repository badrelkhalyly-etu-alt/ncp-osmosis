"""physical simulation and dataset validation - dataset validation (numerical stability, plausibility, missingness, leakage,
units, reproducibility, distribution shift). Writes results/dataset_validation/dataset_validation_<profile>.json.

    python scripts/validate_datasets.py [--profile smoke|full]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402

from physical_world_simulator.data_access import classify, observable_columns  # noqa: E402
from physical_world_simulator.datasets import SYSTEMS, generate_trajectory  # noqa: E402

PLAUSIBLE = {  # physically plausible envelopes (SI) - far wider than the critical thresholds
    "x_h": (0.0, 2.3), "x_pump": (0, 1), "x_valve": (0, 1),
    "x_i": (-30, 60), "x_w": (-50, 800), "x_T_w": (250, 470),   # hardware cutout 453 K
    "x_T_in": (250, 340), "x_T_wall": (250, 340), "x_W": (0, 0.04), "x_P": (-2e4, 2e4),
    "x_T": (250, 395), "x_T_j": (250, 395), "x_Q_h": (0, 7.2e4),   # Q_max up to 1.4 x 50 kW (OOD B)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    root = ncp_paths.ROOT / "datasets" / "generated" / a.profile
    man = json.loads((root / "split_manifest.json").read_text())
    checks, fails = {}, []

    def check(name, ok, **info):
        checks[name] = {"pass": bool(ok), **info}
        if not ok:
            fails.append(name)

    for system in SYSTEMS:
        for regime in man["regimes"]:
            d = root / system / regime
            if not d.exists():
                continue
            tag = f"{system}/{regime}"
            tr = pd.read_parquet(d / "trajectories.parquet")
            w = pd.read_parquet(d / "windows.parquet")
            wi = pd.read_parquet(d / "window_index.parquet")
            xcols = [c for c in tr if c.startswith("x_")]
            # numerical stability
            check(f"{tag}/finite_states", np.isfinite(tr[xcols].to_numpy()).all()
                  and np.isfinite(w[[c for c in w if c.startswith("xcf_")]].to_numpy()).all())
            # physical plausibility
            bad = {c: [float(tr[c].min()), float(tr[c].max())] for c in xcols
                   if c in PLAUSIBLE and not tr[c].between(*PLAUSIBLE[c]).all()}
            check(f"{tag}/plausible_ranges", not bad, out_of_range=bad)
            # missingness consistency
            ok = all(((tr[f"y_{v}"].isna()) == (tr[f"mask_{v}"] == 0)).all() for v in SYSTEMS[system].observed)
            rates = {v: float(1 - tr[f"mask_{v}"].mean()) for v in SYSTEMS[system].observed}
            check(f"{tag}/missing_mask_consistent", ok, missing_rate=rates)
            # every column classified; observable set excludes hidden
            try:
                classes = {c: classify(c)[0] for c in list(tr) + list(w) + list(wi)}
                obs = observable_columns(tr.columns)
                leak = [c for c in obs if c.startswith(("x_", "p_", "d_", "viol_"))]
                check(f"{tag}/access_policy", not leak, n_observable=len(obs), n_columns=len(classes))
            except KeyError as e:
                check(f"{tag}/access_policy", False, error=str(e))
            # split leakage: trajectories disjoint across splits, windows stay inside a trajectory
            per = tr.groupby("trajectory_id")["split"].nunique()
            check(f"{tag}/split_disjoint", (per == 1).all())
            win_rows_ok = (w.merge(tr.groupby("trajectory_id").size().rename("n"), on="trajectory_id")
                           .eval("row + k < n").all())
            check(f"{tag}/windows_within_trajectory", bool(win_rows_ok))
            # units: time grid equals sampling period
            dt = tr.groupby("trajectory_id")["simulation_time"].diff().dropna()
            check(f"{tag}/sampling_grid", np.allclose(dt, SYSTEMS[system].Tr, atol=1e-6))
            # event prevalence (informative, must be > 0 for event metrics)
            prev = float((wi.event_high | wi.event_low).mean())
            check(f"{tag}/event_prevalence_nonzero", prev > 0, prevalence=prev)
            # distribution shift between test_id and test_ood (monitored variable)
            mon = "x_" + json.loads((d / "metadata.json").read_text())[0]["monitored"]
            a_id = tr.loc[tr.split == "test_id", mon]
            a_ood = tr.loc[tr.split == "test_ood", mon]
            if len(a_id) and len(a_ood):
                ks = ks_2samp(a_id, a_ood)
                checks[f"{tag}/shift_ks_monitored"] = {"pass": True, "informative": True,
                                                       "ks": float(ks.statistic), "p": float(ks.pvalue)}
                if regime == "B":
                    pcols = [c for c in tr if c.startswith("p_")]
                    meta = json.loads((d / "metadata.json").read_text())
                    rid = np.mean([np.max(np.abs(list(m["parameter_uncertainty_rel"].values()))) for m in meta
                                   if m["split"] == "test_id"])
                    rood = np.mean([np.max(np.abs(list(m["parameter_uncertainty_rel"].values()))) for m in meta
                                    if m["split"] == "test_ood"])
                    check(f"{tag}/ood_parameter_shift", rood > rid, mean_max_rel_id=rid, mean_max_rel_ood=rood,
                          n_param_cols=len(pcols))

    # reproducibility: regenerate one trajectory per system and compare exactly
    for system in SYSTEMS:
        d = root / system / "B"
        if not d.exists():
            continue
        tr = pd.read_parquet(d / "trajectories.parquet")
        tid = tr.trajectory_id.iloc[0]
        split, idx = tid.split("-B-")[1].rsplit("-", 1)
        rows, *_ = generate_trajectory(system, "B", split, int(idx))
        ref = tr[tr.trajectory_id == tid]
        col = f"x_{SYSTEMS[system].observed and list(SYSTEMS[system].observed)[0]}"
        same = np.array_equal(np.asarray(rows[col]), ref[col].to_numpy())
        check(f"{system}/reproducible_regeneration", same, trajectory=tid)

    out = ncp_paths.ROOT / "results" / "dataset_validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"dataset_validation_{a.profile}.json").write_text(json.dumps({"failures": fails, "checks": checks},
                                                                         indent=1, default=float))
    print(f"{len(checks) - len(fails)}/{len(checks)} checks passed; failures: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
