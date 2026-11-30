"""risk-aware placement evaluation, Decision 4: coverage audit of the physical prediction benchmark (v1) conformal intervals (EXPLORATORY).

From the archived 90 % split-conformal bands (results/prediction_benchmark/full/*_predictions.npz, scores were
computed against NOISY observations on the calib split) and the noise-free counterfactual truth
(reloaded from the dataset), per predictor and split:
  cov_obs_marg    marginal pointwise coverage of noisy observations
  cov_true_marg   marginal pointwise coverage of the noise-free truth
  cov_simul       simultaneous coverage: fraction of windows whose WHOLE truth trajectory over H lies
                  in the band (no Bonferroni / sup-norm calibration was applied, so this is NOT
                  expected to reach 90 %)
  fc_on_time      first-crossing reliability: P(conservative T_lo <= true crossing time | true crossing)
  fc_late         P(no conservative warning, or warning after the true crossing | true crossing)
  fc_false        P(conservative crossing predicted | no true crossing within H)
Marginal 90 % coverage is NOT a physical safety guarantee; this audit quantifies the gap.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from ncp_osmosis.pioP import SYSTEM_RISK, time_to_threshold  # noqa: E402
from pil.data import load_split  # noqa: E402
from pil.evaluate import REGISTRY_MON  # noqa: E402
from pil.models import MODELS  # noqa: E402

MON = {"water_tank": "h", "dc_motor": "T_w", "hvac": "T_in", "thermal_process": "T"}


def main():
    src = ncp_paths.ROOT / "results" / "prediction_benchmark" / "full"
    out = {}
    for f in sorted(src.glob("*_predictions.npz")):
        system, regime = f.stem.replace("_predictions", "").rsplit("_", 1)
        sr = SYSTEM_RISK[system]
        z = np.load(f)
        for split in ("test_id", "test_ood"):
            ws = load_split("full", system, regime, split, with_hidden=False)
            assert np.array_equal(ws.win_row, z[f"{split}__win_row"]) and np.array_equal(ws.win_traj, z[f"{split}__win_traj"])
            vi = list(MODELS[system].observed).index(REGISTRY_MON[system])
            xt = ws.xcf_obs[:, :, vi].numpy()
            yo = ws.ycf[:, :, vi].numpy()
            t_true = z[f"{split}__t_cross"]
            ev = np.isfinite(t_true)
            res = {}
            for code in sorted({k.split("__")[1] for k in z.files if k.startswith(split + "__P")}):
                mu, lo, hi = z[f"{split}__{code}"]
                m = ~np.isnan(yo)
                inside_t = (xt >= lo) & (xt <= hi)
                T_lo = time_to_threshold(lo, hi, sr)
                warned = np.isfinite(T_lo)
                res[code] = {
                    "cov_obs_marg": float(((yo >= lo) & (yo <= hi))[m].mean()),
                    "cov_true_marg": float(inside_t.mean()),
                    "cov_simul": float(inside_t.all(1).mean()),
                    "fc_on_time": float((warned[ev] & (T_lo[ev] <= t_true[ev])).mean()) if ev.any() else None,
                    "fc_late": float((~warned[ev] | (T_lo[ev] > t_true[ev])).mean()) if ev.any() else None,
                    "fc_false": float(warned[~ev].mean()) if (~ev).any() else None,
                    "n_windows": int(len(t_true)), "n_true_crossings": int(ev.sum()),
                }
            out[f"{system}/{regime}/{split}"] = res
            print(system, regime, split, "P04", {k: round(v, 3) for k, v in res["P04"].items() if isinstance(v, float)}, flush=True)
    d = ncp_paths.ROOT / "results" / "risk_aware_placement"
    d.mkdir(exist_ok=True)
    (d / "coverage_audit.json").write_text(json.dumps({"status": "EXPLORATORY", "source": "results/prediction_benchmark/full (v1)",
                                                       "alpha": 0.1, "results": out}, indent=1))
    # aggregate table
    codes = sorted(next(iter(out.values())).keys())
    lines = ["# risk-aware placement evaluation coverage audit (90 % split-conformal bands of physical prediction benchmark v1; EXPLORATORY)", "",
             "Mean over 16 system x regime cells per split. Marginal 90 % coverage is not a safety guarantee.", "",
             "| code | split | cov obs (marg.) | cov truth (marg.) | simultaneous (truth, whole H) | first-crossing on time | late/missed | false warning |",
             "|---|---|---|---|---|---|---|---|"]
    agg = {}
    for split in ("test_id", "test_ood"):
        for c in codes:
            rows = [v[c] for k, v in out.items() if k.endswith(split)]
            g = {q: float(np.mean([r[q] for r in rows if r[q] is not None])) for q in
                 ("cov_obs_marg", "cov_true_marg", "cov_simul", "fc_on_time", "fc_late", "fc_false")}
            g["min_cov_simul"] = float(min(r["cov_simul"] for r in rows))
            agg[f"{c}/{split}"] = g
            lines.append(f"| {c} | {split} | {g['cov_obs_marg']:.3f} | {g['cov_true_marg']:.3f} | {g['cov_simul']:.3f} (min {g['min_cov_simul']:.2f}) | "
                         f"{g['fc_on_time']:.3f} | {g['fc_late']:.3f} | {g['fc_false']:.3f} |")
    (d / "coverage_audit.txt").write_text("\n".join(lines), encoding="utf-8")
    (d / "coverage_audit_aggregate.json").write_text(json.dumps(agg, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
