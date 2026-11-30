"""physical prediction benchmark - predictor benchmark (EXPLORATORY; no confirmatory claims).

    python experiments/prediction_benchmark/run_benchmark.py --profile smoke --budget smoke          # CPU smoke (minutes)
    python experiments/prediction_benchmark/run_benchmark.py --profile full  --budget full           # full local CPU run
    python experiments/prediction_benchmark/run_benchmark.py --systems water_tank --regimes A B      # subset

For each (system, regime): fit P01-P11 on train (val for checkpoint/tuning), conformalize on
calib, evaluate on test_id and test_ood. Writes results/prediction_benchmark/<profile>/<system>_<regime>.json
and an execution log. P11 is an ORACLE upper bound (true state & parameters).
"""
import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

import torch  # noqa: E402

from pil import predictors as P  # noqa: E402
from pil.models import MODELS  # noqa: E402
from pil.data import load_split  # noqa: E402
from pil.evaluate import MAIN_ALPHA, REGISTRY_MON, conformal_quantiles, evaluate, intervals, measure_latency  # noqa: E402
import numpy as np  # noqa: E402

BUDGETS = {
    "smoke": {"steps": 150, "batch": 128, "width": 64, "depth": 2, "val_every": 50, "calib_steps": 30,
              "members": 3, "n_colloc": 4, "n_data_points": 4},
    "full": {"steps": 2000, "batch": 256, "width": 128, "depth": 3, "val_every": 250, "calib_steps": 150,
             "members": 5, "n_colloc": 8, "n_data_points": 8},
}


def run_one(profile, system, regime, budget, log):
    t0 = time.time()
    tr = load_split(profile, system, regime, "train")
    va = load_split(profile, system, regime, "val")
    ca = load_split(profile, system, regime, "calib", with_hidden=True)
    tests = {s: load_split(profile, system, regime, s, with_hidden=True) for s in ("test_id", "test_ood")}
    log(f"[{system}/{regime}] windows train={len(tr.win_row)} val={len(va.win_row)} calib={len(ca.win_row)} "
        f"test_id={len(tests['test_id'].win_row)} test_ood={len(tests['test_ood'].win_row)}")
    cal = P.CalibratedODE()
    preds = [P.Persistence(), P.Ridge(), P.MLP(), P.GRU(), P.NominalODE(), cal, P.EKF(),
             P.GreyBox(calibrated=cal), P.PINN()]
    out = {"system": system, "regime": regime, "budget": budget, "predictors": {}}
    arch = {}
    for pr in preds:
        ts = time.time()
        pr.fit(tr, va, budget)
        log(f"  fit {pr.code} {pr.name}: {time.time() - ts:.1f}s")
    preds.append(P.EnsemblePINN(budget["members"], base=preds[-1]))
    ts = time.time()
    preds[-1].fit(tr, va, budget)
    log(f"  fit P10 ensemble_pinn (+{budget['members'] - 1} members): {time.time() - ts:.1f}s")
    preds.append(P.Oracle())
    for pr in preds:
        try:
            mu_c, sd_c = pr.predict(ca)
            q = conformal_quantiles(mu_c, sd_c, ca.ycf)
            rec = {"code": pr.code, "name": pr.name, "oracle": pr.oracle, "uses_physics": pr.uses_physics}
            for split, ws in tests.items():
                lat = measure_latency(pr, ws)
                mu, sd = pr.predict(ws)
                rec[split] = evaluate(ws, mu, sd, q, lat)
                vi = list(MODELS[system].observed).index(REGISTRY_MON[system])
                lo, hi = intervals(mu, sd, {MAIN_ALPHA: q[MAIN_ALPHA]})[MAIN_ALPHA]
                arch.setdefault(split, {})[pr.code] = np.stack([mu[:, :, vi].numpy(), lo[:, :, vi].numpy(),
                                                                hi[:, :, vi].numpy()])
            if isinstance(pr, (P.CalibratedODE,)) and hasattr(pr, "log_mult"):
                rec["learned_multipliers"] = pr.multipliers()
            if isinstance(pr, P.PINN):
                rec["learned_multipliers"] = {k: float(torch.exp(v)) for k, v in pr.log_mult.items()}
                rec["physics_residual_test_id"] = pr.residual(tests["test_id"])
                rec["training_curve_every50"] = pr.curve[::50]
            out["predictors"][pr.code] = rec
            m = rec["test_id"]
            mon = [k for k in m if k.startswith("rmse_") and k.endswith("_traj_mean")]
            log(f"  {pr.code:4s} {pr.name:26s} " + " ".join(f"{k[5:-10]}={m[k]:.4g}" for k in mon)
                + f" cov90={m['coverage_obs']['0.1']:.2f} rec={m['event_conservative']['recall']:.2f}"
                  f" FAR={m['event_conservative']['false_alarm_rate']:.2f}")
        except Exception as e:  # failures are archived, never silently dropped
            out["predictors"][pr.code] = {"code": pr.code, "name": pr.name, "error": repr(e),
                                          "traceback": traceback.format_exc()}
            log(f"  {pr.code} FAILED: {e!r}")
    out["wall_seconds"] = time.time() - t0
    out["_archive"] = {split: {"pred": arch.get(split, {}), "t_cross": ws.t_cross, "event": ws.event,
                               "win_traj": ws.win_traj, "win_row": ws.win_row,
                               "y_last_mon": ws.y_last[:, list(MODELS[system].observed).index(REGISTRY_MON[system])].numpy()}
                       for split, ws in tests.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    ap.add_argument("--budget", default=None)
    ap.add_argument("--systems", nargs="*", default=["water_tank", "dc_motor", "hvac", "thermal_process"])
    ap.add_argument("--regimes", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads or 2)   # small-op workloads: oversubscription slows training
    budget = BUDGETS[a.budget or a.profile]
    out_dir = ncp_paths.ROOT / "results" / "prediction_benchmark" / a.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / f"execution_log_{'_'.join(a.systems)}_{''.join(a.regimes)}.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    log(f"physical prediction benchmark start profile={a.profile} budget={budget} python={platform.python_version()} "
        f"torch={torch.__version__} threads={torch.get_num_threads()} host={platform.platform()}")
    for system in a.systems:
        for regime in a.regimes:
            res = run_one(a.profile, system, regime, budget, log)
            arch = res.pop("_archive")
            flat = {}
            for split, d in arch.items():
                for code, arr in d["pred"].items():
                    flat[f"{split}__{code}"] = arr        # (3, Nw, H): mean, lo90, hi90 of the monitored var
                for k in ("t_cross", "event", "win_traj", "win_row", "y_last_mon"):
                    flat[f"{split}__{k}"] = np.asarray(d[k])
            np.savez_compressed(out_dir / f"{system}_{regime}_predictions.npz", **flat)
            (out_dir / f"{system}_{regime}.json").write_text(json.dumps(res, indent=1, default=float))
    log("physical prediction benchmark done")


if __name__ == "__main__":
    main()
