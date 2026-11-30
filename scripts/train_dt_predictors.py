"""Train the Digital-Twin forecasters used from MQTT and digital-twin integration on (project decision: P04 GRU default, P03 MLP light).

Same code, budget (BUDGETS['full']) and conformal procedure as physical prediction benchmark; trained on the regime-B train split,
checkpoint on val, conformalised on calib. Saves digital_twins/models/dt/<system>_<code>.pkl (gitignored) and a manifest
with SHA256 hashes and the TEST-split RMSE re-computed as a consistency check against physical prediction benchmark v1.
This is an engineering artefact for integration, NOT a new predictor evaluation.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402
from digital_twin_engine.twin import ForecastModel  # noqa: E402
from pil import predictors as P  # noqa: E402
from pil.data import load_split  # noqa: E402
from pil.evaluate import MAIN_ALPHA, REGISTRY_MON, conformal_quantiles  # noqa: E402
from pil.models import MODELS  # noqa: E402

from run_gate3 import BUDGETS  # noqa: E402

SYSTEMS = ("water_tank", "dc_motor", "hvac", "thermal_process")


def train(task):
    system, code, regime = task
    torch.set_num_threads(2)
    b = BUDGETS["full"]
    tr, va = load_split("full", system, regime, "train"), load_split("full", system, regime, "val")
    ca = load_split("full", system, regime, "calib")
    te = load_split("full", system, regime, "test_id")
    pr = {"P03": P.MLP, "P04": P.GRU}[code]()
    t = time.time()
    pr.fit(tr, va, b)
    mu, sd = pr.predict(ca)
    q = conformal_quantiles(mu, sd, ca.ycf)[MAIN_ALPHA].numpy()
    fm = ForecastModel(system, code, pr, q, f"full/{regime}/train (val ckpt, calib conformal), budget=full, seed=0")
    out = ncp_paths.ROOT / "digital_twins" / "models" / "dt" / f"{system}_{code}.pkl"
    fm.save(out)
    vi = list(MODELS[system].observed).index(REGISTRY_MON[system])
    mt, _ = pr.predict(te)
    rmse = float(torch.sqrt(torch.nanmean((mt[:, :, vi] - te.xcf_obs[:, :, vi]) ** 2)))
    return {"system": system, "code": code, "regime": regime, "file": str(out.relative_to(ncp_paths.ROOT)),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "train_seconds": time.time() - t,
            "test_id_rmse_window_pooled": rmse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="B")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, str(ncp_paths.ROOT / "scripts"))
    tasks = [(s, c, a.regime) for s in SYSTEMS for c in ("P04", "P03")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(train, tasks))
    man = ncp_paths.ROOT / "digital_twins" / "models" / "dt" / "manifest.json"
    man.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "models": res}, indent=1))
    for r in res:
        print(r["system"], r["code"], f"{r['train_seconds']:.0f}s", f"rmse={r['test_id_rmse_window_pooled']:.4g}")


if __name__ == "__main__":
    main()
