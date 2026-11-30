"""physical prediction benchmark / Task 5 - EXPLORATORY decision-aware predictor benchmark.

Every predictor's archived test intervals (results/prediction_benchmark/<profile>/*_predictions.npz) are fed
through the SAME PIOP, deadline, admissibility and placement game (conflict-free best response,
frozen epoch). Reference = TRUTH-INFORMED decisions computed from the true counterfactual
crossing time (U = 0). No end-to-end NCP-Osmosis claim is made here: infrastructure is a fixed
synthetic snapshot and the game has the known limitation F1 (no cross-agent priority).

    python experiments/prediction_benchmark/decision_benchmark.py --profile full
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402

sys.path.insert(0, str(ncp_paths.ROOT / "placement"))
from nash_engine import Agent, PlacementGame, Strategy, conflict_free_rounds  # noqa: E402
from ncp_osmosis.pioP import SYSTEM_RISK, PIOPConfig, admissible, admissible_v1, components, pressure  # noqa: E402

TIERS = ("PE", "VE", "VF")
# synthetic infrastructure snapshot, scaled to each process time scale (seconds)
TIER_LAT = {"water_tank": {"VE": 0.05, "VF": 0.4}, "dc_motor": {"VE": 0.05, "VF": 0.4},
            "hvac": {"VE": 0.05, "VF": 0.4}, "thermal_process": {"VE": 0.05, "VF": 0.4}}
TIER_MIG = {"VE": 3.0, "VF": 10.0}         # container redeploy + state sync [s] (assumed, not measured)
N_AGENTS, N_EPOCHS = 8, 40
CFG = PIOPConfig()


def build_game(c, pi, adm, rng_lat):
    """Current game (formal_model S6): theta = w1*max(Pi,eps)+w3; VE small capacity, VF larger."""
    w1, w2, w3 = 1.0, 0.3, 0.2
    agents = []
    for i in range(len(pi)):
        th = w1 * max(pi[i], 0.05) + w3
        s = [Strategy("PE", np.zeros(2), own_cost=w1 * max(pi[i], 0.05) * 5.0 + w2 * 0.2, admissible=True),
             Strategy("VE", np.array([1.0, 0.0]), own_cost=w1 * max(pi[i], 0.05) * 1.0 + w2 * 1.0,
                      admissible=bool(adm["VE"][i])),
             Strategy("VF", np.array([0.0, 1.0]), own_cost=w1 * max(pi[i], 0.05) * 2.5 + w2 * 0.6,
                      admissible=bool(adm["VF"][i]))]
        agents.append(Agent(f"a{i}", th, s))
    return PlacementGame(np.array([0.5, 0.8]), np.array([0.6, 0.1]), np.array([3.0, 8.0]), agents)


def decide(c, pi, adm):
    g = build_game(c, pi, adm, None)
    res = conflict_free_rounds(g, g.all_local_profile(), eps=1e-9)
    return np.array([TIERS[s] for s in res.profile]), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--rule", choices=["v1", "v2"], default="v2",
                    help="v1 = frozen physical prediction benchmark rule (no T_guard in migration guard); v2 = formal_model S5 ")
    a = ap.parse_args()
    global ADM
    if a.rule == "v1":
        ADM = lambda c, sr, system: admissible_v1(c, TIER_LAT[system], TIER_MIG)  # noqa: E731
    else:
        ADM = lambda c, sr, system: admissible(c, sr, TIER_LAT[system], TIER_MIG)  # noqa: E731
    d = ncp_paths.ROOT / "results" / "prediction_benchmark" / a.profile
    summary = {}
    for f in sorted(d.glob("*_predictions.npz")):
        system, regime = f.stem.replace("_predictions", "").rsplit("_", 1)
        sr = SYSTEM_RISK[system]
        z = np.load(f)
        for split in ("test_id", "test_ood"):
            codes = sorted({k.split("__")[1] for k in z.files if k.startswith(split + "__P")})
            t_true = z[f"{split}__t_cross"]
            Nw = len(t_true)
            rng = np.random.default_rng(12345)
            epochs = [rng.choice(Nw, N_AGENTS, replace=False) for _ in range(N_EPOCHS)]
            lat_obs = rng.uniform(0.02, 0.5, (N_EPOCHS, N_AGENTS))
            work = rng.uniform(0.1, 0.9, (N_EPOCHS, N_AGENTS))
            # truth-informed reference components (exact crossing time, U = 0)
            ref = []
            for e, idx in enumerate(epochs):
                T = t_true[idx]
                Hs = sr.H * sr.Tr
                D = np.minimum(sr.D_ctl, 0.5 * (T - sr.T_guard))
                c = {"T_lo": T, "R": np.where(np.isfinite(T), 1 - np.exp(-Hs / T), 0.0), "U": np.zeros(len(T)),
                     "D": D, "emergency": D <= 0, "W": work[e],
                     "Q": np.where(D > 0, np.clip(lat_obs[e] / np.maximum(D, 1e-9), 0, 1), 1.0)}
                adm = ADM(c, sr, system)
                ref.append((c, pressure(c, CFG), adm, decide(c, pressure(c, CFG), adm)[0]))
            res = {}
            for code in codes:
                mu, lo, hi = z[f"{split}__{code}"]
                m = {"R_abs_err": [], "pi_spearman": [], "false_emergency": 0, "missed_emergency": 0,
                     "unsafe_admission": 0, "over_restriction": 0, "placement_agreement": [], "deadline_err_s": [],
                     "n_agents": 0, "n_true_emergency": 0, "remote_share": [], "nash_rounds": []}
                for e, idx in enumerate(epochs):
                    c = components(lo[idx], hi[idx], sr, lat_obs[e], work[e])
                    pi = pressure(c, CFG)
                    adm = ADM(c, sr, system)
                    place, gres = decide(c, pi, adm)
                    rc, rpi, radm, rplace = ref[e]
                    m["R_abs_err"] += np.abs(c["R"] - rc["R"]).tolist()
                    if np.std(rpi) > 0 and np.std(pi) > 0:
                        m["pi_spearman"].append(float(spearmanr(pi, rpi).statistic))
                    m["false_emergency"] += int((c["emergency"] & ~rc["emergency"]).sum())
                    m["missed_emergency"] += int((~c["emergency"] & rc["emergency"]).sum())
                    for tier in ("VE", "VF"):
                        m["unsafe_admission"] += int((adm[tier] & ~radm[tier]).sum())
                        m["over_restriction"] += int((~adm[tier] & radm[tier]).sum())
                    m["placement_agreement"].append(float((place == rplace).mean()))
                    fin = np.isfinite(c["D"]) & np.isfinite(rc["D"])
                    m["deadline_err_s"] += (c["D"][fin] - rc["D"][fin]).tolist()
                    m["n_agents"] += len(idx)
                    m["n_true_emergency"] += int(rc["emergency"].sum())
                    m["remote_share"].append(float((place != "PE").mean()))
                    m["nash_rounds"].append(gres.iterations)
                res[code] = {"R_mae": float(np.mean(m["R_abs_err"])),
                             "pi_rank_corr_mean": float(np.mean(m["pi_spearman"])) if m["pi_spearman"] else None,
                             "false_emergency": m["false_emergency"], "missed_emergency": m["missed_emergency"],
                             "n_true_emergency": m["n_true_emergency"], "unsafe_admissions": m["unsafe_admission"],
                             "over_restrictions": m["over_restriction"], "n_agent_decisions": m["n_agents"],
                             "placement_agreement_with_truth": float(np.mean(m["placement_agreement"])),
                             "deadline_bias_s": float(np.mean(m["deadline_err_s"])) if m["deadline_err_s"] else None,
                             "remote_share": float(np.mean(m["remote_share"])),
                             "nash_rounds_mean": float(np.mean(m["nash_rounds"]))}
            summary[f"{system}/{regime}/{split}"] = res
    out = ncp_paths.ROOT / "results" / "prediction_benchmark" / a.profile / ("decision_benchmark.json" if a.rule == "v1" else "decision_benchmark_v2.json")
    out.write_text(json.dumps({"status": "EXPLORATORY", "admissibility_rule": a.rule, "n_agents_per_epoch": N_AGENTS, "n_epochs": N_EPOCHS,
                               "tier_latency_s": TIER_LAT, "tier_migration_s": TIER_MIG, "piop": CFG.__dict__,
                               "results": summary}, indent=1))
    print(f"wrote {out} ({len(summary)} system/regime/split entries)")


if __name__ == "__main__":
    main()
