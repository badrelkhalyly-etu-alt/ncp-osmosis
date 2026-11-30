"""risk-aware placement evaluation experiment E2 (EXPLORATORY): multi-epoch evaluation of R3 predictive reservation.

Synthetic population (N agents, 2 small fast VE nodes, 1 large VF node, own PE). Each agent has a latent
urgency process: logit p_it = a_i + sqrt(rho) c_t + sqrt(1 - rho) e_it (AR(1) factors, phi = 0.8); urgent_it ~
Bernoulli(p_it). Urgent agents: high pressure, tight deadline (VF inadmissible), local PE barely meets the
deadline, finite conservative crossing time T_lo. A NEW placement needs T_lo > T_mig + T_guard (pioP v2);
coordinated exchanges/evictions need T_lo > T_mig,i + T_mig,j + T_guard.
Forecast available at t-1 for epoch t: p_hat = sigmoid(logit(p_true_next) + bias + sigma_f * eps), optionally
stale by `delay` epochs. Headroom for epoch t is computed from p_hat before urgencies are revealed.

Methods:
  B02 no headroom, unilateral            B03 no headroom + R1 exchanges
  B04 R3 consensus headroom, unilateral  B05 R3 consensus headroom + R1 exchanges (complete)
  B05c centralised exact aggregation + exchanges (coordinator outage prob -> no headroom that epoch)
  B05s static headroom (fixed fraction) + exchanges      B05o oracle headroom (true urgent demand) + exchanges
  B06 EDF greedy, B07 priority-preemptive greedy (re-allocate from scratch; evictions need time too)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from consensus_engine import average_consensus, random_connected_graph  # noqa: E402
from nash_engine.risk_game import RiskInstance, run_greedy, run_r1  # noqa: E402
from ncp_osmosis.reservation_r3 import (R3Config, aggregate_exact, aggregate_from_means, headroom,  # noqa: E402
                                        local_contributions)

METHODS = ("B02", "B03", "B04", "B05", "B05c", "B05s", "B05o", "B06", "B07")
BASE = dict(N=12, epochs=120, rho_true=0.3, sigma_f=0.5, bias=0.0, delay=0, z=1.0, rho_assumed=0.0, h_max=0.5,
            rounds=10, loss=0.0, outage=0.1, static_frac=0.25, mean_p=0.12, T_guard=1.0, T_mig_pe=1.0,
            mu=0.1)   # migration cost amortised over an expected ~5-epoch placement lifetime (0.5 / 5)


def sig(x):
    return 1 / (1 + np.exp(-x))


def population(rng, N):
    d = np.c_[rng.uniform(0.5, 1.2, N), rng.uniform(0.5, 1.5, N), rng.uniform(0.2, 0.8, N)]
    net = np.c_[rng.uniform(0.01, 0.04, (N, 2)), rng.uniform(0.15, 0.4, (N, 1))]
    E = np.c_[rng.uniform(0.3, 0.6, N), rng.uniform(0.2, 0.5, (N, 2)), rng.uniform(0.1, 0.3, N)]
    S = np.c_[np.full(N, 0.3), np.full((N, 2), 0.1), np.full(N, 0.4)]
    return dict(d=d, net=net, E=E, S=S, a=np.log(BASE["mean_p"] / (1 - BASE["mean_p"])) + rng.normal(0, 0.3, N))


INFRA = dict(b=np.array([0.08, 0.08, 0.12]), m=np.array([0.05, 0.05, 0.005]),
             C=np.array([[2.0, 2.5, 1.2], [2.0, 2.5, 1.2], [30.0, 40.0, 20.0]]))


def epoch_instance(pop, urgent, rng, prev, cfg, Hd=None):
    N = len(urgent)
    pi = np.where(urgent, rng.uniform(0.7, 1.0, N), rng.uniform(0.05, 0.35, N))
    D = np.where(urgent, rng.uniform(0.3, 0.45, N), rng.uniform(1.5, 4.0, N))
    L_pe = D * np.where(urgent, rng.uniform(0.9, 0.99, N), rng.uniform(0.6, 0.95, N))
    T_lo = np.where(urgent, rng.uniform(cfg["T_guard"] + 0.5, 12.0, N), np.inf)
    T_mig = np.c_[np.full(N, cfg["T_mig_pe"]), np.full((N, 2), 3.0), np.full(N, 10.0)]
    adm = np.ones((N, 4), bool)
    adm[:, 1:] = (T_lo[:, None] > T_mig[:, 1:] + cfg["T_guard"]) | (prev[:, None] == np.arange(1, 4)[None, :])
    kw = dict(pi=pi, D=D, d=pop["d"], L_pe=L_pe, net=pop["net"], E=pop["E"], S=pop["S"], T_mig=T_mig, ref=prev.copy(),
              T_lo=T_lo, T_guard=cfg["T_guard"], adm_ext=adm, mu=cfg["mu"], **INFRA)
    base = RiskInstance(**kw)
    if Hd is None:
        return base, base
    # no eviction by reservation: cap headroom by the capacity not used by currently non-eligible holders
    l_ne = base.loads(prev[None], mask_agents=(~urgent).astype(float))[0]
    Hd = np.minimum(Hd, np.maximum(INFRA["C"] - l_ne, 0))
    return base, RiskInstance(**kw, Hd=Hd, eligible=urgent.copy())


def time_repair(inst, prev, p):
    """Post-hoc time feasibility for greedy baselines: entering a node whose accessible capacity was not
    free requires the leavers' migrations first (break-before-make)."""
    p = p.copy()
    for i in np.flatnonzero((p != prev) & (p > 0)):
        k = p[i] - 1
        holders_prev = (prev == k + 1)
        free = INFRA["C"][k] - inst.d[holders_prev].sum(0)
        T = inst.T_mig[i, p[i]]
        if np.any(free < inst.d[i] - 1e-12):
            leavers = np.flatnonzero(holders_prev & (p != k + 1))
            T += max((inst.T_mig[j, p[j]] for j in leavers), default=0.0)
        if not inst.T_lo[i] > T + inst.T_guard:
            p[i] = 0
    return p


def run_setting(task):
    name, overrides, seed = task
    cfg = {**BASE, **overrides}
    rng = np.random.default_rng(seed)
    N, T = cfg["N"], cfg["epochs"]
    pop = population(rng, N)
    A = random_connected_graph(N, N // 2, rng)
    phi_f = 0.8
    c = 0.0; e = np.zeros(N)
    lat_hist, p_hat_hist = [], []
    prev = {m: np.zeros(N, int) for m in METHODS}
    acc = {m: {k: [] for k in ("urgent_served", "urgent_n", "phi", "rwl", "normal_Lt", "migrations", "evictions",
                               "exchanges", "idle_reserved", "reserved", "normal_on_fast")} for m in METHODS}
    msgs = 0
    r3 = R3Config(z=cfg["z"], rho=cfg["rho_assumed"], h_max=cfg["h_max"], rounds=cfg["rounds"])
    C_fast = INFRA["C"][:2]
    for t in range(T + 1):
        c = phi_f * c + np.sqrt(1 - phi_f ** 2) * rng.normal()
        e = phi_f * e + np.sqrt(1 - phi_f ** 2) * rng.normal(size=N)
        lat = pop["a"] + np.sqrt(cfg["rho_true"]) * c + np.sqrt(1 - cfg["rho_true"]) * e
        p_true = sig(lat)
        urgent = rng.random(N) < p_true
        # forecast for t+1 made now (conditional mean of the AR(1) latent, Jensen gap ignored)
        p_next = sig(pop["a"] + phi_f * (lat - pop["a"]))
        p_hat = sig(np.log(p_next / (1 - p_next)) + cfg["bias"] + cfg["sigma_f"] * rng.normal(size=N))
        lat_hist.append(lat); p_hat_hist.append(p_hat)
        if t == 0:
            continue
        ph = p_hat_hist[max(0, t - 1 - cfg["delay"])]          # forecast for epoch t, possibly stale
        state_rng = np.random.default_rng(seed * 100_003 + t)  # common epoch draws for all methods
        for m in METHODS:
            pv = prev[m]
            on_fast = (pv == 1) | (pv == 2)
            Hd = None
            if m in ("B04", "B05", "B05c", "B05o", "B05s"):
                x, v, s = local_contributions(ph, pop["d"], on_fast)
                if m in ("B04", "B05"):
                    res = average_consensus(np.c_[x, v, s], A, r3.rounds, loss=cfg["loss"], rng=rng)
                    est = res.estimates[0]                          # any agent's estimate (node agents use theirs)
                    M, V = aggregate_from_means(est[:3], est[3:6], est[6:9], N, r3.rho)
                    msgs += res.messages
                elif m == "B05c":
                    if rng.random() < cfg["outage"]:
                        M, V = np.zeros(3), np.zeros(3)
                    else:
                        M, V = aggregate_exact(x, v, s, r3.rho)
                elif m == "B05o":
                    M, V = (pop["d"] * (urgent & ~on_fast)[:, None]).sum(0), np.zeros(3)
                else:
                    M, V = cfg["static_frac"] * C_fast.sum(0), np.zeros(3)
                cfg_h = r3 if m != "B05o" else R3Config(z=0, rho=0, h_max=1.0)
                Hf = headroom(M, V, C_fast, np.zeros_like(C_fast), cfg_h)
                Hd = np.r_[Hf, np.zeros((1, 3))]
            ers = np.random.default_rng(state_rng.integers(1 << 62))
            base, inst = epoch_instance(pop, urgent, ers, pv, cfg, Hd)
            if m in ("B06", "B07"):
                p = time_repair(base, pv, run_greedy(base, "edf" if m == "B06" else "priority").profile)
                nex = 0
            else:
                r = run_r1(inst, start=pv, exchanges=m not in ("B02", "B04"))
                # same break-before-make time check for every method (covers sequences of unilateral moves)
                p, nex = time_repair(base, pv, r.profile), r.exchanges
            assert base.feasible(p)[0]
            Lt = base.norm_latency(p)[0]
            elig_fast = urgent & (base.adm[:, 1] | base.adm[:, 2])
            a = acc[m]
            a["urgent_n"].append(int(elig_fast.sum()))
            a["urgent_served"].append(int((elig_fast & ((p == 1) | (p == 2))).sum()))
            a["phi"].append(float(base.phi(p)[0])); a["rwl"].append(float((base.pi * Lt).sum()))
            a["normal_Lt"].append(float(Lt[~urgent].mean()) if (~urgent).any() else np.nan)
            a["migrations"].append(int((p != pv).sum()))
            a["evictions"].append(int((on_fast & ~urgent & ~((p == 1) | (p == 2))).sum()))
            a["exchanges"].append(nex)
            res_cpu = 0.0 if Hd is None else float(inst.Hd[:2, 0].sum())
            used = float(base.d[urgent & ((p == 1) | (p == 2)), 0].sum())
            a["reserved"].append(res_cpu / C_fast[:, 0].sum())
            a["idle_reserved"].append(max(res_cpu - used, 0.0) / C_fast[:, 0].sum())
            a["normal_on_fast"].append(int((~urgent & ((p == 1) | (p == 2))).sum()))
            prev[m] = p
    out = {}
    for m, a in acc.items():
        un = np.sum(a["urgent_n"])
        out[m] = {"urgent_service_rate": float(np.sum(a["urgent_served"]) / un) if un else None,
                  "urgent_epochs": int(un), **{k: float(np.nanmean(v)) for k, v in a.items()
                                                if k not in ("urgent_served", "urgent_n")}}
    return {"setting": name, "overrides": overrides, "seed": seed, "consensus_messages": msgs, "results": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=BASE["epochs"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    settings = {"base": {}}
    for k, vals in {"rho_true": [0.0, 0.8], "sigma_f": [0.0, 1.5], "bias": [-1.0, 1.0], "delay": [2, 5],
                    "z": [0.0, 3.0], "h_max": [0.25, 1.0], "rounds": [2, 30], "loss": [0.3], "outage": [0.0, 0.5],
                    "rho_assumed": [0.5], "mu": [0.5]}.items():
        for v in vals:
            settings[f"{k}={v}"] = {k: v}
    settings["rho_true=0.8,rho_assumed=0.5"] = {"rho_true": 0.8, "rho_assumed": 0.5}
    tasks = [(n, {**o, "epochs": a.epochs}, 1000 + s) for n, o in settings.items() for s in range(a.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(run_setting, tasks))
    outd = ncp_paths.ROOT / "results" / "risk_aware_placement" / "dynamic"
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "records.json").write_text(json.dumps(recs, default=float))
    agg = {}
    for n in settings:
        rs = [r for r in recs if r["setting"] == n]
        agg[n] = {m: {k: float(np.mean([r["results"][m][k] for r in rs if r["results"][m][k] is not None]))
                      for k in rs[0]["results"][m]} for m in METHODS}
        agg[n]["_consensus_messages_per_epoch"] = float(np.mean([r["consensus_messages"] for r in rs])) / a.epochs / 2
    (outd / "summary.json").write_text(json.dumps({"status": "EXPLORATORY", "base": BASE, "seeds": a.seeds,
                                                   "seconds": time.time() - t0, "summary": agg}, indent=1))
    cols = ("urgent_service_rate", "rwl", "phi", "normal_Lt", "migrations", "evictions", "exchanges", "reserved", "idle_reserved")
    lines = ["# risk-aware placement evaluation E2 — multi-epoch R3 evaluation (EXPLORATORY, synthetic urgency processes)", "",
             f"N = {BASE['N']}, {a.epochs} epochs, {a.seeds} seeds per setting. Means per epoch. urgent_service_rate = share of "
             "urgent agent-epochs (with a time-admissible fast placement) actually served on a fast node. "
             "reserved / idle_reserved = fraction of fast CPU capacity.", ""]
    for n, rows in agg.items():
        lines += [f"## {n}", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m in METHODS:
            lines.append(f"| {m} | " + " | ".join(f"{rows[m][k]:.3f}" for k in cols) + " |")
        lines += ["", f"Consensus messages per epoch (B04/B05): {rows['_consensus_messages_per_epoch']:.0f}", ""]
    (outd / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:20]))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
