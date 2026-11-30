"""local-versus-remote control evaluation bounded exploratory pilot (protocol docs/control_evaluation_protocol.pdf amendment 1). Uses results/control_evaluation/tuning.json.

Local controllers (C01, C03) do not use the network, so they run once per (condition, seed) and are
compared against every network setting (they are network-independent by construction).
Outputs results/control_evaluation/pilot/*.json and a progress log. Wall-clock cap: 3 h (protocol section 10).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from ncp_control import RunCfg, run  # noqa: E402

OUT = ncp_paths.ROOT / "results" / "control_evaluation" / "pilot"
DELAYS = {"water_tank": (0.02, 0.1, 0.5, 2.0), "hvac": (0.5, 5.0, 60.0)}
SENS_D = {"water_tank": 0.1, "hvac": 5.0}
OUTAGE = {"water_tank": (600.0, 900.0), "hvac": (86400 + 12 * 3600.0, 86400 + 14 * 3600.0)}
SEEDS = range(5)
CAP_S = 3 * 3600


def tasks(tun):
    T = []
    for system in ("water_tank", "hvac"):
        g = (tun["pi_best"][system]["kp"], tun["pi_best"][system]["ki"])
        nloc = tun["local_N_by_sigma"][system]["50.0"]
        ladder_min = min(int(k) for k in tun["mpc_solve_ms_p95"][system])
        base = dict(gains=g, local_N=nloc or ladder_min, sigma_edge=50.0)
        for cond in ("nominal", "disturbed"):
            for s in SEEDS:
                for c in ("C01", "C03"):
                    T.append((f"{system}__{cond}__{c}__local__s{s}", RunCfg(system, c, cond, s, **base)))
                for c in ("C02", "C04", "C05", "C06"):
                    for d in DELAYS[system]:
                        for p in (0.0, 0.2):
                            T.append((f"{system}__{cond}__{c}__d{d}_p{p}__s{s}",
                                      RunCfg(system, c, cond, s, delay=d, loss=p, **base)))
        for s in SEEDS:
            for c in ("C01", "C02", "C03", "C04", "C05", "C06"):
                T.append((f"{system}__disturbed__{c}__miss0.3__s{s}",
                          RunCfg(system, c, "disturbed", s, delay=SENS_D[system], p_miss=0.3, **base)))
                T.append((f"{system}__disturbed__{c}__outage__s{s}",
                          RunCfg(system, c, "disturbed", s, delay=SENS_D[system], outage=OUTAGE[system], **base)))
    return T


def one(item):
    name, cfg = item
    t = time.time()
    r = run(cfg)
    r["name"], r["wall_s"] = name, time.time() - t
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tun = json.loads((ncp_paths.ROOT / "results" / "control_evaluation" / "tuning.json").read_text())
    todo = [t for t in tasks(tun) if not (OUT / f"{t[0]}.json").exists()]
    t0 = time.time()
    log = open(OUT / "progress.log", "a")
    log.write(f"{time.strftime('%H:%M:%S')} start {len(todo)} runs\n"); log.flush()
    workers = int(os.environ.get("NCP_WORKERS", "3"))
    # heaviest first (tank MPC) to balance the pool
    todo.sort(key=lambda t: (t[1].system != "water_tank", t[1].ctrl not in ("C04", "C05", "C06", "C03")))
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(one, t): t[0] for t in todo}
        n = 0
        for f in as_completed(futs):
            r = f.result()
            (OUT / f"{r['name']}.json").write_text(json.dumps(r, default=float))
            n += 1
            if n % 20 == 0:
                log.write(f"{time.strftime('%H:%M:%S')} {n}/{len(todo)} elapsed {time.time() - t0:.0f}s\n"); log.flush()
            if time.time() - t0 > CAP_S:
                log.write(f"{time.strftime('%H:%M:%S')} WALL-CLOCK CAP REACHED after {n} runs: stopping\n"); log.flush()
                for g in futs:
                    g.cancel()
                break
    log.write(f"{time.strftime('%H:%M:%S')} done {n} runs in {time.time() - t0:.0f}s\n"); log.close()


if __name__ == "__main__":
    main()
