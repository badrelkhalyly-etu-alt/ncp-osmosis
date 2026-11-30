"""Generate every manuscript figure from ARCHIVED results only (no experiment is run).
Output: figures/*.pdf, figure_sources.json (input files + SHA-256 per figure, line-ending independent) and
figure_data.json (every plotted number, 10 significant digits) so that a re-run anywhere (e.g. Colab) can be compared
numerically with the committed figures. PDFs are written without timestamps (deterministic for a given matplotlib)."""
import glob
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402

R = ncp_paths.ROOT / "results"
OUT = ncp_paths.ROOT / "figures"
(OUT / "png").mkdir(parents=True, exist_ok=True)
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
     "green": "#008300", "violet": "#6250d6", "grey": "#8a8984", "ink": "#0b0b0b", "ink2": "#52514e"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "xtick.color": C["ink2"],
                     "ytick.color": C["ink2"], "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
                     "pdf.fonttype": 42})
SOURCES = {}
FIGDATA = {}
MONITORED = {"water_tank": "h", "hvac": "T_in", "dc_motor": "T_w", "thermal_process": "T"}


def sha(p):
    """SHA-256 of the file with CRLF normalised to LF (git checkouts differ between Windows and Linux)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def rnd(x):
    """Round floats to 10 significant digits for cross-platform comparison."""
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.10g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def save(fig, name, inputs, bottom=0.0):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "Creator": "scripts/make_figures.py"})
    fig.savefig(OUT / "png" / f"{name}.png", dpi=150, metadata={"Software": None})   # raster copy for visual comparison
    plt.close(fig)
    SOURCES[name] = {str(Path(p).relative_to(ncp_paths.ROOT)): sha(p) for p in inputs}


def fig_predictors():
    files = sorted(glob.glob(str(R / "prediction_benchmark/full/*_[ABCD].json")))
    ratios = {}
    names = {}
    for f in files:
        J = json.loads(Path(f).read_text())
        P, mon = J["predictors"], MONITORED[J["system"]]
        for split in ("test_id", "test_ood"):
            def val(code):
                return P[code][split][f"rmse_{mon}_traj_mean"]   # monitored variable, trajectory-mean RMSE (physical prediction benchmark table)
            o = val("P11")
            for code, rec in P.items():
                names[code] = rec["name"]
                if code != "P11":
                    ratios.setdefault(code, []).append(val(code) / o)
    gm = {k: float(np.exp(np.mean(np.log(v)))) for k, v in ratios.items()}
    order = sorted(gm, key=gm.get)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, k in enumerate(order):
        pinn = k in ("P09", "P10")
        ax.barh(i, gm[k], color=C["orange"] if pinn else C["blue"], height=0.6, hatch="////" if pinn else None, edgecolor="white")
        ax.text(gm[k] + 0.02, i, f"{gm[k]:.2f}", va="center", fontsize=7, color=C["ink"])
    ax.set_yticks(range(len(order)), [f"{k} {names[k]}" for k in order])
    ax.invert_yaxis()
    ax.axvline(1.0, color=C["ink2"], lw=0.8, ls="--")
    ax.set_xlabel("RMSE / oracle RMSE\n(geometric mean over 32 cells)")
    ax.grid(axis="y", visible=False)
    FIGDATA["fig_predictors"] = {"geomean_rmse_over_oracle": gm}
    save(fig, "fig_predictors", files)
    return gm


def fig_contention():
    f = R / "mechanism_analysis/shadow_summary.json"
    g = json.loads(f.read_text())["groups"]
    ns = [6, 12, 18]
    keys = ["disturbed/n6", "disturbed/n12", "disturbed/n18"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for meth, col, lab in (("B01", C["grey"], "B01 original game"), ("B03", C["blue"], "B03 R1 (risk-aware + exchanges)"),
                           ("B07", C["orange"], "B07 priority re-allocation")):
        axs[0].plot(ns, [100 * g[k][meth]["gap"] for k in keys], marker="o", ms=5, color=col, label=lab)
        axs[1].plot(ns, [g[k][meth]["critical_mean_Lt"] for k in keys], marker="o", ms=5, color=col, label=lab)
    axs[0].set_ylabel("gap to MILP optimum of Φ [%]")
    axs[1].set_ylabel("critical-agent latency (normalised)")
    for a in axs:
        a.set_xlabel("objects sharing the infrastructure")
        a.set_xticks(ns)
    axs[1].legend(fontsize=7, loc="lower right")
    FIGDATA["fig_contention"] = {m: {"gap_pct": [100 * g[k][m]["gap"] for k in keys], "critical_latency": [g[k][m]["critical_mean_Lt"] for k in keys]} for m in ("B01", "B03", "B07")}
    save(fig, "fig_contention", [f])


def fig_k8s():
    f = R / "kubernetes_validation/k8s_results.json"
    k = json.loads(f.read_text())
    rows = [("K4 relocation edge↔fog\n(control gap)", [x["control_gap_s"] for x in k["K4_relocation"]]),
            ("K5 failover, hot standby\n(replicas = 2)", [x["kill_to_control_restored_s"] for x in k["K5_failover_replicas2"]]),
            ("K5 failover, reschedule\n(replicas = 1)", [x["kill_to_control_restored_s"] for x in k["K5_failover_replicas1"]]),
            ("K6 ledger loss\n(reconciled)", [x["reconciled_s"] for x in k["K6_ledger_loss"]]),
            ("K7 node drain\n(control restored)", [k["K7_drain"]["drain_to_control_restored_s"]])]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rng = np.random.default_rng(0)
    for i, (lab, v) in enumerate(rows):
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=16, color=C["blue"], edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=C["ink"], lw=1.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("time [s] (dots: trials; bar: median)")
    ax.set_xlim(0, 5)
    ax.grid(axis="y", visible=False)
    FIGDATA["fig_k8s"] = {r[0].replace(chr(10), " "): r[1] for r in rows}
    save(fig, "fig_k8s", [f])


def _g(sys_, cond, c, st, s):
    p = R / "control_evaluation/pilot" / f"{sys_}__{cond}__{c}__{st}__s{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fig_tank():
    delays = (0.02, 0.1, 0.5, 2.0)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    inputs = []
    for ax, loss in zip(axs, (0.0, 0.2)):
        for c, col, lab in (("C02", C["grey"], "C02 remote PI"), ("C04", C["violet"], "C04 remote MPC (naive)"),
                            ("C05", C["aqua"], "C05 delay-aware packetised MPC")):
            m = [np.mean([_g("water_tank", "disturbed", c, f"d{d}_p{loss}", s)["iae"] for s in range(5)]) for d in delays]
            ax.plot(delays, m, marker="o", ms=5, color=col, label=lab)
            FIGDATA.setdefault("fig_tank_delay", {})[f"{c}_loss{loss}"] = m
        for c, col, lab, ls in (("C01", C["orange"], "C01 local PI (tuned)", "--"),
                                ("C03", C["yellow"], "C03 local MPC N=20 (timing defect, see audit)", ":")):
            v = np.mean([_g("water_tank", "disturbed", c, "local", s)["iae"] for s in range(5)])
            ax.axhline(v, color=col, ls=ls, lw=1.5, label=lab)
            FIGDATA.setdefault("fig_tank_delay", {})[f"{c}_local"] = v
        ax.set_xscale("log")
        ax.set_xticks(delays, [str(d) for d in delays])
        ax.set_xlabel("one-way delay [s]")
        ax.set_title(f"message loss {int(loss * 100)} %", fontsize=8, loc="left")
    axs[0].set_ylabel("IAE [m·s] (mean of 5 seeds)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=3)
    inputs = sorted(glob.glob(str(R / "control_evaluation/pilot/water_tank__disturbed__*.json")))
    save(fig, "fig_tank_delay", inputs, bottom=0.2)


def fig_hvac():
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    pts = [("C01", "local", C["orange"], "C01 local PI"), ("C03", "local", C["yellow"], "C03 local MPC"),
           ("C04", "d5.0_p0.0", C["violet"], "C04 remote MPC"), ("C05", "d5.0_p0.0", C["aqua"], "C05 packetised MPC"),
           ("C04", "d5.0_p0.2", C["magenta"], "C04, 20 % loss"), ("C06", "d5.0_p0.0", C["grey"], "C06 hybrid (unvalidated)")]
    for c, st, col, lab in pts:
        rs = [_g("hvac", "disturbed", c, st, s) for s in range(5)]
        ax.scatter([r["energy_kWh"] for r in rs], [r["comfort_Kh"] for r in rs], s=10, color=col, alpha=0.45, edgecolor="none")
        FIGDATA.setdefault("fig_hvac", {})[f"{c}_{st}"] = {"energy_kWh": [r["energy_kWh"] for r in rs], "comfort_Kh": [r["comfort_Kh"] for r in rs]}
        hollow = (c, st) == ("C04", "d5.0_p0.0")   # coincides with C05: drawn hollow and larger so both are visible
        ax.scatter(np.mean([r["energy_kWh"] for r in rs]), np.mean([r["comfort_Kh"] for r in rs]), s=90 if hollow else 40,
                   facecolor="none" if hollow else col, edgecolor=col if hollow else "white", linewidth=1.6 if hollow else 1,
                   label=lab, zorder=4 if hollow else 3)
    ax.set_xlabel("energy [kWh] (2 days, after warm-up)")
    ax.set_ylabel("comfort violation [K·h]")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_hvac", sorted(glob.glob(str(R / "control_evaluation/pilot/hvac__disturbed__*.json"))))


def fig_audit():
    f = R / "control_evaluation/timing_audit.json"
    a = json.loads(f.read_text())["c03"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for cond, col, lab in (("water_tank__disturbed__C03__local", C["orange"], "disturbed"),
                           ("water_tank__nominal__C03__local", C["blue"], "nominal"),
                           ("water_tank__disturbed__C03__miss0.3", C["aqua"], "missing obs."),
                           ("water_tank__disturbed__C03__outage", C["violet"], "outage")):
        xs = [x for x in a if x["name"].startswith(cond)]
        ax.scatter([x["local_median_ms"] for x in xs], [100 * x["miss_frac"] for x in xs], s=22, color=col, edgecolor="white", label=lab)
        FIGDATA.setdefault("fig_c03_timing_audit", {})[lab] = {"median_ms": [x["local_median_ms"] for x in xs], "miss_pct": [100 * x["miss_frac"] for x in xs]}
    ax.axvline(10, color=C["ink2"], ls="--", lw=0.8)
    ax.text(10.3, 3, "per-call threshold\n(500 ms / σ=50)", fontsize=6.5, color=C["ink2"])
    ax.axvline(9.74, color=C["grey"], ls=":", lw=0.8)
    ax.set_xlabel("measured median solve time per run [ms]")
    ax.set_ylabel("local-MPC deadline misses [%]")
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "fig_c03_timing_audit", [f])


def fig_replication():
    D = R / "timing_replication"
    def iae(lab, name):
        f = D / lab / f"{name}.json"
        return json.loads(f.read_text())["iae"] if f.exists() else None
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    groups = [("A", 20, "A: N=20\n(timing corrected)"), ("A_legacy", 20, "A-legacy: N=20\n(pilot semantics)"),
              ("B", 5, "B: N=5\n(20 % margin rule)")]
    rng = np.random.default_rng(1)
    for gi, (lab, n, txt) in enumerate(groups):
        for off, base, col, name in ((-0.15, "C03", C["blue"], "vs local MPC"), (0.15, "C01", C["orange"], "vs local PI")):
            red = []
            for s in range(10, 20):
                a = iae(lab, f"C04__d0.1__s{s}")
                b = iae(lab if base == "C03" else "A", f"C03__N{n}__s{s}" if base == "C03" else f"C01__local__s{s}")
                if a is not None and b is not None:
                    red.append(100 * (1 - a / b))
            FIGDATA.setdefault("fig_replication", {})[f"{lab}_{name}"] = red
            x = gi + off + rng.uniform(-0.05, 0.05, len(red))
            ax.scatter(x, red, s=14, color=col, edgecolor="white", linewidth=0.5, label=name if gi == 0 else None, zorder=3)
            ax.plot([gi + off - 0.09, gi + off + 0.09], [np.mean(red)] * 2, color=C["ink"], lw=1.5)
    ax.axhline(20, color=C["ink2"], ls="--", lw=0.8)
    ax.text(2.45, 21, "20 % threshold", fontsize=6.5, color=C["ink2"], ha="right")
    ax.set_xticks(range(3), [g[2] for g in groups], fontsize=6.5)
    ax.set_ylabel("IAE reduction of remote MPC [%]\n(paired by seed, seeds 10-19)")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_replication", sorted(glob.glob(str(D / "*" / "*.json"))))


def main():
    gm = fig_predictors()
    fig_contention()
    fig_k8s()
    fig_tank()
    fig_hvac()
    fig_audit()
    fig_replication()
    (OUT / "figure_sources.json").write_text(json.dumps({"generator": "scripts/make_figures.py", "predictor_geomean_ratio": gm,
                                                          "inputs_sha256_16": {k: (v if len(v) < 12 else {"n_files": len(v), "first": list(v.items())[:2]}) for k, v in SOURCES.items()}}, indent=1))
    (OUT / "figure_data.json").write_text(json.dumps(rnd(FIGDATA), indent=1, sort_keys=True) + "\n")
    print("figures:", sorted(SOURCES), "\npredictor geo-mean ratio:", {k: round(v, 2) for k, v in sorted(gm.items(), key=lambda x: x[1])})


if __name__ == "__main__":
    main()
