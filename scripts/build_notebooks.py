"""Build the eight analysis notebooks in notebooks/. They analyse the ARCHIVED results of this repository (no new
experiment), print the key quantities reported in the article and display the figures. Each notebook can run on Google
Colab (it clones the repository and installs requirements/colab.txt) or locally (set NCP_REPO_DIR)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = '''import os, sys, subprocess, json, glob, math
REPO_URL = os.environ.get("NCP_REPO_URL", "https://github.com/<OWNER>/ncp-osmosis.git")  # set to the public repository URL
REPO_DIR = os.environ.get("NCP_REPO_DIR", "ncp-osmosis")
if not os.path.isdir(os.path.join(REPO_DIR, "scripts")):
    if "<OWNER>" in REPO_URL:
        raise SystemExit("Set REPO_URL to the public repository, or set NCP_REPO_DIR to a local copy of it.")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
sys.path.insert(0, os.getcwd())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements/colab.txt"], check=True)
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
import ncp_paths
R = "results"
def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)
print("repository:", os.getcwd())'''

STATUS = ("**Execution status.** If this file contains outputs, they were produced by executing it with the pinned "
          "environment (`requirements/colab.txt`) in a Linux container (Python 3.12); see "
          "`results/reproduction/notebook_execution_record.txt`. The notebooks have not yet been executed on Google Colab.")


def nb(title, intro, cells):
    n = nbf.v4.new_notebook()
    n.cells = [md(f"# {title}\n\n{intro}\n\n{STATUS}"), md("## Setup"), code(SETUP)] + cells
    n.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
    return n


NB = {}
NB["Physical_Process_Simulation"] = nb(
    "Physical process simulation",
    "The four software-emulated physical processes (water tank, HVAC zone, DC motor, thermal process) are independent "
    "ODE models with parameter uncertainty, disturbance and fault events. They are never migrated; a Physical Edge with a "
    "non-migratable safety filter controls each of them. All data in this study are synthetic.",
    [md("## 1. Short demonstration run of each emulator (constant inputs; illustration only, not evidence)"),
     code('''from physical_world_simulator.environments import WaterTank, HVACZone, DCMotor, ThermalProcess
plants = [(WaterTank, {"u_pump": 0.6, "u_valve": 0.5}, 600, 1.0), (HVACZone, {"u_heat": 0.0, "u_cool": 0.3}, 6 * 3600, 60.0),
          (DCMotor, {"u_v": 0.5}, 60, 0.05), (ThermalProcess, {"u_h": 0.5, "u_c": 0.0}, 3600, 5.0)]
fig, axs = plt.subplots(1, 4, figsize=(14, 2.8))
for ax, (C, u, dur, dt) in zip(axs, plants):
    env = C("demo", seed=0)
    t, y = [], []
    for k in range(int(dur / dt)):
        env.step(u, dt)
        t.append(env.t); y.append(env.outputs(env.x)[env.monitored])
    ax.plot(t, y); ax.set_title(f"{C.__name__}: {env.monitored}"); ax.set_xlabel("time [s]")
plt.tight_layout(); plt.show()'''),
     md("## 2. Archived physics validation checks"),
     code('''pv = load(f"{R}/physics_validation/physics_validation.json")
print("failures:", pv["failures"])
checks = pv["checks"]
print("checks:", len(checks))
for c in (checks if isinstance(checks, list) else list(checks.items()))[:12]:
    print(" ", c)'''),
     md("## 3. Archived dataset validation"),
     code('''for p in sorted(glob.glob(f"{R}/dataset_validation/*.json")):
    d = load(p)
    print(os.path.basename(p), "->", {k: d[k] for k in list(d)[:4]} if isinstance(d, dict) else type(d))'''),
     md("To regenerate the dataset (576 trajectories, about 1 h): `python scripts/generate_datasets.py` then "
        "`python scripts/validate_datasets.py --profile full`. These commands are not executed here.")])

NB["Physical_Prediction_Benchmark"] = nb(
    "Physical prediction benchmark",
    "Eleven predictors (persistence, ridge, MLP, GRU, augmented EKF, grey box, PINN, PINN ensemble, nominal and calibrated "
    "ODE models, privileged oracle) on 4 systems x 4 information regimes, in and out of distribution (32 cells), scored on "
    "forecast error and on the placement decisions they induce. Exploratory; fixed CPU budgets; no hyperparameter search.",
    [md("## 1. Forecast error relative to the privileged oracle (geometric mean over 32 cells)"),
     code('''MON = {"water_tank": "h", "hvac": "T_in", "dc_motor": "T_w", "thermal_process": "T"}
ratios, names = {}, {}
for p in sorted(glob.glob(f"{R}/prediction_benchmark/full/*_[ABCD].json")):
    J = load(p); P = J["predictors"]; v = MON[J["system"]]
    for split in ("test_id", "test_ood"):
        o = P["P11"][split][f"rmse_{v}_traj_mean"]
        for c, rec in P.items():
            names[c] = rec["name"]
            if c != "P11":
                ratios.setdefault(c, []).append(P[c][split][f"rmse_{v}_traj_mean"] / o)
gm = {c: float(np.exp(np.mean(np.log(x)))) for c, x in ratios.items()}
for c in sorted(gm, key=gm.get):
    print(f"{c} {names[c]:<16} {gm[c]:.2f}  (cells: {len(ratios[c])})")'''),
     md("## 2. Best physics-informed predictor vs best non-physics-informed predictor, per cell"),
     code('''comp = load(f"{R}/prediction_benchmark/full/summary.json")["comparisons"]
worse = sum(c["rmse_pinn"] > c["rmse_other"] for c in comp)
rel = [c["rmse_pinn"] / c["rmse_other"] - 1 for c in comp]
print(f"PINN worse in {worse}/{len(comp)} cells; relative gap {100*min(rel):.0f}% to {100*max(rel):.0f}%; max Holm p = {max(c['p_holm'] for c in comp)}")'''),
     md("## 3. Decision-level benchmark (same placement pipeline driven by each predictor)"),
     code('''db = load(f"{R}/prediction_benchmark/full/decision_benchmark.json")["results"]
tot = lambda code, k: sum(cell[code][k] for cell in db.values() if code in cell)
print("code  unsafe_admissions  missed_emergencies  over_restrictions")
for c in ["P01", "P02", "P03", "P04", "P07", "P08", "P09", "P10", "P11"]:
    print(f"{c}   {tot(c, 'unsafe_admissions'):>6}  {tot(c, 'missed_emergency'):>10}  {tot(c, 'over_restrictions'):>12}")
print("true emergencies:", tot("P04", "n_true_emergency"))'''),
     md("## 4. Conformal coverage audit"),
     code('''agg = load(f"{R}/risk_aware_placement/coverage_audit_aggregate.json")
for k in sorted(agg)[:22]:
    v = agg[k]; print(f"{k:<16} marginal {v['cov_true_marg']:.2f}  simultaneous {v['cov_simul']:.2f}  first-crossing on time {v['fc_on_time']:.2f}")'''),
     md("Re-running the benchmark (about 1.7 h on 8 CPU processes, requires the generated dataset): "
        "`python experiments/prediction_benchmark/run_benchmark.py --profile full`. Not executed here.")])

NB["Game_Theoretic_Placement"] = nb(
    "Game-theoretic placement",
    "Risk-aware potential game with policy-restricted bilateral exchanges (mechanism R1), compared with the original game "
    "(B01), unilateral dynamics (B02), the exact centralised MILP (B08), EDF (B06) and priority re-allocation (B07).",
    [md("## 1. Static instances: mean gap to the optimum of the potential"),
     code('''st = load(f"{R}/risk_aware_placement/static/summary.json")["summary"]
print("setting          B01     B02     B03(R1)  B07")
for k in ["exhaustive/N=6", "exhaustive/N=8", "milp/N=12", "milp/N=24"]:
    s = st[k]; print(f"{k:<15} " + "  ".join(f"{100*s[m]['mean_gap']:6.2f}%" for m in ("B01", "B02", "B03", "B07")))'''),
     md("## 2. Mechanism-level analysis under contention (shadow re-solution of every frozen snapshot)"),
     code('''sh = load(f"{R}/mechanism_analysis/shadow_summary.json")["groups"]
print("group             inverted-GNE  exchange-epochs  gap B03  gap B07  crit.lat B03  crit.lat B07  migr B07/B03")
for g, v in sh.items():
    print(f"{g:<17} {100*v['B01_inverted_gne_share']:8.1f}%  {100*v['R1_epochs_with_exchange_share']:10.1f}%  "
          f"{100*v['B03']['gap']:6.2f}%  {100*v['B07']['gap']:6.2f}%  {v['B03']['critical_mean_Lt']:9.3f}  {v['B07']['critical_mean_Lt']:9.3f}  "
          f"{v['B07']['migrations'] / max(v['B03']['migrations'], 1e-9):8.1f}")'''),
     code('display(Image(filename="figures/png/fig_contention.png", width=700))')])

NB["Distributed_Coordination"] = nb(
    "Distributed coordination and deployment",
    "Predictive reservation through Metropolis average consensus (mechanism R3) compared with static headroom, a centralised "
    "aggregate and an oracle; and deployment, relocation and recovery measurements on a single-host kind Kubernetes cluster.",
    [md("## 1. Multi-epoch synthetic dynamics: urgent-service rate"),
     code('''dy = load(f"{R}/risk_aware_placement/dynamic/summary.json")["summary"]["base"]
for m in ["B02", "B03", "B04", "B05", "B05c", "B05s", "B05o", "B06", "B07"]:
    if m in dy:
        print(f"{m:<5} urgent-service rate {dy[m]['urgent_service_rate']:.3f}   migrations/epoch {dy[m]['migrations']:.2f}   idle reserved {dy[m]['idle_reserved']:.2f}")'''),
     md("B05 (exchanges + predictive reservation) vs B05s (static headroom) vs B05o (oracle): the benefit comes from slack, "
        "not prediction. B05 (consensus) vs B05c (centralised aggregate): indistinguishable."),
     md("## 2. Kubernetes deployment validation (single-host kind cluster, injected inter-tier latency)"),
     code('''k = load(f"{R}/kubernetes_validation/k8s_results.json")
med = lambda xs: float(np.median(xs))
print("pod ready [s]:", round(k["K1_deploy"]["apply_to_ready_s"], 2))
print("in-cluster 2PC median [ms]:", {n: round(v["tx2pc_ms_median"]) for n, v in k["K2_incluster_2pc"]["per_node"].items()})
print("relocation control gap median [s] (n=%d):" % len(k["K4_relocation"]), round(med([x["control_gap_s"] for x in k["K4_relocation"]]), 2))
print("failover hot standby / reschedule [s]:", round(med([x["kill_to_control_restored_s"] for x in k["K5_failover_replicas2"]]), 2),
      "/", round(med([x["kill_to_control_restored_s"] for x in k["K5_failover_replicas1"]]), 2))
print("ledger reconciliation [s]:", round(med([x["reconciled_s"] for x in k["K6_ledger_loss"]]), 2))
print("node drain recovery [s]:", round(k["K7_drain"]["drain_to_control_restored_s"], 2))'''),
     code('display(Image(filename="figures/png/fig_k8s.png", width=500))'),
     md("Invalid and failed attempts (including a measurement defect and a split-brain run) are archived next to the final "
        "results in `results/kubernetes_validation/`.")])

NB["Closed_Loop_Evaluation"] = nb(
    "Closed-loop evaluation",
    "105 closed-loop runs (6 objects, 5 scenarios, 7 placement methods, 3 seeds) with the same controller locally and "
    "remotely, digital twins (P04 GRU) and atomic epoch commits. Exploratory.",
    [md("## 1. Outcomes per scenario and method (means over 3 seeds, summed over objects)"),
     code('''cells = load(f"{R}/closed_loop_evaluation/summary.json")["cells"]
print(f"{'cell':<24} {'viol.steps':>10} {'safety trips':>13} {'migrations':>11} {'exchanges':>10}")
for k, v in cells.items():
    print(f"{k:<24} {v['violation_steps']:>10.1f} {v['safety_trips']:>13.0f} {v['migrations']:>11.1f} {v['exchanges']:>10.1f}")'''),
     md("Physical threshold violations are the same for local-only control and every placement method; under a degraded "
        "network the game-based placements raise safety-filter interventions (13 448 vs 11 213 for local control)."),
     md("## 2. Existing-trace analysis used by the mechanism-level analysis"),
     code('''ex = load(f"{R}/mechanism_analysis/existing_traces.json")
print(json.dumps(ex, indent=1)[:2500])'''),
     md("A first run of this study was superseded after an orchestrator defect was found; it is archived in "
        "`results/closed_loop_evaluation_superseded_run/` with an explanatory note.")])

NB["Local_Remote_Control_Comparison"] = nb(
    "Local versus remote control",
    "Pre-specified pilot (720 runs) comparing a tuned local PI (C01), a local MPC sized for an assumed edge slowdown (C03), "
    "remote MPC (C04), delay-aware packetised remote MPC (C05) on a water tank and an HVAC zone; a timing-model "
    "assessment of the pilot; and a corrective timing replication (seeds 10-19). The assumed slowdown factor is not a "
    "hardware measurement.",
    [md("## 1. Pilot: tank, disturbed condition (means over 5 seeds)"),
     code('''pil = load(f"{R}/control_evaluation/summary.json")
tab = pil["tables"]["water_tank/disturbed"]
for key in ["C01/local", "C03/local", "C04/d0.1_p0.0", "C05/d0.1_p0.0", "C04/d2.0_p0.0", "C05/d2.0_p0.0", "C05/d2.0_p0.2"]:
    r = tab[key]; print(f"{key:<16} IAE {r['iae'][0]:7.1f}   safety trips {r['safety_trips'][0]:6.1f}")
print("pre-specified criterion met (tank / hvac):", pil["criterion"]["water_tank"]["criterion_met"] if "criterion_met" in pil["criterion"]["water_tank"] else pil["criterion"]["water_tank"])'''),
     md("## 2. Timing-model assessment of the pilot (local deadline misses)"),
     code('''ta = load(f"{R}/control_evaluation/timing_audit.json")
print("tank C03, disturbed:", ta["tank_disturbed_c03"])'''),
     code('display(Image(filename="figures/png/fig_c03_timing_audit.png", width=450))'),
     md("## 3. Corrective timing replication: paired IAE reduction of remote MPC (95 % t-intervals)"),
     code('''from scipy import stats
D = f"{R}/timing_replication"
iae = lambda lab, name: load(f"{D}/{lab}/{name}.json")["iae"]
for lab, N in (("A", 20), ("A_legacy", 20), ("B", 5)):
    r = np.array([1 - iae(lab, f"C04__d0.1__s{s}") / iae(lab, f"C03__N{N}__s{s}") for s in range(10, 20)])
    h = stats.t.ppf(0.975, len(r) - 1) * r.std(ddof=1) / np.sqrt(len(r))
    print(f"analysis {lab:<9} local N={N:<3} reduction {100*r.mean():5.1f}%  95% CI [{100*(r.mean()-h):.1f}, {100*(r.mean()+h):.1f}]  sign {int((r>0).sum())}/10")
cal = load(f"{D}/calibration_B.json"); print("analysis B calibration p95 [ms]:", cal["p95_wall_ms"], "-> selected N =", cal["N_B"])'''),
     md("Analysis B is a conditional sensitivity result: its five-step horizon follows from a calibration taken on a host "
        "loaded by an unrelated workload; it is not evidence of superiority on real embedded hardware."),
     code('''for f in ["fig_tank_delay", "fig_replication", "fig_hvac"]:
    display(Image(filename=f"figures/png/{f}.png", width=650))''')])

NB["Statistical_Analysis"] = nb(
    "Statistical analysis and claim verification",
    "Re-computes from the archived results every number verified for the article (81 claims) and reports the paired "
    "statistics used in the control study, including the sensitivity analysis that excludes the evaluation seed exposed "
    "during a smoke test.",
    [md("## 1. Claim verification"),
     code('''r = subprocess.run([sys.executable, "scripts/verify_claims.py"], capture_output=True, text=True)
print(r.stdout[-400:])
cv = load(f"{R}/claim_verification.json")
for c in cv["claims"]:
    print(f"{c['id']:>4} | {c['claim'][:60]:<60} | computed {c['computed']:<12} | reported {c['reported']} | {c['status']}")'''),
     md("## 2. Pilot: paired reductions with and without seed 0"),
     code('''P = f"{R}/control_evaluation/pilot"
g = lambda c, st, s: load(f"{P}/water_tank__disturbed__{c}__{st}__s{s}.json")["iae"]
for base in ("C03", "C01"):
    red = [1 - g("C04", "d0.1_p0.0", s) / g(base, "local", s) for s in range(5)]
    print(f"C04 vs {base}: seeds 0-4 {100*np.mean(red):.1f}%   seeds 1-4 {100*np.mean(red[1:]):.1f}%   per seed {[round(100*x,1) for x in red]}")'''),
     md("Note: the pilot comparison against the local MPC (C03) is affected by the timing defect documented in "
        "`docs/timing_model_assessment.pdf`; the corrective replication supersedes it as an estimate.")])

NB["Scientific_Figures"] = nb(
    "Scientific figures and cross-environment reproduction",
    "Regenerates every data figure and every verified number from the archived results and compares them with the "
    "committed versions (`scripts/reproduce_and_compare.py`, also used by the CI workflow). Criterion: identical claims "
    "and identical plotted data; byte-identical PDFs are not required across platforms.",
    [md("## 1. Regenerate and compare"),
     code('''r = subprocess.run([sys.executable, "scripts/reproduce_and_compare.py"], capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-1000:])
print("exit code:", r.returncode, "(0 = identical numbers and plotted data)")'''),
     md("## 2. Figures"),
     code('''for p in sorted(glob.glob("figures/png/*.png")):
    print(os.path.basename(p)); display(Image(filename=p, width=600))'''),
     md("## 3. Reproduction report"),
     code('print(json.dumps(load(f"{R}/reproduction_report.json"), indent=1)[:2500])')])

out = ROOT / "notebooks"
out.mkdir(exist_ok=True)
for name, n in NB.items():
    nbf.write(n, out / f"{name}.ipynb")
print("written:", sorted(NB))
