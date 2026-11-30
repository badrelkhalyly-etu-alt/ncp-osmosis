"""Re-compute the manuscript's key numerical claims from ARCHIVED results and compare with the values printed in
the article. Read-only. Output: results/claim_verification.{json,txt}. Exit code 1 if any claim mismatches."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
J = lambda p: json.loads((R / p).read_text())  # noqa: E731
MON = {"water_tank": "h", "hvac": "T_in", "dc_motor": "T_w", "thermal_process": "T"}
claims = []


def claim(cid, text, computed, reported, tol, source):
    ok = abs(computed - reported) <= tol
    claims.append({"id": cid, "claim": text, "computed": round(float(computed), 6), "reported": reported, "tol": tol,
                   "status": "OK" if ok else "MISMATCH", "source": source})


# ---- RQ1 predictors
comp = J("prediction_benchmark/full/summary.json")["comparisons"]
claim("P1", "PINN worse than best non-PINN in N/32 cells", sum(c["rmse_pinn"] > c["rmse_other"] for c in comp), 32, 0, "prediction_benchmark/full/summary.json")
rel = [c["rmse_pinn"] / c["rmse_other"] - 1 for c in comp]
claim("P2", "relative gap min (+21 %)", 100 * min(rel), 21, 1.0, "prediction_benchmark/full/summary.json")
claim("P3", "relative gap max (+145 %)", 100 * max(rel), 145, 1.0, "prediction_benchmark/full/summary.json")
claim("P4", "Holm p max = 1.0", max(c["p_holm"] for c in comp), 1.0, 1e-9, "prediction_benchmark/full/summary.json")
rat = {}
for f in glob.glob(str(R / "prediction_benchmark/full/*_[ABCD].json")):
    d = json.loads(Path(f).read_text()); P, v = d["predictors"], MON[d["system"]]
    for sp in ("test_id", "test_ood"):
        o = P["P11"][sp][f"rmse_{v}_traj_mean"]
        for c in P:
            if c != "P11":
                rat.setdefault(c, []).append(P[c][sp][f"rmse_{v}_traj_mean"] / o)
gm = {c: float(np.exp(np.mean(np.log(x)))) for c, x in rat.items()}
claim("P5", "GRU geo-mean RMSE/oracle 0.79", gm["P04"], 0.79, 0.005, "prediction_benchmark/full/<system>_<regime>.json")
claim("P6", "PINN geo-mean RMSE/oracle 1.29", gm["P09"], 1.29, 0.005, "prediction_benchmark/full/<system>_<regime>.json")
db = J("prediction_benchmark/full/decision_benchmark.json")["results"]
tot = lambda code, k: sum(cell[code][k] for cell in db.values() if code in cell)  # noqa: E731
claim("P7", "GRU unsafe admissions = 1", tot("P04", "unsafe_admissions"), 1, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("P8", "PINN unsafe admissions = 20", tot("P09", "unsafe_admissions"), 20, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("P9", "PINN missed emergencies = 4", tot("P09", "missed_emergency"), 4, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("P10", "PINN-ensemble over-restrictions = 228", tot("P10", "over_restrictions"), 228, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("P11", "true emergencies = 260", tot("P04", "n_true_emergency"), 260, 0, "prediction_benchmark/full/decision_benchmark.json")

# ---- RQ2/RQ3 game and consensus
st = J("risk_aware_placement/static/summary.json")["summary"]
claim("G1", "B01 gap N=6 7.8 %", 100 * st["exhaustive/N=6"]["B01"]["mean_gap"], 7.8, 0.05, "risk_aware_placement/static/summary.json")
claim("G2", "B03 gap N=6 0.42 %", 100 * st["exhaustive/N=6"]["B03"]["mean_gap"], 0.42, 0.005, "risk_aware_placement/static/summary.json")
claim("G3", "B01 gap N=24 5.6 % (5.55 rounded)", 100 * st["milp/N=24"]["B01"]["mean_gap"], 5.55, 0.01, "risk_aware_placement/static/summary.json")
claim("G4", "B03 gap N=24 0.62 %", 100 * st["milp/N=24"]["B03"]["mean_gap"], 0.62, 0.005, "risk_aware_placement/static/summary.json")
dy = J("risk_aware_placement/dynamic/summary.json")["summary"]["base"]
for cid, m, v in (("G5", "B03", 0.61), ("G6", "B02", 0.47), ("G7", "B07", 0.51), ("G8", "B05", 0.67), ("G9", "B05s", 0.66), ("G10", "B05o", 0.61)):
    claim(cid, f"urgent service {m} = {v}", dy[m]["urgent_service_rate"], v, 0.005, "risk_aware_placement/dynamic/summary.json")
claim("G11", "consensus B05 = 0.668", dy["B05"]["urgent_service_rate"], 0.668, 0.0005, "risk_aware_placement/dynamic/summary.json")
claim("G12", "centralised B05c = 0.665", dy["B05c"]["urgent_service_rate"], 0.665, 0.0005, "risk_aware_placement/dynamic/summary.json")
c8 = J("closed_loop_evaluation/summary.json")["cells"]
claim("G13", "degraded_net offloaded trips 13 448", c8["degraded_net/B01"]["safety_trips"], 13448, 1, "closed_loop_evaluation/summary.json")
claim("G14", "degraded_net local trips 11 213", c8["degraded_net/local"]["safety_trips"], 11213, 1, "closed_loop_evaluation/summary.json")
claim("G15", "number of closed-loop runs 105", len(glob.glob(str(R / "closed_loop_evaluation/*__*.json"))), 105, 0, "closed_loop_evaluation/*.json")
sh = J("mechanism_analysis/shadow_summary.json")["groups"]
claim("G16", "B03 gap 12 objects 2.8 %", 100 * sh["disturbed/n12"]["B03"]["gap"], 2.8, 0.05, "mechanism_analysis/shadow_summary.json")
claim("G17", "B03 gap 18 objects 5.0 %", 100 * sh["disturbed/n18"]["B03"]["gap"], 5.0, 0.05, "mechanism_analysis/shadow_summary.json")
claim("G18", "B07 gap 18 objects 2.5 %", 100 * sh["disturbed/n18"]["B07"]["gap"], 2.5, 0.05, "mechanism_analysis/shadow_summary.json")
claim("G19", "critical latency B07 18 objects 0.29", sh["disturbed/n18"]["B07"]["critical_mean_Lt"], 0.29, 0.005, "mechanism_analysis/shadow_summary.json")
claim("G20", "critical latency B03 18 objects 0.40", sh["disturbed/n18"]["B03"]["critical_mean_Lt"], 0.40, 0.005, "mechanism_analysis/shadow_summary.json")
ratio = [sh[g]["B07"]["migrations"] / sh[g]["B03"]["migrations"] for g in ("disturbed/n12", "disturbed/n18")]
claim("G21", "B07/B03 migrations ratio 12 objects ~3.9 (corrected from 6-9x in )", min(ratio), 3.9, 0.06, "mechanism_analysis/shadow_summary.json")
claim("G22", "B07/B03 migrations ratio 18 objects ~5.9", max(ratio), 5.9, 0.06, "mechanism_analysis/shadow_summary.json")

# ---- RQ4 Kubernetes
k = J("kubernetes_validation/k8s_results.json")
claim("K1", "pod ready 1.18 s", k["K1_deploy"]["apply_to_ready_s"], 1.18, 0.005, "kubernetes_validation/k8s_results.json")
claim("K1b", "grant to first accepted 0.26 s", k["K1_deploy"]["grant_to_first_accepted_s"], 0.26, 0.005, "kubernetes_validation/k8s_results.json")
claim("K4", "relocation median gap 3.78 s", np.median([x["control_gap_s"] for x in k["K4_relocation"]]), 3.78, 0.005, "kubernetes_validation/k8s_results.json")
claim("K4b", "old-pod commands accepted after re-grant 0", sum(x["old_accepted_after_grant"] for x in k["K4_relocation"]), 0, 0, "kubernetes_validation/k8s_results.json")
claim("K5a", "hot standby median 1.64 s", np.median([x["kill_to_control_restored_s"] for x in k["K5_failover_replicas2"]]), 1.64, 0.005, "kubernetes_validation/k8s_results.json")
claim("K5b", "reschedule median 3.65 s", np.median([x["kill_to_control_restored_s"] for x in k["K5_failover_replicas1"]]), 3.65, 0.005, "kubernetes_validation/k8s_results.json")
claim("K6", "ledger reconciled 4.2 s", np.median([x["reconciled_s"] for x in k["K6_ledger_loss"]]), 4.2, 0.05, "kubernetes_validation/k8s_results.json")
claim("K7", "drain recovery 3.81 s", k["K7_drain"]["drain_to_control_restored_s"], 3.81, 0.005, "kubernetes_validation/k8s_results.json")
pn = k["K2_incluster_2pc"]["per_node"]
claim("K2", "in-cluster 2PC ve1 181 ms", k["K2_incluster_2pc"]["per_node"]["ve1"]["tx2pc_ms_median"], 181, 0.5, "kubernetes_validation/k8s_results.json")
claim("K2b", "in-cluster 2PC vf1 402 ms", k["K2_incluster_2pc"]["per_node"]["vf1"]["tx2pc_ms_median"], 402, 0.5, "kubernetes_validation/k8s_results.json")

# ---- RQ5 control pilot
def g(s, c, st, seed, cond="disturbed"):
    return json.loads((R / "control_evaluation/pilot" / f"{s}__{cond}__{c}__{st}__s{seed}.json").read_text())
m = lambda s, c, st, key: float(np.mean([g(s, c, st, i)[key] for i in range(5)]))  # noqa: E731
claim("C1", "tank C01 IAE 191.2", m("water_tank", "C01", "local", "iae"), 191.2, 0.05, "control_evaluation/pilot")
claim("C2", "tank C03 IAE 164.2", m("water_tank", "C03", "local", "iae"), 164.2, 0.05, "control_evaluation/pilot")
claim("C3", "tank C04 IAE 141.7", m("water_tank", "C04", "d0.1_p0.0", "iae"), 141.7, 0.05, "control_evaluation/pilot")
claim("C4", "tank C01 trips 11.2", m("water_tank", "C01", "local", "safety_trips"), 11.2, 0.05, "control_evaluation/pilot")
claim("C5", "tank C04 trips 0", m("water_tank", "C04", "d0.1_p0.0", "safety_trips"), 0, 0, "control_evaluation/pilot")
claim("C6", "remote vs PI -26 % (ratio of means)", 100 * (1 - 141.7 / m("water_tank", "C01", "local", "iae")), 25.9, 0.1, "control_evaluation/pilot")
red = [1 - g("water_tank", "C04", "d0.1_p0.0", i)["iae"] / g("water_tank", "C03", "local", i)["iae"] for i in range(5)]
claim("C7", "remote vs local MPC 13.7 % (mean per-seed)", 100 * np.mean(red), 13.7, 0.05, "control_evaluation/pilot")
claim("C8", "excluding seed 0: 13.6 %", 100 * np.mean(red[1:]), 13.6, 0.05, "control_evaluation/pilot")
claim("C9", "C05 at d=2 s IAE 148.4", m("water_tank", "C05", "d2.0_p0.0", "iae"), 148.4, 0.05, "control_evaluation/pilot")
claim("C10", "C05 at d=2 s, 20 % loss IAE 150.7", m("water_tank", "C05", "d2.0_p0.2", "iae"), 150.7, 0.05, "control_evaluation/pilot")
claim("C11", "HVAC C01 comfort 0.26 K.h", m("hvac", "C01", "local", "comfort_Kh"), 0.26, 0.005, "control_evaluation/pilot")
claim("C12", "HVAC C03 comfort 0.68 K.h (corrected from 0.69)", m("hvac", "C03", "local", "comfort_Kh"), 0.68, 0.005, "control_evaluation/pilot")
claim("C13", "HVAC MPC vs PI energy -11 %", 100 * (1 - m("hvac", "C03", "local", "energy_kWh") / m("hvac", "C01", "local", "energy_kWh")), 11, 0.5, "control_evaluation/pilot")
claim("C14", "HVAC C04 20 % loss comfort 1.08", m("hvac", "C04", "d5.0_p0.2", "comfort_Kh"), 1.08, 0.005, "control_evaluation/pilot")
ta = J("control_evaluation/timing_audit.json")["tank_disturbed_c03"]
claim("C15", "deadline misses 4893", ta["total_miss"], 4893, 0, "control_evaluation/timing_audit.json")
claim("C16", "miss fraction 54.4 %", 100 * ta["miss_frac"], 54.4, 0.05, "control_evaluation/timing_audit.json")
claim("C17", "pilot runs 720", len(glob.glob(str(R / "control_evaluation/pilot/*.json"))), 720, 0, "control_evaluation/pilot")

# ---- timing replication (pre-registered; results/timing_replication)
RS = json.loads((R / "timing_replication/summary.json").read_text())["analyses"]
def cand(lab, remote, vs):
    return next(c for c in RS[lab]["candidates"] if c["remote"] == remote and c["vs"] == vs)
claim("R1", "A: remote vs local MPC 15.6 %", 100 * cand("A", "C04/d0.1", "C03")["iae_reduction_mean"], 15.6, 0.05, "timing_replication/summary.json")
claim("R2", "A: sign 10/10", cand("A", "C04/d0.1", "C03")["sign_consistent"], 10, 0, "timing_replication/summary.json")
claim("R3", "A: remote vs PI 40.9 %", 100 * cand("A", "C04/d0.1", "C01")["iae_reduction_mean"], 40.9, 0.05, "timing_replication/summary.json")
claim("R4", "A-legacy: 14.1 %", 100 * cand("A_legacy", "C04/d0.1", "C03")["iae_reduction_mean"], 14.1, 0.05, "timing_replication/summary.json")
claim("R5", "B: remote vs local MPC N=5 40.5 %", 100 * cand("B", "C04/d0.1", "C03")["iae_reduction_mean"], 40.5, 0.05, "timing_replication/summary.json")
claim("R6", "B: selected N_B = 5", RS["B"]["local_N"], 5, 0, "timing_replication/calibration_B.json")
claim("R7", "A: local MPC deadline misses 0", RS["A"]["controllers"]["C03"]["deadline_miss"], 0, 0, "timing_replication/summary.json")
claim("R8", "verdicts A criterion not met / B criterion met / A_legacy criterion not met (1 = as reported)", float(RS["A"]["verdict"] == "criterion not met" and RS["B"]["verdict"] == "criterion met" and RS["A_legacy"]["verdict"] == "criterion not met"), 1, 0, "timing_replication/summary.json")
claim("R9", "replication runs 160", sum(len(list((R / "timing_replication" / l).glob("*.json"))) for l in ("A", "B", "A_legacy")), 160, 0, "timing_replication")

# ---- amendment 1 additions after the independent review
claim("V1", "persistence unsafe admissions = 9", tot("P01", "unsafe_admissions"), 9, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("V2", "persistence missed emergencies = 1", tot("P01", "missed_emergency"), 1, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("V3", "oracle unsafe admissions = 22", tot("P11", "unsafe_admissions"), 22, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("V4", "oracle missed emergencies = 3", tot("P11", "missed_emergency"), 3, 0, "prediction_benchmark/full/decision_benchmark.json")
claim("V5", "inverted GNE share min 16 %", 100 * min(v["B01_inverted_gne_share"] for v in sh.values()), 16.1, 0.05, "mechanism_analysis/shadow_summary.json")
claim("V6", "inverted GNE share max 52 %", 100 * max(v["B01_inverted_gne_share"] for v in sh.values()), 52.4, 0.05, "mechanism_analysis/shadow_summary.json")
claim("V7", "HVAC remote (C04 d=5) uses +0.1 % energy vs local MPC", 100 * (m("hvac", "C04", "d5.0_p0.0", "energy_kWh") / m("hvac", "C03", "local", "energy_kWh") - 1), 0.1, 0.05, "control_evaluation/pilot")
claim("V8", "pilot local MPC safety trips 24.6", m("water_tank", "C03", "local", "safety_trips"), 24.6, 0.05, "control_evaluation/pilot")
from scipy import stats as _st
def _ci(lab, N):
    D = R / "timing_replication"
    r = np.array([1 - json.loads((D / lab / f"C04__d0.1__s{s}.json").read_text())["iae"] / json.loads((D / lab / f"C03__N{N}__s{s}.json").read_text())["iae"] for s in range(10, 20)])
    h = _st.t.ppf(0.975, len(r) - 1) * r.std(ddof=1) / np.sqrt(len(r))
    return 100 * (r.mean() - h), 100 * (r.mean() + h)
lo, hi = _ci("A", 20)
claim("V9", "A 95 % CI lower 11.7 %", lo, 11.7, 0.05, "timing_replication")
claim("V10", "A 95 % CI upper 19.5 % (< 20 %)", hi, 19.5, 0.05, "timing_replication")
lo, hi = _ci("B", 5)
claim("V11", "B 95 % CI 36.1-44.8 %", lo, 36.1, 0.05, "timing_replication")
claim("V12", "calibration inflation at N=5 ~6x", json.loads((R / "timing_replication/calibration_B.json").read_text())["p95_wall_ms"]["5"] / 1.2756649404764175, 6.2, 0.05, "timing_replication/calibration_B.json; control_evaluation/tuning.json")

bad = [c for c in claims if c["status"] != "OK"]
(R / "claim_verification.json").write_text(json.dumps({"n": len(claims), "mismatches": len(bad), "claims": claims}, indent=1))
L = ["# Claim verification (generated by scripts/verify_claims.py)", "", f"{len(claims)} claims, {len(bad)} mismatches.", "",
     "| id | claim | computed | reported | status | source |", "|---|---|---|---|---|---|"]
L += [f"| {c['id']} | {c['claim']} | {c['computed']} | {c['reported']} | {c['status']} | {c['source']} |" for c in claims]
(R / "claim_verification.txt").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:3]))
for c in bad:
    print("MISMATCH", c)
sys.exit(1 if bad else 0)
