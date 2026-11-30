"""Validation of control/ncp_control/harness_timing.py against the frozen pilot harness (run before the replication)."""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ncp_paths
from ncp_control import RunCfg, run
from ncp_control.harness_timing import TimingCfg, run_timing, _step_piecewise
from ncp_control.harness import make_tank
from ncp_control import tank as T
t0=time.time()
a = run(RunCfg("water_tank","C01","disturbed",0,gains=(8,0.5)))
b = run_timing(TimingCfg("C01",0,semantics="step_legacy"))
print("C01 legacy vs timing step_legacy IAE", a["iae"], b["iae"], "trips", a["safety_trips"], b["safety_trips"])
c = run_timing(TimingCfg("C01",0,semantics="at_availability"))
print("C01 at_av IAE", c["iae"])
arch = json.load(open(ROOT / "results" / "control_evaluation" / "pilot" / "water_tank__disturbed__C04__d0.1_p0.0__s0.json"))
d = run_timing(TimingCfg("C04",0,delay=0.1,semantics="step_legacy",cal_p95_ms={60:33.967395074432716,20:9.741030004806815}))
print("C04 archived vs step_legacy IAE", arch["iae"], d["iae"], "trips", arch["safety_trips"], d["safety_trips"])
# piecewise integrity
p1, p2 = make_tank("disturbed",0), make_tank("disturbed",0)
ud={"u_pump":0.6,"u_valve":0.2}
for k in range(50):
    p1.step(ud,1.0); _step_piecewise(p2,[(ud,0.3),(ud,0.7)],1.0)
print("piecewise max state diff", abs(p1.x-p2.x).max(), "t", p1.t, p2.t)
print("elapsed", round(time.time()-t0,1))
