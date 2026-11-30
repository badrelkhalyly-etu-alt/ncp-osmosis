"""integration study: complete closed loop (World A + World B over the bus): invariants, emergency fallback, node failure,
and equivalence of the distributed protocol with the centralised decision inside the loop."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ncp_paths  # noqa: E402,F401

needs_models = pytest.mark.skipif(not (ROOT / "digital_twins" / "models" / "dt" / "water_tank_P04.pkl").exists(),
                                  reason="DT forecasters not trained (scripts/train_dt_predictors.py)")
OBJ3 = (("tank1", "water_tank"), ("motor1", "dc_motor"), ("proc1", "thermal_process"))


def ledger_matches(loop):
    for k, o in enumerate(loop.objs):
        held = [n for n, ra in loop.ras.items() if o["id"] in ra.ledger.holdings]
        assert held == ([] if o["tier_node"] is None else [o["tier_node"]]), (o["id"], held, o["tier_node"])
    for n in loop.nodes:
        assert np.all(loop.ras[n.node_id].ledger.load() <= np.array(n.capacity) + 1e-9)


@needs_models
@pytest.mark.parametrize("method", ["local", "B01", "B03", "B05", "B07", "static_vf"])
def test_methods_run_and_keep_invariants(method):
    from osmotic_orchestrator import ClosedLoop, LoopConfig
    loop = ClosedLoop(LoopConfig(objects=OBJ3, duration=120.0, method=method, seed=1))
    r = loop.run()
    ledger_matches(loop)
    assert r["commit_failures"] == 0
    if method == "local":
        assert all(v["remote_steps"] == 0 for v in r["objects"].values())
    for v in r["objects"].values():          # only the current owner's commands are ever accepted
        assert set(v["cmd_validation"]) <= {"accepted", "not_owner", "stale_epoch", "duplicate", "out_of_order",
                                            "expired"}


@needs_models
def test_emergency_prediction_forces_immediate_local_fallback():
    from mqtt_communication import Envelope
    from osmotic_orchestrator import ClosedLoop, LoopConfig
    loop = ClosedLoop(LoopConfig(objects=OBJ3, duration=60.0, method="static_vf", seed=2))
    loop.run()
    k = next(i for i, o in enumerate(loop.objs) if o["tier_node"] is not None)
    o = loop.objs[k]
    ep_before = o["own_epoch"]
    loop.bus.publish(f"twin/{o['id']}/prediction",
                     Envelope(sender="dt-test", seq=1, timestamp=loop.bus.now,
                              payload={**(o["pred"] or {}), "emergency": True, "T_lo": 0.5, "D": -1.0,
                                       "issued_at": loop.bus.now}))
    loop.bus.advance(loop.bus.now + 0.01)
    assert o["tier_node"] is None and o["service"] is None and o["own_epoch"] > ep_before
    assert loop.metrics["emergency_fallbacks"] == 1
    loop.bus.advance(loop.bus.now + 0.1)
    ledger_matches(loop)


@needs_models
def test_node_failure_falls_back_local_without_ledger_corruption():
    from osmotic_orchestrator import ClosedLoop, LoopConfig
    loop = ClosedLoop(LoopConfig(objects=OBJ3, duration=120.0, method="static_vf", seed=3, node_failure=("vf1", 70.0)))
    r = loop.run()
    assert r["node_failures"] == 1
    assert all(o["tier_node"] != "vf1" for o in loop.objs)
    assert all("VF" not in row for row in loop.metrics["placements"][-2:]), "failed node never re-admitted"
    assert r["violations_steps"] == 0


@needs_models
def test_distributed_protocol_equals_centralised_inside_loop():
    from osmotic_orchestrator import ClosedLoop, LoopConfig
    a = ClosedLoop(LoopConfig(objects=OBJ3, duration=100.0, method="B03", seed=4, distributed=False))
    ra = a.run()
    b = ClosedLoop(LoopConfig(objects=OBJ3, duration=100.0, method="B03", seed=4, distributed=True))
    rb = b.run()
    assert a.metrics["placements"] == b.metrics["placements"]
    assert ra["migrations"] == rb["migrations"]
    ledger_matches(b)
