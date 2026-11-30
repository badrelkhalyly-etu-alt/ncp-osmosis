"""MQTT and digital-twin integration: Digital Twin live adapter and Resource-Agent two-phase commit over the bus."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ncp_paths  # noqa: E402,F401
from digital_twin_engine import DigitalTwinService, ForecastModel, LiveBuffer  # noqa: E402
from mas import ResourceAgent, TxClient  # noqa: E402
from mqtt_communication import Envelope, InMemoryBus, Topics  # noqa: E402

SMOKE = ROOT / "datasets" / "generated" / "smoke" / "water_tank" / "A"
needs_data = pytest.mark.skipif(not (SMOKE / "trajectories.parquet").exists(), reason="smoke dataset not generated (scripts/generate_datasets.py --smoke)")


def stream_window(ws, j):
    """Replay a dataset trajectory into a LiveBuffer up to window j's start row."""
    from pil.data import WindowSet  # noqa: F401
    to = ws.traj_obs[ws.win_traj[j]]
    n = ws.win_row[j]
    buf = LiveBuffer(ws.system)
    obs = buf.obs
    for r in range(n - buf.spec.L - 2, n + 1):
        y = {v: to["y"][r, k] for k, v in enumerate(obs) if to["mask"][r, k] > 0}
        yt = {v: to["t"][r] for v in y}
        u = {k: to["u"][r, i] for i, k in enumerate(buf.inp)}
        buf.push(to["t"][r], y, u, yt)
    return buf


@needs_data
def test_live_window_equals_dataset_window_and_prediction():
    from pil import predictors as P
    from pil.data import load_split
    ws = load_split("smoke", "water_tank", "A", "test_id")
    tr = load_split("smoke", "water_tank", "A", "train")
    pr = P.Ridge()
    pr.fit(tr, tr, {})
    for j in (0, len(ws.win_row) // 2, len(ws.win_row) - 1):
        live = stream_window(ws, j).window()
        for f in ("y_hist", "m_hist", "u_hist", "u0", "y_last"):
            a, b = getattr(live, f)[0], getattr(ws, f)[j]
            if f == "y_hist":     # dataset forward-fills over the whole trajectory; live only inside the window
                ok = torch.isfinite(a)
                assert torch.allclose(a[ok], b[ok])
            else:
                assert torch.allclose(a, b), f
        sub = load_split("smoke", "water_tank", "A", "test_id")
        mu_live, _ = pr.predict(live)
        for f in ("y_hist", "m_hist", "u_hist", "u0", "y_last", "t0"):
            setattr(sub, f, getattr(sub, f)[j:j + 1])
        sub.ycf = sub.ycf[j:j + 1]
        mu_ds, _ = pr.predict(sub)
        if torch.isfinite(live.y_hist).all() and torch.allclose(live.y_hist, sub.y_hist):
            assert torch.allclose(mu_live, mu_ds)


@needs_data
def test_twin_publishes_prediction_and_replica_failover():
    from pil import predictors as P
    from pil.data import load_split
    tr = load_split("smoke", "water_tank", "A", "train")
    pr = P.Persistence()
    fm = ForecastModel("water_tank", "P01", pr, np.full((60, 1), 0.05), "test")
    bus = InMemoryBus()
    got = []
    bus.subscribe(Topics.twin("tank1", "prediction"), lambda t, e: got.append(e))
    owner = DigitalTwinService("tank1", "water_tank", fm, bus, "dt-a", owner=True, epoch=1, sync_every=2)
    foll = DigitalTwinService("tank1", "water_tank", fm, bus, "dt-b", owner=False, epoch=1)
    to = tr.traj_obs[0]
    for r in range(40):
        bus.publish(Topics.state("tank1"), Envelope(sender="pe", seq=r, object_id="tank1", timestamp=float(to["t"][r]),
                                                    payload={"y": {"h": float(to["yff"][r, 0])},
                                                             "y_time": {"h": float(to["t"][r])},
                                                             "u_applied": {"u_pump": float(to["u"][r, 0]),
                                                                           "u_valve": float(to["u"][r, 1])}}))
        bus.advance(bus.now)
    assert got and all(e.sender == "dt-a" for e in got)
    p = got[-1].payload
    assert set(("T_lo", "R", "U", "D", "emergency", "issued_at")) <= set(p)
    assert foll.stats["syncs_applied"] > 0 and len(foll.buf.rows) > 0
    owner.fail()
    bus.publish(Topics.twin("tank1", "ownership"), Envelope(sender="orch", seq=1, timestamp=bus.now, epoch=2, payload={"owner": "dt-b"}))
    bus.advance(bus.now)
    n0 = len(got)
    for r in range(40, 60):
        bus.publish(Topics.state("tank1"), Envelope(sender="pe", seq=r, object_id="tank1", timestamp=float(to["t"][r]),
                                                    payload={"y": {"h": float(to["yff"][r, 0])},
                                                             "y_time": {"h": float(to["t"][r])},
                                                             "u_applied": {"u_pump": 0.5, "u_valve": 0.5}}))
        bus.advance(bus.now)
    assert len(got) > n0 and got[-1].sender == "dt-b" and got[-1].epoch == 2
    # a stale ownership message (lower epoch) is ignored
    bus.publish(Topics.twin("tank1", "ownership"), Envelope(sender="orch", seq=2, timestamp=bus.now, epoch=1, payload={"owner": "dt-a"}))
    bus.advance(bus.now)
    assert foll.owner and foll.stats["ignored_stale"] >= 1


def setup_bus(p_dup=0.0, seed=0):
    bus = InMemoryBus(seed=seed, delay=0.001, p_dup=p_dup)
    clock = lambda: bus.now  # noqa: E731
    pump = lambda: bus.advance(bus.now + 0.001)  # noqa: E731
    ras = {n: ResourceAgent(n, [2.0, 2.5, 1.2], bus, clock) for n in ("ve1", "ve2")}
    return bus, clock, pump, ras


@pytest.mark.parametrize("p_dup", [0.0, 0.5])
def test_2pc_over_bus_commit_rollback_and_duplicates(p_dup):
    bus, clock, pump, ras = setup_bus(p_dup)
    tx = TxClient("a1", bus, clock, pump)
    v = tx.read_versions(["ve1", "ve2"])
    ok, why = tx.execute({"ve1": {"a1": [1.0, 1.0, 0.5]}}, v, risk_weight={"a1": 0.9})
    assert ok and np.allclose(ras["ve1"].ledger.load(), [1.0, 1.0, 0.5])
    v = tx.read_versions(["ve1", "ve2"])
    ok, why = tx.execute({"ve1": {"a1": [-1.0, -1.0, -0.5]}, "ve2": {"a1": [3.0, 1.0, 0.5]}}, v)
    assert not ok and "ve2:capacity" in why
    for _ in range(20):
        pump()
    assert np.allclose(ras["ve1"].ledger.load(), [1.0, 1.0, 0.5]) and ras["ve1"].ledger.lock is None
    if p_dup:
        assert sum(r.stats["duplicates"] for r in ras.values()) > 0


def test_2pc_participant_failure_timeout_and_stale_version():
    bus, clock, pump, ras = setup_bus()
    tx = TxClient("a2", bus, clock, pump, timeout=0.05)
    v = tx.read_versions(["ve1", "ve2"])
    ras["ve2"].fail()
    ok, why = tx.execute({"ve1": {"a2": [0.5, 0.5, 0.1]}, "ve2": {"a2": [0.5, 0.5, 0.1]}}, v, ttl=0.02)
    assert not ok and why == "timeout"
    for _ in range(50):
        pump()
    assert not ras["ve1"].ledger.holdings
    ok, why = tx.execute({"ve1": {"a2": [0.5, 0.5, 0.1]}}, {"ve1": v["ve1"]})
    assert not ok and "stale_version" in why
