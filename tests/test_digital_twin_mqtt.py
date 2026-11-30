"""MQTT and digital-twin integration integration against the REAL Eclipse Mosquitto broker (docker compose, port 18830).

Separate MQTT client per agent (Physical Edge, DT owner, DT follower, two Resource Agents, a coordinator).
Wall-clock timings are measured on the local host. The plant is software-emulated (stepped as fast as
possible, its simulated time is carried in the envelopes).
"""
import os
import socket
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from digital_twin_engine import DigitalTwinService, ForecastModel
from mas import ResourceAgent, TxClient
from mqtt_communication import MqttTransport, Topics
from physical_edge_simulator import Mode, PhysicalEdge
from physical_world_simulator import WaterTank

HOST = os.environ.get("NCP_MQTT_HOST", "localhost")
PORT = int(os.environ.get("NCP_MQTT_PORT", "18830"))
ROOT = Path(__file__).resolve().parents[1]


def _broker_up():
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.mqtt, pytest.mark.skipif(not _broker_up(), reason="no MQTT broker")]


def _client(name):
    c = MqttTransport(f"{name}-{uuid.uuid4().hex[:6]}", HOST, PORT)
    assert c.start(5.0)
    return c


def test_2pc_over_real_mqtt():
    ns = uuid.uuid4().hex[:6]
    clock = time.monotonic
    ra_c = [_client(f"ra{k}") for k in range(2)]
    ras = [ResourceAgent(f"ve{k}-{ns}", [2.0, 2.5, 1.2], c, clock) for k, c in enumerate(ra_c)]
    co = _client("coord")
    tx = TxClient(f"coord-{ns}", co, clock, pump=lambda: time.sleep(0.002), timeout=3.0)
    time.sleep(0.3)
    nodes = [r.node for r in ras]
    t0 = time.perf_counter()
    v = tx.read_versions(nodes)
    ok, why = tx.execute({nodes[0]: {"a1": [1.0, 1.0, 0.5]}}, v, risk_weight={"a1": 0.8})
    t_commit = time.perf_counter() - t0
    assert ok, why
    v = tx.read_versions(nodes)
    ok2, why2 = tx.execute({nodes[0]: {"a1": [-1.0, -1.0, -0.5]}, nodes[1]: {"a1": [9.0, 1.0, 0.5]}}, v)
    assert not ok2 and "capacity" in why2
    time.sleep(0.3)
    assert np.allclose(ras[0].ledger.load(), [1.0, 1.0, 0.5]) and ras[0].ledger.lock is None
    print(f"\n2PC read+prepare+commit over real MQTT: {1e3 * t_commit:.1f} ms wall-clock")
    for c in ra_c + [co]:
        c.stop()


def _model():
    p = ROOT / "digital_twins" / "models" / "dt" / "water_tank_P04.pkl"
    if p.exists():
        return ForecastModel.load(p)
    from pil import predictors as P
    return ForecastModel("water_tank", "P01", P.Persistence(), np.full((60, 1), 0.05), "fallback (no trained model)")


def test_edge_to_twin_prediction_and_failover_over_real_mqtt():
    obj = f"tank-{uuid.uuid4().hex[:6]}"
    pe_c, dta_c, dtb_c, sub_c, orch_c = (_client(n) for n in ("pe", "dta", "dtb", "sub", "orch"))
    plant = WaterTank(env_id=obj, seed=3)
    edge = PhysicalEdge("water_tank", plant, pe_c, period=1.0, mode=Mode.LOCAL, telemetry_always=True)
    fm = _model()
    a = DigitalTwinService(obj, "water_tank", fm, dta_c, "dt-a", owner=True, epoch=1, sync_every=3)
    b = DigitalTwinService(obj, "water_tank", fm, dtb_c, "dt-b", owner=False, epoch=1)
    got = []
    sub_c.subscribe(Topics.twin(obj, "prediction"), lambda t, e: got.append(e))
    time.sleep(0.4)
    for _ in range(60):
        edge.tick()
        time.sleep(0.004)
    deadline = time.time() + 5
    while not got and time.time() < deadline:
        time.sleep(0.05)
    assert got, "no prediction received over MQTT"
    assert all(e.sender == "dt-a" for e in got)
    p = got[-1].payload
    assert {"T_lo", "R", "D", "emergency", "issued_at", "predictor"} <= set(p)
    assert b.stats["syncs_applied"] > 0
    assert edge.counters["local_steps"] == 60, "LOCAL mode: control never left the Physical Edge"
    a.fail()
    from mqtt_communication import Envelope
    orch_c.publish(Topics.twin(obj, "ownership"), Envelope(sender="orch", payload={"owner": "dt-b"},
                                                         timestamp=time.time(), seq=1, epoch=2))
    time.sleep(0.3)
    n0 = len(got)
    for _ in range(30):
        edge.tick()
        time.sleep(0.004)
    deadline = time.time() + 5
    while len(got) == n0 and time.time() < deadline:
        time.sleep(0.05)
    assert len(got) > n0 and got[-1].sender == "dt-b" and got[-1].epoch == 2
    ms = a.stats["forecast_ms"] + b.stats["forecast_ms"]
    print(f"\npredictor={fm.code}: {len(got)} predictions, forecast latency median {np.median(ms):.2f} ms")
    for c in (pe_c, dta_c, dtb_c, sub_c, orch_c):
        c.stop()
