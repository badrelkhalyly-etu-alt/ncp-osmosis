"""Kubernetes deployment validation: host agents against CONTAINERISED virtual nodes (docker compose: ncp-ve1, ncp-ve2, ncp-vf1).

Skipped unless the three node containers answer over the broker. The ledgers live inside the containers;
latency is injected inside the containers (VE rtt 20 ms, VF rtt 250 ms, plus jitter).
"""
import os
import socket
import subprocess
import time
import uuid

import numpy as np
import pytest

from mas import EpochLeader, NashAgent, TxClient, snapshot_payload
from mqtt_communication import MqttTransport
from nash_engine.risk_game import RiskInstance, run_r1
from nash_engine.risk_instances import random_instance

HOST, PORT = os.environ.get("NCP_MQTT_HOST", "localhost"), int(os.environ.get("NCP_MQTT_PORT", "18830"))
NODES = ["ve1", "ve2", "vf1"]
CAP = np.array([[2.0, 2.5, 1.2], [2.0, 2.5, 1.2], [12.0, 16.0, 8.0]])


def _containers_up():
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        out = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=10).stdout
        return all(f"ncp-{n}" in out for n in NODES)
    except Exception:
        return False


pytestmark = [pytest.mark.mqtt, pytest.mark.skipif(not _containers_up(), reason="node containers not running")]


def _c(n):
    c = MqttTransport(f"{n}-{uuid.uuid4().hex[:6]}", HOST, PORT)
    assert c.start(5.0)
    return c


def test_2pc_against_containerised_nodes_with_injected_latency():
    c = _c("host-coord")
    tx = TxClient(f"coord-{uuid.uuid4().hex[:5]}", c, time.monotonic, lambda: time.sleep(0.001), timeout=5.0)
    time.sleep(0.3)
    holder = f"h-{uuid.uuid4().hex[:6]}"
    lat = {}
    for n in NODES:
        t0 = time.perf_counter()
        v = tx.read_versions([n])
        lat[n] = time.perf_counter() - t0
        assert v is not None, f"{n} did not answer"
    assert lat["vf1"] > lat["ve1"] + 0.1, f"injected fog latency not observed: {lat}"
    v = tx.read_versions(["ve1", "vf1"])
    ok, why = tx.execute({"ve1": {holder: [0.5, 0.5, 0.2]}, "vf1": {holder: [0.5, 0.5, 0.2]}}, v)
    assert ok, why
    v = tx.read_versions(["ve1", "vf1"])
    ok, why = tx.execute({"ve1": {holder: [-0.5, -0.5, -0.2]}, "vf1": {holder: [-0.5, -0.5, -0.2]}}, v)
    assert ok, why
    print(f"\nread round-trip: ve1 {1e3 * lat['ve1']:.0f} ms, ve2 {1e3 * lat['ve2']:.0f} ms, vf1 {1e3 * lat['vf1']:.0f} ms")
    c.stop()


def test_distributed_epoch_with_containerised_ledgers():
    base = random_instance(np.random.default_rng(42), N=6)
    f = {k: getattr(base, k) for k in base.__dataclass_fields__}
    f.update(C=CAP.copy(), ref=np.zeros(base.N, int))
    adm = f["adm_ext"].copy()
    adm[:, 1:] = (f["T_lo"][:, None] > f["T_mig"][:, 1:] + f["T_guard"])
    f["adm_ext"] = adm
    inst = RiskInstance(**f)
    central = run_r1(inst)
    ns = uuid.uuid4().hex[:5]
    agents = [f"a{i}-{ns}" for i in range(inst.N)]
    clients, nas = [], []
    pump = lambda: time.sleep(0.001)  # noqa: E731
    for i in range(inst.N):
        c = _c("na"); clients.append(c)
        nas.append(NashAgent(i, agents[i], c, time.monotonic, pump, threaded=True, tx_timeout=5.0))
    lc = _c("leader"); clients.append(lc)
    leader = EpochLeader(f"leader-{ns}", lc, time.monotonic, pump, inst.N, agents)
    time.sleep(0.5)
    t0 = time.perf_counter()
    out = leader.run(snapshot_payload(inst, 1, NODES, agents))
    wall = time.perf_counter() - t0
    assert np.array_equal(np.array(out["profile"]), central.profile)
    # clean up the containers' ledgers (release what this test committed)
    tx = TxClient(f"cleanup-{ns}", lc, time.monotonic, pump, timeout=5.0)
    time.sleep(0.2)
    deltas = {}
    for i, s in enumerate(out["profile"]):
        if s > 0:
            deltas.setdefault(NODES[s - 1], {})[agents[i]] = (-inst.d[i]).tolist()
    if deltas:
        ok, why = tx.execute(deltas, tx.read_versions(sorted(deltas)))
        assert ok, f"cleanup failed: {why}"
    print(f"\ndistributed epoch with containerised ledgers: N={inst.N}, exchanges={out['exchanges']}, wall={wall:.2f}s")
    for c in clients:
        c.stop()
