"""distributed coordination study on the REAL broker: distributed R1 (one MQTT client per agent / Resource Agent / leader) reaches
the same profile as the centralised dynamics on the same frozen snapshot; consensus over MQTT."""
import os
import socket
import time
import uuid

import numpy as np
import pytest

from consensus_engine import average_consensus, random_connected_graph
from mas import ConsensusAgent, EpochLeader, NashAgent, ResourceAgent, run_consensus, snapshot_payload
from mqtt_communication import MqttTransport
from nash_engine.risk_game import run_r1
from nash_engine.risk_instances import random_instance

HOST = os.environ.get("NCP_MQTT_HOST", "localhost")
PORT = int(os.environ.get("NCP_MQTT_PORT", "18830"))


def _up():
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.mqtt, pytest.mark.skipif(not _up(), reason="no MQTT broker")]


def _c(n):
    c = MqttTransport(f"{n}-{uuid.uuid4().hex[:6]}", HOST, PORT)
    assert c.start(5.0)
    return c


@pytest.mark.parametrize("seed", [1, 2])
def test_distributed_r1_over_real_mqtt(seed):
    inst = random_instance(np.random.default_rng(700 + seed), N=6)
    central = run_r1(inst)
    ns = uuid.uuid4().hex[:5]
    clock = time.monotonic
    pump = lambda: time.sleep(0.001)  # noqa: E731
    nodes = [f"n{k}-{ns}" for k in range(inst.K)]
    agents = [f"a{i}-{ns}" for i in range(inst.N)]
    clients = []
    ras = {}
    for k, n in enumerate(nodes):
        c = _c("ra"); clients.append(c)
        ras[n] = ResourceAgent(n, inst.C[k], c, clock)
    p0 = inst.ref if inst.feasible(inst.ref)[0] else inst.all_local()
    for i, s in enumerate(p0):
        if s > 0:
            ras[nodes[s - 1]].ledger.holdings[agents[i]] = inst.d[i].copy()
    nas = []
    for i in range(inst.N):
        c = _c("na"); clients.append(c)
        nas.append(NashAgent(i, agents[i], c, clock, pump, threaded=True, tx_timeout=5.0))
    lc = _c("leader"); clients.append(lc)
    leader = EpochLeader(f"leader-{ns}", lc, clock, pump, inst.N, agents, timeout_steps=200_000)
    time.sleep(0.5)
    t0 = time.perf_counter()
    out = leader.run(snapshot_payload(inst, 1 + seed, nodes, agents))
    wall = time.perf_counter() - t0
    assert np.array_equal(np.array(out["profile"]), central.profile)
    assert out["exchanges"] == central.exchanges
    time.sleep(0.3)
    lp = np.zeros(inst.N, int)
    for k, n in enumerate(nodes):
        for h in ras[n].ledger.holdings:
            lp[agents.index(h)] = k + 1
    assert np.array_equal(lp, central.profile)
    msgs = sum(c.stats["published"] for c in clients)
    print(f"\nseed {seed}: N={inst.N} K={inst.K} exchanges={out['exchanges']} turns={out['turns']} "
          f"wall={wall:.2f}s published={msgs}")
    for c in clients:
        c.stop()


def test_consensus_over_real_mqtt():
    rng = np.random.default_rng(9)
    n = 8
    A = random_connected_graph(n, 3, rng)
    ns = uuid.uuid4().hex[:5]
    ids = [f"c{i}-{ns}" for i in range(n)]
    cl = [_c("cons") for _ in range(n)]
    ags = [ConsensusAgent(ids[i], [ids[j] for j in np.flatnonzero(A[i])], cl[i], time.monotonic) for i in range(n)]
    time.sleep(0.4)
    x0 = rng.random((n, 3))
    t0 = time.perf_counter()
    x, msgs = run_consensus(ags, x0, 10, lambda: time.sleep(0.001), ns)
    wall = time.perf_counter() - t0
    assert np.allclose(x, average_consensus(x0, A, 10).estimates, atol=1e-12)
    print(f"\nconsensus over MQTT: {n} agents, 10 rounds, {msgs} messages, {wall:.2f}s")
    for c in cl:
        c.stop()
