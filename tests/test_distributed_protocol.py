"""distributed coordination study: the distributed R1 protocol reproduces the centralised dynamics on the same frozen snapshot,
keeps the authoritative ledgers consistent, tolerates QoS-1 duplicates, and times out on a dead agent."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ncp_paths  # noqa: E402,F401
from mas import EpochLeader, NashAgent, ResourceAgent, decode_snapshot, snapshot_payload  # noqa: E402
from mqtt_communication import InMemoryBus  # noqa: E402
from nash_engine.risk_game import run_r1  # noqa: E402
from nash_engine.risk_instances import random_instance  # noqa: E402


def deploy(inst, p_dup=0.0, seed=0):
    bus = InMemoryBus(seed=seed, delay=0.001, p_dup=p_dup)
    clock = lambda: bus.now  # noqa: E731
    pump = lambda: bus.advance(bus.now + 0.001)  # noqa: E731
    nodes = [f"n{k}" for k in range(inst.K)]
    agents = [f"a{i}" for i in range(inst.N)]
    ras = {n: ResourceAgent(n, inst.C[k], bus, clock, headroom=inst.Hd[k]) for k, n in enumerate(nodes)}
    p0 = inst.ref if inst.feasible(inst.ref)[0] else inst.all_local()
    for i, s in enumerate(p0):
        if s > 0:
            ras[nodes[s - 1]].ledger.holdings[agents[i]] = inst.d[i].copy()
    nas = [NashAgent(i, agents[i], bus, clock, pump) for i in range(inst.N)]
    leader = EpochLeader("leader", bus, clock, pump, inst.N, agents)
    return bus, nodes, agents, ras, nas, leader


def ledger_profile(inst, nodes, agents, ras):
    p = np.zeros(inst.N, int)
    for k, n in enumerate(nodes):
        for h in ras[n].ledger.holdings:
            p[agents.index(h)] = k + 1
    return p


def test_snapshot_digest_roundtrip_and_tamper_detection():
    inst = random_instance(np.random.default_rng(0), N=5)
    snap = snapshot_payload(inst, 7, ["n0", "n1", "n2"], [f"a{i}" for i in range(5)])
    inst2, _ = decode_snapshot(snap)
    assert np.allclose(inst2.phi(inst.ref), inst.phi(inst.ref)) and np.isinf(inst2.T_lo).sum() == np.isinf(inst.T_lo).sum()
    snap["body"]["arrays"]["pi"]["data"][0] += 0.1
    with pytest.raises(ValueError):
        decode_snapshot(snap)


@pytest.mark.parametrize("seed,p_dup", [(s, 0.0) for s in range(6)] + [(10, 0.3), (11, 0.3)])
def test_distributed_equals_centralised(seed, p_dup):
    inst = random_instance(np.random.default_rng(500 + seed), N=6)
    central = run_r1(inst)
    bus, nodes, agents, ras, nas, leader = deploy(inst, p_dup=p_dup, seed=seed)
    snap = snapshot_payload(inst, 1, nodes, agents)
    out = leader.run(snap)
    final = nas[0].p
    assert all(np.array_equal(a.p, final) for a in nas)
    assert np.array_equal(final, central.profile), (final, central.profile)
    assert out["exchanges"] == central.exchanges
    assert np.array_equal(ledger_profile(inst, nodes, agents, ras), final), "ledgers == agreed profile"
    for n, k in zip(nodes, range(inst.K)):
        assert np.all(ras[n].ledger.load() <= inst.C[k] + 1e-9)


def test_dead_agent_times_out_epoch():
    inst = random_instance(np.random.default_rng(3), N=4)
    bus, nodes, agents, ras, nas, leader = deploy(inst)
    leader.timeout_steps = 500
    nas[2].alive = False
    with pytest.raises(TimeoutError):
        leader.run(snapshot_payload(inst, 1, nodes, agents))
