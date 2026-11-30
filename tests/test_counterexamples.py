"""mathematical formalization counterexamples: each test exhibits a failure mode that the formal model
explicitly excludes by an assumption or a protocol rule (see proofs/formalization_audit.pdf).
A test PASSES when the failure is reproduced (unguarded) AND prevented (guarded)."""
import itertools

import numpy as np
import pytest

from nash_engine import Agent, PlacementGame, Strategy, conflict_free_rounds, sequential_best_response
from nash_engine.epoch import AgentSnapshot, DecisionEpoch, EpochSnapshot, StrategySpec
from nash_engine.reservation import ResourceLedger


def two_agent_two_node(m=4.0):
    """Two identical agents, two identical nodes, no local option worth taking."""
    agents = [Agent(f"a{i}", 1.0, [Strategy("PE", np.zeros(2), 100.0),
                                    Strategy("N0", np.array([1.0, 0.0]), 0.0),
                                    Strategy("N1", np.array([0.0, 1.0]), 0.0)]) for i in range(2)]
    return PlacementGame(np.zeros(2), np.full(2, m), np.full(2, 10.0), agents)


# ---- CE1: simultaneous unrestricted best responses oscillate --------------------------------
def test_ce1_simultaneous_best_response_oscillates_conflict_free_does_not():
    g = two_agent_two_node()
    prof = [1, 1]                         # both on N0
    seen = []
    for _ in range(6):                    # Jacobi (simultaneous) best response
        seen.append(tuple(prof))
        prof = [g.best_response(i, prof)[0] for i in range(2)]
    assert seen == [(1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2)]   # period-2 cycle
    res = conflict_free_rounds(g, [1, 1])
    assert res.converged and sorted(res.profile) == [1, 2]            # T3 protocol splits them


# ---- CE2: profile-dependent (unfrozen) PIOP weights break the potential identity ----------
def test_ce2_dynamic_weights_break_weighted_potential():
    rng = np.random.default_rng(0)
    K, n = 2, 3
    b, m = rng.uniform(0.5, 2, K), rng.uniform(0.5, 2, K)
    a = rng.uniform(0.5, 1.5, n)

    def lat(i, s):
        l = np.zeros(K)
        for j, sj in enumerate(s):
            if sj < K:
                l[sj] += a[j]
        return 0.0 if s[i] == K else b[s[i]] + m[s[i]] * l[s[i]]

    def theta_dynamic(i, s):              # Q_i = observed latency / deadline, recomputed live
        return 0.2 + 0.8 * min(lat(i, s) / 3.0, 1.0)

    def J(i, s, theta):
        return theta(i, s) * a[i] * lat(i, s)

    # Monderer-Shapley: a weighted potential with fixed weights w exists iff, for every 4-cycle
    # s -> (i dev) -> (j dev) -> (i back) -> (j back), sum of cost changes / w equals 0.
    def cycle_defect(theta, weights):
        worst = 0.0
        for s in itertools.product(range(K + 1), repeat=n):
            for i, j in itertools.permutations(range(n), 2):
                for x in range(K + 1):
                    for y in range(K + 1):
                        if x == s[i] or y == s[j]:
                            continue
                        p0 = list(s); p1 = list(s); p1[i] = x
                        p2 = list(p1); p2[j] = y
                        p3 = list(p2); p3[i] = s[i]
                        tot = ((J(i, p1, theta) - J(i, p0, theta)) / weights[i]
                               + (J(j, p2, theta) - J(j, p1, theta)) / weights[j]
                               + (J(i, p3, theta) - J(i, p2, theta)) / weights[i]
                               + (J(j, p0, theta) - J(j, p3, theta)) / weights[j])
                        worst = max(worst, abs(tot))
        return worst

    frozen_theta = [theta_dynamic(i, [0, 1, 2]) for i in range(n)]     # frozen at epoch start
    frozen = lambda i, s: frozen_theta[i]
    assert cycle_defect(frozen, frozen_theta) < 1e-9                    # T1 holds
    # with live weights, no choice of fixed weights repairs it; we test the natural choices
    for w in (frozen_theta, [1.0] * n):
        assert cycle_defect(theta_dynamic, w) > 1e-3


# ---- CE3: stale resource estimates over-allocate; CAS ledger prevents it -----------------
def test_ce3_stale_estimates_conflict_and_cas_prevents():
    cap, d = 1.0, 0.6
    # both agents read load=0 at version 0 and decide independently
    stale_view = {"load": 0.0, "version": 0}
    naive_load = 0.0
    for _ in range(2):
        if stale_view["load"] + d <= cap:
            naive_load += d
    assert naive_load > cap                                              # over-allocation
    led = ResourceLedger("vf0", cap)
    t1 = led.reserve("a1", d, stale_view["version"], now=0.0)
    t2 = led.reserve("a2", d, stale_view["version"], now=0.0)
    assert t1 is not None and t2 is None and led.stats["rejected_version"] == 1
    t2b = led.reserve("a2", d, led.version, now=0.0)                    # fresh version, still too much
    assert t2b is None and led.stats["rejected_capacity"] == 1
    assert led.load() <= cap


def test_ce3b_lease_expiry_frees_capacity():
    led = ResourceLedger("ve0", 1.0)
    tok = led.reserve("a1", 0.8, 0, now=0.0, ttl=1.0)
    assert led.reserve("a2", 0.5, led.version, now=0.5) is None
    v_before = led.version
    led.load(now=2.0)                                                   # agent re-reads ledger state
    assert led.version > v_before                                       # expiry is a visible state change
    assert led.reserve("a2", 0.5, v_before, now=2.0) is None            # pre-expiry version is stale
    assert led.reserve("a2", 0.5, led.version, now=2.0) is not None    # uncommitted lease expired
    assert tok not in led.leases


# ---- CE4: empty feasible region => no GNE; Lemma L1 assumption A1 is necessary ------------
def test_ce4_empty_feasible_region_without_local_option():
    agents = [Agent(f"a{i}", 1.0, [Strategy("N0", np.array([1.0]), 0.0)]) for i in range(2)]
    g = PlacementGame(np.zeros(1), np.ones(1), np.array([1.5]), agents)
    feasible = [p for p in itertools.product([0], repeat=2) if g.feasible(list(p))]
    assert feasible == []
    with pytest.raises(ValueError):
        g.all_local_profile()
    # restoring A1 (a zero-shared-demand PE strategy) restores existence
    for ag in g.agents:
        ag.strategies.append(Strategy("PE", np.zeros(1), 5.0))
    assert g.feasible(g.all_local_profile())


# ---- CE5: equal-cost switching cycles unless a strict improvement threshold is used ------
def test_ce5_equal_cost_cycling_requires_strict_threshold():
    g = PlacementGame(np.zeros(2), np.zeros(2), np.full(2, 10.0),
                      [Agent("a", 1.0, [Strategy("N0", np.array([1.0, 0.0]), 1.0),
                                        Strategy("N1", np.array([0.0, 1.0]), 1.0)])])
    prof, moves = [0], 0
    for _ in range(10):                   # "move if not worse" rule
        cur = g.cost(0, prof)
        alt = 1 - prof[0]
        if g.cost(0, [alt]) <= cur:
            prof, moves = [alt], moves + 1
    assert moves == 10                    # never stops
    res = sequential_best_response(g, [0], eps=1e-9)
    assert res.converged and res.moves == 0


# ---- Frozen epoch mechanism -----------------------------------------------------------------
def _snapshot(t0=0.0, timeout=5.0, versions=(0, 0)):
    def strats(dmd):
        return (StrategySpec("PE", (0.0, 0.0), 8.0, 0.1, 0.0, True),
                StrategySpec("VE", (dmd, 0.0), 1.0, 0.5, 0.0, True),
                StrategySpec("VF", (0.0, dmd), 0.5, 2.0, 0.0, True))
    agents = tuple(AgentSnapshot(f"a{i}", 0.2, 0.1, 0.1, 0.1, 0.15 + 0.1 * i, 10.0, 0, strats(0.5 + 0.1 * i))
                   for i in range(5))
    return EpochSnapshot(1, t0, timeout, (1.0, 1.0, 0.5, 1.0, 1.0), 0.05, (1.0, 2.0), (1.0, 0.3),
                         (1.2, 3.0), versions, agents)


def test_epoch_snapshot_is_immutable_and_hashed():
    s = _snapshot()
    with pytest.raises(Exception):
        s.agents[0].pressure = 0.9  # frozen dataclass
    assert s.digest() == _snapshot().digest()


def test_epoch_converges_within_frozen_snapshot():
    ep = DecisionEpoch(_snapshot())
    out = ep.negotiate(clock=lambda: 1.0)
    assert out.status == "converged"
    assert ep.game.feasible(out.profile)
    assert ep.game.exploitability(out.profile) <= 1e-6 * max(a.theta for a in ep.game.agents) + 1e-12


@pytest.mark.parametrize("info,reason", [({"emergencies": ("a2",)}, "physical_emergency"),
                                         ({"failed_nodes": ("ve0",)}, "node_failure"),
                                         ({"ledger_versions": (1, 0)}, "stale_capacity")])
def test_epoch_aborts_and_falls_back(info, reason):
    ep = DecisionEpoch(_snapshot())
    out = ep.negotiate(clock=lambda: 1.0, check=lambda: info)
    assert out.status == f"aborted:{reason}"
    assert ep.game.feasible(out.profile)
    if "emergencies" in info:
        assert ep.game.agents[2].strategies[out.profile[2]].name == "PE"


def test_epoch_timeout_aborts():
    ep = DecisionEpoch(_snapshot(timeout=0.5))
    out = ep.negotiate(clock=lambda: 1.0)
    assert out.status == "aborted:timeout"
