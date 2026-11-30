"""risk-aware placement evaluation, Decision 6: minimal counterexamples and guarantees for the risk-aware game (R1), the atomic
exchange commit, and predictive reservation (R3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "game_theory"), str(ROOT / "placement"), str(ROOT / "consensus")]
from nash_engine.risk_game import (RiskInstance, exchange_ir_diagnostics, is_exchange_stable,  # noqa: E402
                                   is_unilateral_stable, run_b01, run_exhaustive, run_greedy, run_milp,
                                   run_r1, swappable_inversions, with_headroom)
from nash_engine.risk_instances import random_instance  # noqa: E402
from nash_engine.transactions import TwoPhaseCoordinator, VectorLedger, profile_deltas  # noqa: E402
from ncp_osmosis.reservation_r3 import R3Config, aggregate_exact, headroom, local_contributions  # noqa: E402
from consensus_engine import average_consensus, random_connected_graph  # noqa: E402

CRIT, NORM = 0, 1


def two_agents(ref=(0, 1), pi=(0.9, 0.1), d=((1.0, 1.0, 0.5), (1.0, 1.0, 0.5)), C=((1.2, 1.5, 1.0),),
               mu=0.0, T_mig_ve=3.0, T_lo=(100.0, np.inf), E=None, lam=0.0, adm_ext=None):
    """One critical + one non-critical agent, one fast slot (VE fits one agent), PE alternative."""
    N = 2
    E = np.zeros((N, 2)) if E is None else np.asarray(E, float)
    return RiskInstance(pi=np.array(pi), D=np.array([1.0, 1.0]), d=np.array(d, float), L_pe=np.array([0.9, 0.9]),
                        net=np.array([[0.02], [0.02]]), b=np.array([0.1]), m=np.array([0.0]), C=np.array(C, float),
                        E=E, S=np.zeros((N, 2)), T_mig=np.array([[0.5, T_mig_ve], [0.5, T_mig_ve]]),
                        ref=np.array(ref), T_lo=np.array(T_lo, float), T_guard=1.0, adm_ext=adm_ext,
                        lam=lam, mu=mu, nu=0.0, eta=0.0)


# ---------------------------------------------------------------- 1-2: priority inversion
def test_priority_inverted_gne_exists_and_exchange_resolves_it():
    inst = two_agents(ref=(0, 1))                       # inverted: non-critical holds the fast slot
    inv = np.array([0, 1])
    assert inst.feasible(inv)[0]
    assert is_unilateral_stable(inst, inv), "inverted profile is a GNE of the marginal-contribution game"
    assert run_b01(inst).profile.tolist() == [0, 1], "original theta-game also stays inverted (F1)"
    b02 = run_r1(inst, exchanges=False)
    assert b02.profile.tolist() == [0, 1] and b02.exchanges == 0
    b03 = run_r1(inst, exchanges=True)
    assert b03.profile.tolist() == [1, 0] and b03.exchanges == 1
    assert b03.phi < b02.phi
    log = b03.exchange_log[0]
    assert log["dJ_j"] > 0 and not log["individually_rational"], "exchange is NOT individually rational"
    assert swappable_inversions(inst, inv) == 1 and swappable_inversions(inst, b03.profile) == 0


def test_exhaustive_classification_two_agent_case():
    inst = two_agents(ref=(0, 1))
    ex = run_exhaustive(inst)
    stable_u = [p.tolist() for p in ex["profiles"] if is_unilateral_stable(inst, p)]
    stable_x = [p.tolist() for p in ex["profiles"] if is_exchange_stable(inst, p)]
    assert [0, 1] in stable_u and [1, 0] in stable_u
    assert stable_x == [[1, 0]] and ex["opt_profile"].tolist() == [1, 0]


# ---------------------------------------------------------------- 3-5: heterogeneous / vector resources
def test_heterogeneous_demand_makes_exchange_infeasible():
    inst = two_agents(ref=(0, 1), d=((1.5, 1.0, 0.5), (1.0, 1.0, 0.5)))   # critical needs 1.5 cpu > 1.2
    r = run_r1(inst)
    assert r.profile.tolist() == [0, 1] and r.exchanges == 0
    assert not inst.adm[CRIT, 1], "a demand exceeding node capacity is filtered as inadmissible upstream"
    # heterogeneous demands with two fast nodes: swapping a big and a small agent is infeasible on the
    # small node while relocating both is not -> the exchange search must reject infeasible candidates
    rng = np.random.default_rng(11)
    inst3 = random_instance(rng, N=6, n_ve=2, ve_slots=1.6)
    r3 = run_r1(inst3)
    assert inst3.feasible(r3.profile)[0] and r3.rejected_exchanges.get("infeasible", 0) > 0


@pytest.mark.parametrize("res_idx", [1, 2])
def test_ram_or_bandwidth_blocks_exchange(res_idx):
    d = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5]])
    d[CRIT, res_idx] = 2.0                               # cpu fits, RAM (1) or BW (2) does not
    inst = two_agents(ref=(0, 1), d=d, C=((1.2, 1.5, 1.0),))
    assert run_r1(inst).profile.tolist() == [0, 1]


def test_multiple_simultaneous_emergencies_pinned_local():
    rng = np.random.default_rng(3)
    inst = random_instance(rng, N=6)
    adm = inst.adm_ext.copy()
    adm[[0, 2, 4], 1:] = False                           # three emergencies: PE only
    fields = {f: getattr(inst, f) for f in inst.__dataclass_fields__}
    fields["adm_ext"] = adm
    inst2 = RiskInstance(**fields)
    for runner in (lambda: run_r1(inst2), lambda: run_r1(inst2, exchanges=False), lambda: run_milp(inst2),
                   lambda: run_greedy(inst2, "priority")):
        p = runner().profile
        assert np.all(p[[0, 2, 4]] == 0) and inst2.feasible(p)[0]


# ---------------------------------------------------------------- 6-8: rejection conditions
def test_infeasible_exchange_rejected_state_unchanged():
    inst = two_agents(ref=(0, 1), C=((0.9, 1.5, 1.0),))     # nobody fits VE -> ref infeasible -> local
    r = run_r1(inst)
    assert r.profile.tolist() == [0, 0]


def test_migration_cost_exceeding_benefit_rejected():
    inst = two_agents(ref=(0, 1), mu=5.0, T_mig_ve=10.0)
    r = run_r1(inst)
    assert r.profile.tolist() == [0, 1] and r.exchanges == 0
    assert r.rejected_exchanges.get("no_strict_decrease", 0) >= 1


def test_urgency_policy_rejects_worsening_critical_agent():
    E = [[0.0, 0.0], [5.0, 0.0]]                          # non-critical saves much energy on VE
    inst = two_agents(ref=(1, 0), E=E, lam=1.0)
    assert is_unilateral_stable(inst, np.array([1, 0]))
    no_policy = run_r1(inst, policy="none")
    assert no_policy.profile.tolist() == [0, 1], "pure potential descent would displace the critical agent"
    rm = run_r1(inst, policy="RM")
    assert rm.profile.tolist() == [1, 0] and rm.rejected_exchanges.get("urgency_policy", 0) >= 1


def test_exchange_time_guard():
    # direct move needs T_lo > 3 + 1; an exchange (other agent leaves first) needs T_lo > 3 + 0.5 + 1
    inst = two_agents(ref=(0, 1), T_lo=(4.2, np.inf))
    r = run_r1(inst)
    assert r.profile.tolist() == [0, 1] and r.rejected_exchanges.get("time_guard", 0) >= 1
    inst_ok = two_agents(ref=(0, 1), T_lo=(4.6, np.inf))
    assert run_r1(inst_ok).profile.tolist() == [1, 0]


# ---------------------------------------------------------------- 9, 12, 13: stale info, failures, atomicity
def ledgers_for(inst, p):
    L = {f"n{k}": VectorLedger(f"n{k}", inst.C[k]) for k in range(inst.K)}
    for i, s in enumerate(p):
        if s > 0:
            L[f"n{s - 1}"].holdings[f"a{i}"] = inst.d[i].copy()
    return L


def test_stale_consensus_information_rejected_by_cas():
    inst = two_agents(ref=(0, 1))
    L = ledgers_for(inst, [0, 1])
    co = TwoPhaseCoordinator(L)
    stale = {n: l.version for n, l in L.items()}
    L["n0"].version += 1                                   # something changed after the snapshot
    deltas = profile_deltas([0, 1], [1, 0], inst.d, ["n0"], ["a0", "a1"])
    ok, why = co.execute(deltas, stale, now=0.0)
    assert not ok and "stale_version" in why and "a1" in L["n0"].holdings


def test_atomic_commit_and_rollback_across_nodes():
    rng = np.random.default_rng(0)
    inst = random_instance(rng, N=4, n_ve=2)
    L = {f"n{k}": VectorLedger(f"n{k}", inst.C[k]) for k in range(inst.K)}
    L["n0"].holdings["a0"] = inst.d[0].copy()
    # move a0 n0 -> n1 and a1 PE -> n1 with n1 too small for both: n0's prepare succeeds, n1's fails
    L["n1"].capacity = inst.d[0] * 1.01
    deltas = {"n0": {"a0": -inst.d[0]}, "n1": {"a0": inst.d[0], "a1": inst.d[1]}}
    before = {n: (dict(l.holdings), l.lock) for n, l in L.items()}
    ok, why = TwoPhaseCoordinator(L).execute(deltas, {n: l.version for n, l in L.items()}, now=0.0)
    assert not ok and why.startswith("n1:capacity")
    for n, l in L.items():
        assert l.lock is None and set(l.holdings) == set(before[n][0])


def test_agent_or_coordinator_failure_during_exchange():
    inst = two_agents(ref=(0, 1))
    L = ledgers_for(inst, [0, 1])
    deltas = profile_deltas([0, 1], [1, 0], inst.d, ["n0"], ["a0", "a1"])
    co = TwoPhaseCoordinator(L)
    ok, why = co.execute(deltas, {"n0": L["n0"].version}, now=0.0, fail_participant="n0")
    assert not ok and L["n0"].lock is None
    ok, why = co.execute(deltas, {"n0": L["n0"].version}, now=0.0, ttl=1.0, fail_after_prepare=True)
    assert not ok and why == "coordinator_crashed" and L["n0"].lock is not None
    assert L["n0"].prepare(999, {}, L["n0"].version, now=0.5, ttl=1.0) == "locked"
    L["n0"]._expire(now=2.0)                                # presumed abort at TTL
    assert L["n0"].lock is None and set(L["n0"].holdings) == {"a1"}


# ---------------------------------------------------------------- 10-11: reservation
def test_insufficient_reserved_capacity_falls_back_local_without_violation():
    rng = np.random.default_rng(5)
    inst = random_instance(rng, N=6, n_ve=1, ve_slots=1.0)
    Hd = np.zeros_like(inst.C); Hd[0] = inst.C[0]           # whole VE reserved
    elig = np.zeros(inst.N, bool); elig[:3] = True           # three eligible, capacity ~ one
    inst2 = with_headroom(inst, Hd, elig)
    p = run_r1(inst2, start=inst2.all_local()).profile
    assert inst2.feasible(p)[0]
    assert np.all(p[3:] != 1), "non-eligible agents cannot use reserved capacity"
    assert (p[:3] == 1).sum() <= 1


def test_excessive_reservation_is_capped_and_never_evicts():
    cfg = R3Config(z=5.0, h_max=0.5)
    d = np.ones((10, 3))
    x, v, s = local_contributions(np.ones(10), d, np.zeros(10, bool))
    M, V = aggregate_exact(x, v, s, rho=1.0)
    C = np.array([[4.0, 4.0, 4.0], [2.0, 2.0, 2.0]])
    H = headroom(M, V, C, load_nonelig=np.zeros_like(C), cfg=cfg)
    assert np.all(H <= 0.5 * C + 1e-12) and np.allclose(H, 0.5 * C)
    H2 = headroom(M, V, C, load_nonelig=np.array([[3.5, 3.5, 3.5], [0, 0, 0]]), cfg=cfg)
    assert np.all(H2[0] <= 0.5 + 1e-12), "reservation fills as capacity frees; no eviction"


def test_no_double_counting_holders_and_consensus_mass():
    p = np.array([0.5, 0.5, 1.0])
    d = np.ones((3, 3))
    x, v, s = local_contributions(p, d, on_fast=np.array([False, False, True]))
    assert np.allclose(x.sum(0), 1.0), "agent already on the fast tier contributes nothing"
    rng = np.random.default_rng(0)
    A = random_connected_graph(3, 0, rng)
    r = average_consensus(x, A, rounds=50)
    assert np.allclose(r.estimates.sum(0), x.sum(0)) and r.max_rel_error < 1e-6


# ---------------------------------------------------------------- 14: emergency preemption
def test_emergency_preemption_and_local_fallback():
    adm = np.ones((2, 2), bool); adm[NORM, 1] = False         # holder of VE becomes an emergency
    inst = two_agents(ref=(0, 1), adm_ext=adm)
    r = run_r1(inst, exchanges=False)
    assert r.profile.tolist() == [1, 0], "emergency agent falls back to PE, freed slot reused"
    L = ledgers_for(inst, [0, 1])
    ok, _ = TwoPhaseCoordinator(L).execute(profile_deltas([0, 1], [0, 0], inst.d, ["n0"], ["a0", "a1"]),
                                           {"n0": L["n0"].version}, now=0.0)
    assert ok and not L["n0"].holdings


# ---------------------------------------------------------------- guarantees on random instances
@pytest.mark.parametrize("seed", range(8))
def test_exact_potential_identity_marginal_contribution(seed):
    rng = np.random.default_rng(seed)
    inst = random_instance(rng, N=5)
    for _ in range(20):
        p = rng.integers(0, inst.K + 1, inst.N)
        i = int(rng.integers(inst.N)); q = p.copy(); q[i] = int(rng.integers(0, inst.K + 1))
        dJ = inst.marginal_cost(i, q) - inst.marginal_cost(i, p)
        assert abs(dJ - (inst.phi(q)[0] - inst.phi(p)[0])) < 1e-10


@pytest.mark.parametrize("seed", range(6))
def test_termination_stability_and_milp_optimality(seed):
    rng = np.random.default_rng(100 + seed)
    inst = random_instance(rng, N=6)
    ex = run_exhaustive(inst)
    r3 = run_r1(inst)
    assert inst.feasible(r3.profile)[0] and is_exchange_stable(inst, r3.profile)
    assert r3.phi >= ex["opt_phi"] - 1e-9
    mono = np.diff(r3.phi_trace)
    assert np.all(mono < 0), "every accepted move strictly decreases Phi"
    assert abs(run_milp(inst).phi - ex["opt_phi"]) < 1e-7
    assert all(inst.feasible(f().profile)[0] for f in (lambda: run_b01(inst), lambda: run_greedy(inst, "edf")))


def test_cross_agent_priority_depends_on_risk_unlike_theta_game():
    """P5(a): the minimiser of Phi flips when the pressures are swapped (F1 invariance broken)."""
    a = run_exhaustive(two_agents(ref=(0, 0), pi=(0.9, 0.1)))["opt_profile"].tolist()
    b = run_exhaustive(two_agents(ref=(0, 0), pi=(0.1, 0.9)))["opt_profile"].tolist()
    assert a == [1, 0] and b == [0, 1]
