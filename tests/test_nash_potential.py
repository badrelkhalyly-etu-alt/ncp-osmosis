"""Numerical checks of Theorems T1-T3 and Corollary C1 (proofs/formal_model.pdf)."""
import itertools

import numpy as np
import pytest

from nash_engine import conflict_free_rounds, random_game, sequential_best_response


@pytest.mark.parametrize("seed", range(20))
def test_T1_weighted_potential_identity(seed):
    g = random_game(6, 3, seed)
    rng = np.random.default_rng(1000 + seed)
    for _ in range(200):
        prof = [int(rng.integers(len(a.strategies))) for a in g.agents]
        i = int(rng.integers(len(g.agents)))
        s_new = int(rng.integers(len(g.agents[i].strategies)))
        dev = list(prof)
        dev[i] = s_new
        dJ = g.cost(i, dev) - g.cost(i, prof)
        dPhi = g.potential(dev) - g.potential(prof)
        assert dJ == pytest.approx(g.agents[i].theta * dPhi, abs=1e-9, rel=1e-9)


def _brute_force_gne(g):
    best = None
    for prof in itertools.product(*[range(len(a.strategies)) for a in g.agents]):
        prof = list(prof)
        if g.feasible(prof):
            phi = g.potential(prof)
            if best is None or phi < best[0]:
                best = (phi, prof)
    return best


@pytest.mark.parametrize("seed", range(8))
def test_C1_potential_minimizer_is_gne(seed):
    g = random_game(3, 2, seed, max_replicas=1)
    phi, prof = _brute_force_gne(g)
    assert g.exploitability(prof) <= 1e-9


@pytest.mark.parametrize("seed", range(10))
def test_T2_sequential_terminates_at_eps_gne(seed):
    g = random_game(30, 5, seed)
    res = sequential_best_response(g, g.all_local_profile(), eps=1e-6)
    assert res.converged
    assert g.feasible(res.profile)
    assert all(b < a + 1e-12 for a, b in zip(res.potential_trace, res.potential_trace[1:]))
    # eps-GNE in normalized units
    for i in range(len(g.agents)):
        _, c = g.best_response(i, res.profile)
        assert g.cost(i, res.profile) - c <= 1e-6 * g.agents[i].theta + 1e-12


@pytest.mark.parametrize("seed", range(10))
def test_T3_conflict_free_rounds_descend_and_stay_feasible(seed):
    g = random_game(40, 6, seed)
    res = conflict_free_rounds(g, g.all_local_profile(), eps=1e-6)
    assert res.converged
    assert g.feasible(res.profile)
    tr = res.potential_trace
    assert all(b < a for a, b in zip(tr, tr[1:]))
    assert g.exploitability(res.profile) <= 1e-6 * max(a.theta for a in g.agents) + 1e-12
