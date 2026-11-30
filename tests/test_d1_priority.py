"""Finding F1 / Proposition D1 (proofs/formalization_audit.pdf):
positive per-agent scaling theta_i leaves best responses (hence the GNE set) unchanged, so the
PIOP enters the equilibrium only through each agent's own trade-off rho_i = w1*Pi/(w1*Pi+w3);
it creates NO priority across agents competing for the same node."""
import itertools

import numpy as np

from nash_engine import Agent, PlacementGame, Strategy, random_game


def gne_set(g):
    out = set()
    for prof in itertools.product(*[range(len(a.strategies)) for a in g.agents]):
        prof = list(prof)
        if g.feasible(prof) and g.exploitability(prof) <= 1e-9:
            out.add(tuple(prof))
    return out


def test_d1_gne_set_invariant_to_theta_scaling():
    for seed in range(6):
        g = random_game(3, 2, seed, max_replicas=1)
        base = gne_set(g)
        rng = np.random.default_rng(seed)
        for ag in g.agents:                       # rescale whole cost J_i by c_i > 0
            c = rng.uniform(0.1, 10)
            ag.theta *= c
            for st in ag.strategies:
                st.own_cost *= c
        assert gne_set(g) == base


def test_d1_priority_inversion_example():
    """One fast Virtual-Edge slot (capacity fits one agent). Agent 'risky' has Pi=0.95, agent 'calm'
    has Pi=0.05. Both remote-only options are otherwise identical. Profile (calm on VE, risky on VF)
    is a GNE: the risky agent cannot deviate to the occupied VE (infeasible), and the calm agent
    gains nothing by leaving. The PIOP does not prevent the inversion."""
    w1, w3 = 1.0, 0.2

    def agent(name, pi):
        theta = w1 * pi + w3
        lat = {"VE": 1.0, "VF": 6.0}
        return Agent(name, theta, [
            Strategy("PE", np.zeros(2), own_cost=w1 * pi * 20.0 + 5.0),     # slow local fallback
            Strategy("VE", np.array([1.0, 0.0]), own_cost=w1 * pi * lat["VE"]),
            Strategy("VF", np.array([0.0, 1.0]), own_cost=w1 * pi * lat["VF"])])

    g = PlacementGame(np.array([1.0, 1.0]), np.array([0.5, 0.1]), np.array([1.0, 10.0]),
                      [agent("risky", 0.95), agent("calm", 0.05)])
    inverted = [2, 1]  # risky->VF, calm->VE
    assert g.feasible(inverted)
    assert g.exploitability(inverted) <= 1e-12
    assert (2, 1) in gne_set(g) and (1, 2) in gne_set(g)   # both orderings are equilibria
