"""Random game instances for property tests (not an experimental workload model)."""
from __future__ import annotations

import numpy as np

from .game import Agent, PlacementGame, Strategy


def random_game(n_agents: int, n_nodes: int, seed: int, max_replicas: int = 2,
                capacity_factor: float = 0.6) -> PlacementGame:
    rng = np.random.default_rng(seed)
    b = rng.uniform(1.0, 5.0, n_nodes)
    m = rng.uniform(0.0, 2.0, n_nodes)
    agents = []
    total = 0.0
    for i in range(n_agents):
        demand_unit = rng.uniform(0.2, 1.5)
        theta = rng.uniform(0.05, 1.0)
        strats = [Strategy("PE", np.zeros(n_nodes), own_cost=rng.uniform(5, 30))]
        for k in range(n_nodes):
            for r in range(1, max_replicas + 1):
                d = np.zeros(n_nodes)
                d[k] = demand_unit * r
                strats.append(Strategy(f"N{k}x{r}", d, own_cost=rng.uniform(0, 10) / r + 0.5 * r))
        # a spread-replica strategy over two nodes (multi-resource support)
        if n_nodes >= 2:
            k1, k2 = rng.choice(n_nodes, 2, replace=False)
            d = np.zeros(n_nodes)
            d[k1] = d[k2] = demand_unit
            strats.append(Strategy(f"N{k1}+N{k2}", d, own_cost=rng.uniform(0, 8)))
        total += demand_unit
        agents.append(Agent(f"a{i}", theta, strats))
    capacity = np.full(n_nodes, capacity_factor * total * 2 / n_nodes)
    return PlacementGame(b=b, m=m, capacity=capacity, agents=agents)
