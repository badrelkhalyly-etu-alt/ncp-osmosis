"""Physics-aware placement game (proofs/formal_model.pdf, section 6).

Agent cost:  J_i(s) = theta_i * sum_k a_ik(s_i) * c_k(l_k(s)) + phi_i(s_i)
with affine c_k(l) = b_k + m_k * l.  Theorem T1: weighted potential with weights theta_i.

Index convention: node index -1 denotes the agent's own Physical Edge (dedicated,
not shared, always admissible -> Lemma L1).  Shared nodes are 0..K-1.
A strategy is an integer index into the agent's strategy list; each strategy has a
demand vector over the K shared nodes (allows replicas spread over several nodes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Strategy:
    name: str
    demand: np.ndarray          # shape (K,), scalar bottleneck demand per shared node
    own_cost: float             # phi_i(s_i): network delay*pressure, energy, migration, sync
    admissible: bool = True     # hard constraints (section 5) evaluated upstream

    def support(self) -> frozenset[int]:
        return frozenset(int(k) for k in np.nonzero(self.demand > 0)[0])


@dataclass
class Agent:
    agent_id: str
    theta: float                 # w1 * max(Pi, eps) + w3  > 0
    strategies: list[Strategy]

    def __post_init__(self):
        if self.theta <= 0:
            raise ValueError("theta must be > 0 (pressure floor eps_Pi)")


@dataclass
class PlacementGame:
    b: np.ndarray                # (K,) base congestion delay
    m: np.ndarray                # (K,) congestion slope >= 0
    capacity: np.ndarray         # (K,) usable capacity (C_k - headroom h_k)
    agents: list[Agent] = field(default_factory=list)

    @property
    def K(self) -> int:
        return len(self.b)

    # ---- loads and costs -------------------------------------------------
    def loads(self, profile: list[int]) -> np.ndarray:
        l = np.zeros(self.K)
        for ag, s in zip(self.agents, profile):
            l += ag.strategies[s].demand
        return l

    def feasible(self, profile: list[int], tol: float = 1e-12) -> bool:
        if not all(ag.strategies[s].admissible for ag, s in zip(self.agents, profile)):
            return False
        return bool(np.all(self.loads(profile) <= self.capacity + tol))

    def cost(self, i: int, profile: list[int], loads: np.ndarray | None = None) -> float:
        l = self.loads(profile) if loads is None else loads
        st = self.agents[i].strategies[profile[i]]
        c = self.b + self.m * l
        return self.agents[i].theta * float(st.demand @ c) + st.own_cost

    def potential(self, profile: list[int]) -> float:
        l = self.loads(profile)
        sq = np.zeros(self.K)
        own = 0.0
        for ag, s in zip(self.agents, profile):
            st = ag.strategies[s]
            sq += st.demand ** 2
            own += st.own_cost / ag.theta
        return own + float(np.sum(self.b * l + 0.5 * self.m * (l ** 2 + sq)))

    def social_cost(self, profile: list[int]) -> float:
        l = self.loads(profile)
        return sum(self.cost(i, profile, l) for i in range(len(self.agents)))

    # ---- deviations ------------------------------------------------------
    def feasible_deviations(self, i: int, profile: list[int]):
        """Yield (s', cost') for feasible unilateral deviations of agent i."""
        l = self.loads(profile)
        cur = self.agents[i].strategies[profile[i]].demand
        others = l - cur
        for s_new, st in enumerate(self.agents[i].strategies):
            if not st.admissible:
                continue
            new_l = others + st.demand
            if np.any(new_l > self.capacity + 1e-12):
                continue
            c = self.b + self.m * new_l
            yield s_new, self.agents[i].theta * float(st.demand @ c) + st.own_cost

    def best_response(self, i: int, profile: list[int]) -> tuple[int, float]:
        best_s, best_c = profile[i], self.cost(i, profile)
        for s_new, c in self.feasible_deviations(i, profile):
            if c < best_c - 1e-15:
                best_s, best_c = s_new, c
        return best_s, best_c

    def exploitability(self, profile: list[int]) -> float:
        """max_i max_feasible-deviation [J_i(s) - J_i(s_i', s_-i)]^+ (absolute units)."""
        worst = 0.0
        for i in range(len(self.agents)):
            cur = self.cost(i, profile)
            _, c = self.best_response(i, profile)
            worst = max(worst, cur - c)
        return worst

    def all_local_profile(self) -> list[int]:
        """Profile where each agent uses a zero-demand strategy (Physical Edge) - Lemma L1."""
        prof = []
        for ag in self.agents:
            idx = [j for j, st in enumerate(ag.strategies) if not np.any(st.demand > 0) and st.admissible]
            if not idx:
                raise ValueError(f"agent {ag.agent_id} has no admissible local strategy")
            prof.append(idx[0])
        return prof
