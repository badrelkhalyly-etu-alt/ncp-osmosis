"""Frozen Physics-Informed Decision Epoch (FPIDE) - proofs/formal_model.pdf S6.1.

All quantities that enter the agents' costs are frozen in an immutable, hashed snapshot at
the start of an epoch: risk, uncertainty, PIOP and its weight theta_i, deadlines, admissible
sets, the reference placement (=> migration costs), workloads/demands and node capacities
(tied to ledger versions). Consensus and Nash negotiation run against the snapshot only.

The epoch is INVALIDATED (negotiation aborted) when:
  * a physical emergency appears (fresh deadline D_i <= 0 or reference placement became
    inadmissible for some agent),
  * an infrastructure failure occurs (node heartbeat lost),
  * a ledger version moved for a reason outside this epoch's own commits,
  * the negotiation timeout expires.
Fallback on abort: emergency agents -> Physical Edge (always admissible, Lemma L1 / A1);
other agents keep their reference placement if still feasible, else Physical Edge.
No convergence claim is made ACROSS epochs (the potential changes with the snapshot).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .dynamics import conflict_free_rounds
from .game import Agent, PlacementGame, Strategy


@dataclass(frozen=True)
class StrategySpec:
    name: str
    demand: tuple[float, ...]
    base_own_cost: float          # energy + sync-error model + base latency weight-free part
    latency_own: float            # 2*delta_ik + p0_ik (multiplied by w1*Pi in phi_i)
    migration_cost: float         # M_i(s_i | reference placement), frozen
    admissible: bool


@dataclass(frozen=True)
class AgentSnapshot:
    agent_id: str
    R: float
    U: float
    Q: float
    W: float
    pressure: float               # PIOP, frozen
    deadline: float
    reference: int                # index of reference strategy (current placement)
    strategies: tuple[StrategySpec, ...]


@dataclass(frozen=True)
class EpochSnapshot:
    epoch_id: int
    t_start: float
    timeout: float
    w: tuple[float, float, float, float, float]   # w1..w5 of J_i
    eps_pi: float
    b: tuple[float, ...]
    m: tuple[float, ...]
    capacity: tuple[float, ...]
    ledger_versions: tuple[int, ...]
    agents: tuple[AgentSnapshot, ...]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=float).encode()).hexdigest()[:16]

    def theta(self, a: AgentSnapshot) -> float:
        w1, _, w3, _, _ = self.w
        th = w1 * max(a.pressure, self.eps_pi) + w3
        if th <= 0:
            raise ValueError("theta_i must be > 0: need w3 > 0 or (w1 > 0 and eps_pi > 0)")
        return th


def build_game(snap: EpochSnapshot) -> PlacementGame:
    w1, w2, _, w4, w5 = snap.w
    agents = []
    for a in snap.agents:
        pi = max(a.pressure, snap.eps_pi)
        strats = [Strategy(s.name, np.array(s.demand, float),
                           own_cost=w1 * pi * s.latency_own + s.base_own_cost + w4 * s.migration_cost,
                           admissible=s.admissible)
                  for s in a.strategies]
        agents.append(Agent(a.agent_id, snap.theta(a), strats))
    return PlacementGame(np.array(snap.b), np.array(snap.m), np.array(snap.capacity), agents)


@dataclass
class EpochOutcome:
    status: str                   # "converged" | "iteration_limit" | "aborted:<reason>"
    profile: list[int]
    rounds: int
    digest: str


class DecisionEpoch:
    def __init__(self, snap: EpochSnapshot):
        self.snap = snap
        self.game = build_game(snap)
        self.digest = snap.digest()

    def invalidation_reason(self, now: float, emergencies=(), failed_nodes=(), ledger_versions=None) -> str | None:
        if now > self.snap.t_start + self.snap.timeout:
            return "timeout"
        if emergencies:
            return "physical_emergency"
        if failed_nodes:
            return "node_failure"
        if ledger_versions is not None and tuple(ledger_versions) != self.snap.ledger_versions:
            return "stale_capacity"
        return None

    def reference_profile(self) -> list[int]:
        return [a.reference for a in self.snap.agents]

    def fallback_profile(self, emergencies=()) -> list[int]:
        prof = []
        local = self.game.all_local_profile()
        for i, a in enumerate(self.snap.agents):
            prof.append(local[i] if a.agent_id in emergencies else a.reference)
        if not self.game.feasible(prof):
            prof = local
        return prof

    def negotiate(self, clock, max_rounds=200, eps=1e-6, check=lambda: {}) -> EpochOutcome:
        """clock(): current time; check(): dict(emergencies=..., failed_nodes=..., ledger_versions=...)."""
        start = self.reference_profile()
        if not self.game.feasible(start):
            start = self.game.all_local_profile()
        prof = start
        for r in range(1, max_rounds + 1):
            info = check()
            reason = self.invalidation_reason(clock(), **info)
            if reason:
                return EpochOutcome(f"aborted:{reason}", self.fallback_profile(info.get("emergencies", ())),
                                    r - 1, self.digest)
            res = conflict_free_rounds(self.game, prof, eps=eps, max_rounds=1)
            if res.profile == prof:
                return EpochOutcome("converged", prof, r - 1, self.digest)
            prof = res.profile
        return EpochOutcome("iteration_limit", prof, max_rounds, self.digest)
