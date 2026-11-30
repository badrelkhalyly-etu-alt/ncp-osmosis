"""Equilibrium dynamics with proven termination (T2: sequential, T3: conflict-free rounds).

`conflict_free_rounds` is the computational model of the distributed protocol: in each
round every agent proposes its epsilon-improving best response; each shared node grants
at most one move touching it (lowest proposal priority wins, deterministic tie-break),
emulating per-node Resource-Agent locks.  No component computes everyone's equilibrium.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .game import PlacementGame


@dataclass
class DynamicsResult:
    profile: list[int]
    iterations: int
    moves: int
    converged: bool
    potential_trace: list[float] = field(default_factory=list)


def sequential_best_response(game: PlacementGame, profile: list[int], eps: float = 1e-9,
                             max_iter: int = 10_000, order=None) -> DynamicsResult:
    prof = list(profile)
    assert game.feasible(prof), "start profile must be feasible"
    order = list(range(len(game.agents))) if order is None else list(order)
    trace = [game.potential(prof)]
    moves = 0
    for it in range(1, max_iter + 1):
        improved = False
        for i in order:
            cur = game.cost(i, prof)
            s, c = game.best_response(i, prof)
            if cur - c > eps * game.agents[i].theta:
                prof[i] = s
                moves += 1
                improved = True
                trace.append(game.potential(prof))
        if not improved:
            return DynamicsResult(prof, it, moves, True, trace)
    return DynamicsResult(prof, max_iter, moves, False, trace)


def conflict_free_rounds(game: PlacementGame, profile: list[int], eps: float = 1e-9,
                         max_rounds: int = 1_000, priority=None, budget: int | None = None) -> DynamicsResult:
    """Parallel rounds with per-node grant locks (Theorem T3 guarantees descent)."""
    prof = list(profile)
    assert game.feasible(prof)
    n = len(game.agents)
    priority = list(range(n)) if priority is None else list(priority)
    trace = [game.potential(prof)]
    moves = 0
    for r in range(1, max_rounds + 1):
        proposals = []
        for i in range(n):
            cur = game.cost(i, prof)
            s, c = game.best_response(i, prof)
            gain = cur - c
            if gain > eps * game.agents[i].theta:
                touched = game.agents[i].strategies[prof[i]].support() | game.agents[i].strategies[s].support()
                proposals.append((-gain / game.agents[i].theta, priority[i], i, s, touched))
        if not proposals:
            return DynamicsResult(prof, r, moves, True, trace)
        proposals.sort()  # largest normalized gain first (= largest potential decrease)
        locked: set[int] = set()
        granted = 0
        for _, _, i, s, touched in proposals:
            if budget is not None and granted >= budget:
                break
            if touched & locked:
                continue
            # zero-touch moves (local<->local strategy changes) never conflict
            locked |= touched
            prof[i] = s
            granted += 1
        moves += granted
        trace.append(game.potential(prof))
        if granted == 0:  # cannot happen: first proposal always has free locks
            return DynamicsResult(prof, r, moves, False, trace)
    return DynamicsResult(prof, max_rounds, moves, False, trace)
