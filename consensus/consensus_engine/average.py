"""Synchronous average consensus with Metropolis-Hastings weights (Xiao & Boyd; Olfati-Saber et al.).

x_i(t+1) = sum_j W_ij x_j(t), W doubly stochastic and symmetric on a connected undirected graph =>
x_i(t) -> mean(x(0)) geometrically with rate |lambda_2(W)|. The sum is preserved exactly at every round
(mass conservation), which is what prevents double counting of predicted demands: each agent injects
its own value ONCE, and N * mean recovers the total.  Message loss (Bernoulli per directed edge and round)
is handled by the symmetric "skip the exchange" rule: if either direction of an edge fails in a round,
neither endpoint uses it, which keeps the effective matrix doubly stochastic (mass preserved).
Theoretical guarantees in the paper are restricted to the lossless synchronous case; loss is empirical.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def random_connected_graph(n: int, extra_edges: int, rng: np.random.Generator) -> np.ndarray:
    """Ring + random chords (connected by construction). Returns a boolean adjacency matrix."""
    A = np.zeros((n, n), bool)
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = True
    added = 0
    while added < extra_edges and n > 3:
        i, j = rng.choice(n, 2, replace=False)
        if not A[i, j]:
            A[i, j] = A[j, i] = True
            added += 1
    return A


def metropolis_weights(A: np.ndarray) -> np.ndarray:
    n = len(A)
    deg = A.sum(1)
    W = np.zeros((n, n))
    for i in range(n):
        for j in np.flatnonzero(A[i]):
            W[i, j] = 1.0 / (1 + max(deg[i], deg[j]))
        W[i, i] = 1.0 - W[i].sum()
    return W


@dataclass
class ConsensusResult:
    estimates: np.ndarray        # (n, ...) each agent's estimate of the mean
    rounds: int
    messages: int
    max_rel_error: float


def average_consensus(x0: np.ndarray, A: np.ndarray, rounds: int, loss: float = 0.0,
                      rng: np.random.Generator | None = None) -> ConsensusResult:
    x0 = np.asarray(x0, float)
    x = x0.copy()
    n = len(A)
    deg = A.sum(1)
    msgs = 0
    rng = rng or np.random.default_rng(0)
    for _ in range(rounds):
        ok = A.copy()
        if loss > 0:
            fail = rng.random((n, n)) < loss
            ok &= ~(fail | fail.T)                  # symmetric skip keeps W doubly stochastic
        W = np.zeros((n, n))
        for i in range(n):
            for j in np.flatnonzero(ok[i]):
                W[i, j] = 1.0 / (1 + max(deg[i], deg[j]))
            W[i, i] = 1.0 - W[i].sum()
        x = np.tensordot(W, x, axes=1)
        msgs += int(A.sum())
    mean = x0.mean(0)
    denom = np.maximum(np.abs(mean), 1e-12)
    return ConsensusResult(x, rounds, msgs, float(np.max(np.abs(x - mean) / denom)))
