"""risk-aware placement evaluation: atomic multi-node placement transactions (exchange acceptance condition 6).

VectorLedger: one per shared node, single writer (its Resource Agent), vector capacity (cpu, ram, bw),
a predictive headroom Hd usable only by eligible (urgent) holders, a monotone version, and prepared
locks with a TTL.  Two-phase commit with PRESUMED ABORT:
  phase 1  prepare(txid, delta, expected_version, now, ttl) on every affected node: CAS on the version,
           capacity check of the authoritative post-transaction load, then the node is LOCKED for txid
           (no other prepare/commit until the lock is resolved or expires);
  phase 2  commit(txid) on all nodes, or abort(txid) on all nodes.
If the coordinator (or a participant agent) fails between the phases, every lock expires at its TTL and
the node rolls back (presumed abort): no capacity is double-allocated and no partial exchange persists.
Ownership of the digital-twin/controller identity is NOT moved by this module: the fencing-token epoch
(physical-edge CommandValidator) changes only after a successful commit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Prepared:
    txid: int
    delta: dict            # holder -> (R,) signed demand change
    expires_at: float


@dataclass
class VectorLedger:
    node_id: str
    capacity: np.ndarray
    headroom: np.ndarray | None = None
    version: int = 0
    holdings: dict = field(default_factory=dict)     # holder -> (R,) committed demand
    eligible: set = field(default_factory=set)       # holders allowed to use the headroom
    lock: Prepared | None = None
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.capacity = np.asarray(self.capacity, float)
        self.headroom = np.zeros_like(self.capacity) if self.headroom is None else np.asarray(self.headroom, float)

    def _expire(self, now: float):
        if self.lock is not None and self.lock.expires_at < now:
            self.log.append(("expired_abort", self.lock.txid, now))
            self.lock = None
            self.version += 1

    def load(self, holdings=None, eligible_only=None) -> np.ndarray:
        h = self.holdings if holdings is None else holdings
        tot = np.zeros_like(self.capacity)
        for k, v in h.items():
            if eligible_only is None or ((k in self.eligible) == eligible_only):
                tot = tot + v
        return tot

    def _after(self, delta: dict) -> dict:
        h = {k: v.copy() for k, v in self.holdings.items()}
        for k, dv in delta.items():
            h[k] = h.get(k, np.zeros_like(self.capacity)) + np.asarray(dv, float)
            if np.all(np.abs(h[k]) < 1e-12):
                del h[k]
            elif np.any(h[k] < -1e-12):
                raise ValueError(f"negative holding for {k}")
        return h

    def capacity_ok(self, holdings: dict) -> bool:
        tot = self.load(holdings)
        non_eligible = self.load(holdings, eligible_only=False)
        return bool(np.all(tot <= self.capacity + 1e-12) and np.all(non_eligible <= self.capacity - self.headroom + 1e-12))

    def prepare(self, txid: int, delta: dict, expected_version: int, now: float, ttl: float) -> str:
        self._expire(now)
        if self.lock is not None:
            return "locked"
        if expected_version != self.version:
            return "stale_version"
        try:
            h = self._after(delta)
        except ValueError:
            return "invalid_delta"
        if not self.capacity_ok(h):
            return "capacity"
        self.lock = Prepared(txid, {k: np.asarray(v, float) for k, v in delta.items()}, now + ttl)
        self.version += 1
        self.log.append(("prepared", txid, now))
        return "ok"

    def commit(self, txid: int, now: float) -> bool:
        self._expire(now)
        if self.lock is None or self.lock.txid != txid:
            return False
        self.holdings = self._after(self.lock.delta)
        self.lock = None
        self.version += 1
        self.log.append(("committed", txid, now))
        return True

    def abort(self, txid: int, now: float) -> bool:
        if self.lock is not None and self.lock.txid == txid:
            self.lock = None
            self.version += 1
            self.log.append(("aborted", txid, now))
            return True
        return False


class TwoPhaseCoordinator:
    """Coordinator of one exchange. `fail_after_prepare=True` simulates a crash between the phases."""
    _ids = itertools.count(1)

    def __init__(self, ledgers: dict):
        self.ledgers = ledgers
        self.stats = {"committed": 0, "aborted": 0, "crashed": 0}

    def execute(self, deltas: dict, versions: dict, now: float, ttl: float = 1.0,
                fail_after_prepare: bool = False, fail_participant: str | None = None) -> tuple[bool, str]:
        """deltas: node_id -> {holder: (R,) change}; versions: node_id -> observed version."""
        txid = next(self._ids)
        prepared = []
        for node, delta in sorted(deltas.items()):
            if node == fail_participant:
                reason = "participant_failed"
            else:
                reason = self.ledgers[node].prepare(txid, delta, versions[node], now, ttl)
            if reason != "ok":
                for n in prepared:
                    self.ledgers[n].abort(txid, now)
                self.stats["aborted"] += 1
                return False, f"{node}:{reason}"
            prepared.append(node)
        if fail_after_prepare:
            self.stats["crashed"] += 1
            return False, "coordinator_crashed"      # locks resolve by TTL expiry (presumed abort)
        for n in prepared:
            assert self.ledgers[n].commit(txid, now)
        self.stats["committed"] += 1
        return True, "committed"


def profile_deltas(p_old, p_new, demands: np.ndarray, node_ids: list[str], agents: list[str]) -> dict:
    """Ledger deltas for moving agents from profile p_old to p_new (strategy 0 = PE, k>0 = node k-1)."""
    deltas: dict = {}
    for i, (a, b) in enumerate(zip(p_old, p_new)):
        if a == b:
            continue
        if a > 0:
            deltas.setdefault(node_ids[a - 1], {})[agents[i]] = -demands[i]
        if b > 0:
            deltas.setdefault(node_ids[b - 1], {})[agents[i]] = demands[i]
    return deltas
