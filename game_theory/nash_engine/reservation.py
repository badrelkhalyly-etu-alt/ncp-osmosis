"""Per-node reservation ledger with compare-and-set (invariant I-RES, formal_model.pdf S8).

Each Resource Agent is the single writer of its ledger. A reservation succeeds only if the
requester's observed version equals the current version AND the capacity check passes on
the *authoritative* load (not on the requester's possibly stale estimate).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field


@dataclass
class Lease:
    token: int
    agent_id: str
    amount: float
    expires_at: float
    committed: bool = False


@dataclass
class ResourceLedger:
    node_id: str
    capacity: float
    headroom: float = 0.0
    version: int = 0
    leases: dict[int, Lease] = field(default_factory=dict)
    _tok: itertools.count = field(default_factory=lambda: itertools.count(1), repr=False)
    stats: dict = field(default_factory=lambda: {"reserved": 0, "rejected_version": 0,
                                                 "rejected_capacity": 0, "expired": 0})

    def load(self, now: float | None = None) -> float:
        if now is not None:
            self.expire(now)
        return sum(l.amount for l in self.leases.values())

    def usable(self) -> float:
        return self.capacity - self.headroom

    def expire(self, now: float):
        dead = [t for t, l in self.leases.items() if not l.committed and l.expires_at < now]
        for t in dead:
            del self.leases[t]
            self.stats["expired"] += 1
            self.version += 1

    def reserve(self, agent_id: str, amount: float, expected_version: int, now: float,
                ttl: float = 1.0) -> int | None:
        self.expire(now)
        if expected_version != self.version:
            self.stats["rejected_version"] += 1
            return None
        if self.load() + amount > self.usable() + 1e-12:
            self.stats["rejected_capacity"] += 1
            return None
        tok = next(self._tok)
        self.leases[tok] = Lease(tok, agent_id, amount, now + ttl)
        self.version += 1
        self.stats["reserved"] += 1
        return tok

    def commit(self, token: int) -> bool:
        lease = self.leases.get(token)
        if lease is None:
            return False
        lease.committed = True
        self.version += 1
        return True

    def release(self, token: int) -> bool:
        if self.leases.pop(token, None) is None:
            return False
        self.version += 1
        return True
