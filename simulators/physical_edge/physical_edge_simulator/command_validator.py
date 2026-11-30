"""Remote actuator-command validation at the Physical Edge (invariant I-OWN, formal_model.pdf S9).

Accept iff: schema ok, object matches, not expired, epoch (fencing token) >= highest seen,
(epoch, seq) not seen before (dedup/idempotency), seq increasing within the epoch
(rejects out-of-order stale commands), sender is the registered owner of that epoch.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from mqtt_communication import Envelope


@dataclass
class CommandValidator:
    object_id: str
    allowed_inputs: tuple[str, ...]
    max_epoch: int = 0
    owner: str | None = None
    last_seq: int = -1
    seen: deque = field(default_factory=lambda: deque(maxlen=4096))
    stats: Counter = field(default_factory=Counter)

    def grant(self, epoch: int, owner: str):
        """Ownership transfer issued by the orchestrator (SWITCH OWNERSHIP step)."""
        if epoch <= self.max_epoch and self.owner is not None:
            raise ValueError(f"epoch must increase: {epoch} <= {self.max_epoch}")
        self.max_epoch, self.owner, self.last_seq = epoch, owner, -1

    def validate(self, env: Envelope, now: float) -> tuple[bool, str]:
        reason = self._check(env, now)
        self.stats[reason] += 1
        if reason == "accepted":
            self.seen.append((env.epoch, env.seq))
            self.last_seq = env.seq
        return reason == "accepted", reason

    def _check(self, env: Envelope, now: float) -> str:
        if env.object_id != self.object_id:
            return "wrong_object"
        if env.expired(now):
            return "expired"
        if (env.epoch, env.seq) in self.seen:
            return "duplicate"
        if env.epoch < self.max_epoch:
            return "stale_epoch"
        if env.epoch > self.max_epoch or env.sender != self.owner:
            return "not_owner"   # tokens are granted, never self-assigned
        if env.seq <= self.last_seq:
            return "out_of_order"
        cmd = env.payload.get("u", {})
        if not cmd or any(k not in self.allowed_inputs for k in cmd) or \
                any(not isinstance(v, (int, float)) or not (0.0 <= v <= 1.0) for v in cmd.values()):
            return "invalid_payload"
        return "accepted"
