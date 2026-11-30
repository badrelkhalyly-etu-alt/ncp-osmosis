"""Versioned application message envelope (docs/mqtt_topics.pdf).

MQTT QoS gives per-hop delivery semantics only; application-level dedup, expiry, ordering
and ownership checks are implemented on top of this envelope.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"


@dataclass
class Envelope:
    sender: str
    payload: dict[str, Any]
    timestamp: float                    # sender clock (simulated or wall time), seconds
    seq: int
    epoch: int = 0                      # decision / ownership epoch (fencing token)
    object_id: str | None = None
    expires_at: float | None = None
    schema_version: str = SCHEMA_VERSION
    msg_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @staticmethod
    def from_json(s: str | bytes) -> "Envelope":
        d = json.loads(s)
        major = str(d.get("schema_version", "0")).split(".")[0]
        if major != SCHEMA_VERSION.split(".")[0]:
            raise ValueError(f"incompatible schema_version {d.get('schema_version')}")
        return Envelope(**d)

    def expired(self, now: float) -> bool:
        return self.expires_at is not None and now > self.expires_at


class Topics:
    """Topic builders, schema v1 (prefix-free; deployments may prepend a namespace)."""

    @staticmethod
    def sensor(obj, sensor):
        return f"iot/{obj}/sensor/{sensor}"

    @staticmethod
    def actuator_cmd(obj, act="all"):
        return f"iot/{obj}/actuator/{act}/command"

    @staticmethod
    def actuator_ack(obj):
        return f"iot/{obj}/actuator/ack"

    @staticmethod
    def state(obj):
        return f"iot/{obj}/state"

    @staticmethod
    def heartbeat(obj):
        return f"iot/{obj}/heartbeat"

    @staticmethod
    def twin(obj, kind):          # state | prediction | uncertainty | sync
        return f"twin/{obj}/{kind}"

    @staticmethod
    def agent(agent_id, kind):    # state | risk | utility | proposal | consensus
        return f"agents/{agent_id}/{kind}"

    @staticmethod
    def infra(node, kind):        # capacity | load | reservation | heartbeat
        return f"infrastructure/{node}/{kind}"

    @staticmethod
    def migration(service, kind):  # proposal | commit | status
        return f"osmosis/{service}/migration/{kind}"
