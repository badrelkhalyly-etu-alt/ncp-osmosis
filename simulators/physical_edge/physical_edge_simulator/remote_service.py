"""Minimal virtual processing service (Python reference implementation of the app service).

Subscribes to iot/{obj}/state, runs the same application controller remotely, publishes
versioned commands under its ownership epoch.  The Java/Spring Boot service in
processing-services/ is the containerized counterpart (Kubernetes deployment validation).
"""
from __future__ import annotations

from mqtt_communication import Envelope, Topics

from .controllers import APP_CONTROLLERS


class RemoteAppService:
    def __init__(self, service_id: str, env_kind: str, object_id: str, transport, period: float,
                 epoch: int, processing_delay: float = 0.0, cmd_ttl: float | None = None, qos: int = 1,
                 controller_kwargs: dict | None = None):
        self.id, self.obj, self.bus, self.Ts = service_id, object_id, transport, period
        self.epoch, self.delay, self.qos = epoch, processing_delay, qos
        self.ttl = cmd_ttl if cmd_ttl is not None else 3 * period
        self.app = APP_CONTROLLERS[env_kind](**(controller_kwargs or {}))
        self.seq = 0
        self.active = True
        self.last_state_ts = -1e18
        transport.subscribe(Topics.state(object_id), self._on_state)

    def checkpoint(self) -> dict:
        return {"app": self.app.get_state(), "last_state_ts": self.last_state_ts}

    def restore(self, ck: dict):
        self.app.set_state(ck["app"])
        self.last_state_ts = ck["last_state_ts"]

    def _on_state(self, topic, env: Envelope):
        if not self.active or env.timestamp <= self.last_state_ts:   # stale / reordered state
            return
        self.last_state_ts = env.timestamp
        u = self.app.compute(env.payload["y"], self.Ts)
        self.seq += 1
        cmd = Envelope(sender=self.id, object_id=self.obj, timestamp=env.timestamp, seq=self.seq,
                       epoch=self.epoch, payload={"u": u}, expires_at=env.timestamp + self.ttl)
        self.bus.publish(Topics.actuator_cmd(self.obj), cmd, qos=self.qos)
