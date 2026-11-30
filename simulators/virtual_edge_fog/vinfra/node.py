"""Kubernetes deployment validation: emulated virtual computing node (Virtual Edge / Virtual Fog) for container deployment.

A VirtualNode hosts the node's Resource Agent (authoritative ledger, 2PC over MQTT) and emulates:
  * network + processing latency: every message the node publishes is delayed by rtt/2 + U(0, jitter),
    on a dedicated sender thread, so the paho network thread is never blocked;
  * crash-stop failure at `fail_at` seconds after start, optional recovery after `recover_after` seconds
    (the ledger is kept: the node models a restart of the agent process, not a loss of state);
  * liveness heartbeats on infrastructure/{node}/heartbeat.
Latency, capacity and failure parameters are configuration (synthetic), not measurements.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np

from mas import ResourceAgent


class DelayedTransport:
    def __init__(self, inner, mean_delay: float, jitter: float, seed: int = 0):
        self.inner, self.mean, self.jitter = inner, mean_delay, jitter
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue()
        self.alive = True
        threading.Thread(target=self._sender, daemon=True).start()

    def subscribe(self, pattern, cb, qos: int = 1):
        try:
            self.inner.subscribe(pattern, cb, qos)          # MqttTransport
        except TypeError:
            self.inner.subscribe(pattern, cb)               # simulated bus (no QoS argument)

    def publish(self, topic, env, qos: int = 1, retain: bool = False):
        due = time.monotonic() + self.mean + (self.jitter * self.rng.random() if self.jitter else 0.0)
        self.q.put((due, topic, env, qos))

    def _sender(self):
        while self.alive:
            due, topic, env, qos = self.q.get()
            dt = due - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            self.inner.publish(topic, env, qos=qos)


class VirtualNode:
    def __init__(self, node_id: str, tier: str, capacity, transport, rtt: float = 0.02, jitter: float = 0.0,
                 fail_at: float | None = None, recover_after: float | None = None, seed: int = 0):
        self.node_id, self.tier = node_id, tier
        self.link = DelayedTransport(transport, rtt / 2, jitter, seed)
        self.t0 = time.monotonic()
        self.ra = ResourceAgent(node_id, capacity, self.link, clock=time.monotonic)
        self.fail_at, self.recover_after = fail_at, recover_after
        self.state = "up"

    def tick(self):
        """Call periodically (e.g. 1 Hz): failure schedule + heartbeat."""
        el = time.monotonic() - self.t0
        if self.state == "up" and self.fail_at is not None and el >= self.fail_at:
            self.state, self.ra.alive = "down", False
        elif (self.state == "down" and self.recover_after is not None
              and el >= self.fail_at + self.recover_after):
            self.state, self.ra.alive = "up", True
        if self.state == "up":
            self.ra.heartbeat()
        return self.state
