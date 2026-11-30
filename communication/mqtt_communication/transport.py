"""Transports: a deterministic in-memory bus (unit tests / DES) and a real MQTT client (paho).

Both expose: publish(topic, Envelope, qos) / subscribe(pattern, callback(topic, Envelope)).
The in-memory bus is a test double, NOT a substitute for broker experiments.
"""
from __future__ import annotations

import heapq
import itertools
import threading
from typing import Callable

import numpy as np

from .envelope import Envelope

Callback = Callable[[str, Envelope], None]


def topic_matches(pattern: str, topic: str) -> bool:
    p, t = pattern.split("/"), topic.split("/")
    for i, seg in enumerate(p):
        if seg == "#":
            return True
        if i >= len(t) or (seg != "+" and seg != t[i]):
            return False
    return len(p) == len(t)


class InMemoryBus:
    """Simulated-time bus with configurable delay, jitter, loss and duplication (seeded)."""

    def __init__(self, seed: int = 0, delay: float = 0.0, jitter: float = 0.0,
                 p_loss: float = 0.0, p_dup: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.delay, self.jitter, self.p_loss, self.p_dup = delay, jitter, p_loss, p_dup
        self.subs: list[tuple[str, Callback]] = []
        self.queue: list = []
        self._ctr = itertools.count()
        self.now = 0.0
        self.stats = {"published": 0, "delivered": 0, "lost": 0, "duplicated": 0, "bytes": 0}

    def subscribe(self, pattern: str, cb: Callback):
        self.subs.append((pattern, cb))

    def publish(self, topic: str, env: Envelope, qos: int = 1, extra_delay: float = 0.0):
        """extra_delay: per-link latency added to the bus delay (integration study LatencyLink)."""
        self.stats["published"] += 1
        self.stats["bytes"] += len(env.to_json())
        if qos == 0 and self.rng.random() < self.p_loss:
            self.stats["lost"] += 1
            return
        copies = 2 if (qos == 1 and self.rng.random() < self.p_dup) else 1  # QoS1 = at-least-once
        self.stats["duplicated"] += copies - 1
        for _ in range(copies):
            d = self.delay + extra_delay + (self.jitter * self.rng.random() if self.jitter else 0.0)
            heapq.heappush(self.queue, (self.now + d, next(self._ctr), topic, env.to_json()))

    def advance(self, t: float):
        """Deliver every message due at or before t (out-of-order arrival emerges from jitter)."""
        while self.queue and self.queue[0][0] <= t + 1e-12:
            ta, _, topic, raw = heapq.heappop(self.queue)
            self.now = ta
            env = Envelope.from_json(raw)
            for pat, cb in self.subs:
                if topic_matches(pat, topic):
                    self.stats["delivered"] += 1
                    cb(topic, env)
        self.now = t


class LatencyLink:
    """Transport proxy for a service hosted on a node with a given network latency (simulated bus only):
    messages it publishes are delivered `delay` seconds later; subscriptions pass through."""

    def __init__(self, bus: "InMemoryBus", delay: float):
        self.bus, self.delay = bus, delay

    def subscribe(self, pattern: str, cb: Callback):
        self.bus.subscribe(pattern, cb)

    def publish(self, topic: str, env: Envelope, qos: int = 1):
        self.bus.publish(topic, env, qos, extra_delay=self.delay)


class MqttTransport:
    """Real MQTT client (Eclipse Mosquitto in docker/). Requires paho-mqtt >= 2."""

    def __init__(self, client_id: str, host: str = "localhost", port: int = 1883, keepalive: int = 10):
        import paho.mqtt.client as mqtt

        self._mqtt = mqtt
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  protocol=mqtt.MQTTv5)
        self.subs: list[tuple[str, int, Callback]] = []
        self.connected = threading.Event()
        self.stats = {"published": 0, "received": 0, "reconnects": 0, "bytes": 0, "decode_errors": 0}
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = lambda *a, **k: self.connected.clear()
        self.client.reconnect_delay_set(min_delay=1, max_delay=8)
        self.host, self.port, self.keepalive = host, port, keepalive

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if getattr(self, "_ever_connected", False):
            self.stats["reconnects"] += 1
        self._ever_connected = True
        for pat, qos, _ in self.subs:   # resubscribe after reconnect / broker restart
            client.subscribe(pat, qos)
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        try:
            env = Envelope.from_json(msg.payload)
        except Exception:  # malformed / incompatible schema: counted, never executed
            self.stats["decode_errors"] += 1
            return
        self.stats["received"] += 1
        for pat, _, cb in self.subs:
            if topic_matches(pat, msg.topic):
                cb(msg.topic, env)

    def start(self, timeout: float = 10.0) -> bool:
        self.client.connect_async(self.host, self.port, self.keepalive)
        self.client.loop_start()
        return self.connected.wait(timeout)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()

    def subscribe(self, pattern: str, cb: Callback, qos: int = 1):
        self.subs.append((pattern, qos, cb))
        if self.connected.is_set():
            self.client.subscribe(pattern, qos)

    def publish(self, topic: str, env: Envelope, qos: int = 1, retain: bool = False):
        raw = env.to_json()
        self.stats["published"] += 1
        self.stats["bytes"] += len(raw)
        return self.client.publish(topic, raw, qos=qos, retain=retain)
