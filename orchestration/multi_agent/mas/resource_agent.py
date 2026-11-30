"""Resource Agent (World B): single writer of one virtual node's VectorLedger, served over the bus.

Topics (docs/mqtt_topics.pdf, MQTT and digital-twin integration additions):
  infrastructure/{node}/tx         requests  {op: prepare|commit|abort|read, txid, delta, expected_version, ttl}
  agents/{reply_to}/tx_reply       replies   {node, txid, op, ok, reason, version}
  infrastructure/{node}/load       published after every change: load, version, holders, headroom, risk-weighted cpu
  infrastructure/{node}/heartbeat  liveness
Idempotent under QoS-1 duplicates: a repeated prepare/commit/abort of the same txid is answered with the
original outcome and changes nothing.
"""
from __future__ import annotations

import threading

import numpy as np

import itertools as _it

from mqtt_communication import Envelope, Topics

_SEQ = _it.count(1)   # per-process monotone sequence numbers for envelopes
from nash_engine.transactions import VectorLedger


class ResourceAgent:
    def __init__(self, node_id: str, capacity, bus, clock, headroom=None, qos: int = 1):
        self.node, self.bus, self.clock, self.qos = node_id, bus, clock, qos
        self.ledger = VectorLedger(node_id, np.asarray(capacity, float), headroom)
        self.risk_weight: dict = {}            # holder -> w_i (for the published aggregate A_k)
        self.done: dict = {}                   # (txid, op) -> (ok, reason)  idempotency
        self.meta: dict = {}                   # txid -> (risk_weight, eligible) of a prepared tx
        self.lock = threading.Lock()
        self.alive = True
        self.stats = {"requests": 0, "duplicates": 0}
        bus.subscribe(Topics.infra(node_id, "tx"), self._on_tx)

    def _reply(self, env, op, ok, reason):
        to = env.payload.get("reply_to", env.sender)
        self.bus.publish(Topics.agent(to, "tx_reply"),
                         Envelope(seq=next(_SEQ), sender=f"ra-{self.node}", timestamp=self.clock(), epoch=env.epoch,
                                  payload={"node": self.node, "txid": env.payload.get("txid"), "op": op, "ok": ok,
                                           "reason": reason, "version": self.ledger.version}), qos=self.qos)

    def _on_tx(self, topic, env: Envelope):
        if not self.alive:
            return
        p = env.payload
        op, txid, now = p["op"], p.get("txid"), self.clock()
        changed = False
        with self.lock:
            self.stats["requests"] += 1
            if op == "read":
                self.ledger._expire(now)
                return self._reply(env, op, True, "read")
            key = (txid, op)
            if key in self.done:
                self.stats["duplicates"] += 1
                ok, reason = self.done[key]
                return self._reply(env, op, ok, reason)
            if op == "prepare":
                delta = {h: np.asarray(v, float) for h, v in p["delta"].items()}
                reason = self.ledger.prepare(txid, delta, p["expected_version"], now, p.get("ttl", 1.0))
                ok = reason == "ok"
                if ok:
                    self.meta[txid] = (p.get("risk_weight", {}), p.get("eligible", []))
            elif op == "commit":
                ok = self.ledger.commit(txid, now)
                reason = "committed" if ok else "no_such_prepared_tx"
                if ok:
                    rw, el = self.meta.pop(txid, ({}, []))
                    self.risk_weight.update(rw)
                    self.ledger.eligible.update(el)
                    self.risk_weight = {h: w for h, w in self.risk_weight.items() if h in self.ledger.holdings}
                    changed = True
            elif op == "abort":
                ok = self.ledger.abort(txid, now)
                reason = "aborted" if ok else "nothing_to_abort"
                self.meta.pop(txid, None)
            else:
                return self._reply(env, op, False, "unknown_op")
            self.done[key] = (ok, reason)
            self._reply(env, op, ok, reason)
        if changed:
            self.publish_load()

    def set_headroom(self, H):
        with self.lock:
            self.ledger.headroom = np.minimum(np.maximum(np.asarray(H, float), 0), self.ledger.capacity)
            self.ledger.version += 1
        self.publish_load()

    def publish_load(self):
        L = self.ledger
        A = float(sum(self.risk_weight.get(h, 0.0) * v[0] for h, v in L.holdings.items()))
        self.bus.publish(Topics.infra(self.node, "load"),
                         Envelope(seq=next(_SEQ), sender=f"ra-{self.node}", timestamp=self.clock(),
                                  payload={"load": L.load().tolist(), "version": L.version,
                                           "headroom": L.headroom.tolist(), "capacity": L.capacity.tolist(),
                                           "holders": {h: v.tolist() for h, v in L.holdings.items()},
                                           "risk_weighted_cpu": A}), qos=self.qos)

    def heartbeat(self):
        if self.alive:
            self.bus.publish(Topics.infra(self.node, "heartbeat"),
                             Envelope(seq=next(_SEQ), sender=f"ra-{self.node}", timestamp=self.clock(), payload={"ok": True}), qos=0)

    def fail(self):
        self.alive = False
