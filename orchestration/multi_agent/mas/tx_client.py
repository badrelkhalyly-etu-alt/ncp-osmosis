"""Two-phase-commit coordinator over the bus (presumed abort).

`pump()` advances the transport: for the simulated InMemoryBus it delivers due messages; for real MQTT it
sleeps briefly while the network thread delivers. A participant that does not answer before `timeout`
causes an abort of every prepared node (prepared locks also expire by TTL at the participants).
"""
from __future__ import annotations

import itertools
import threading
import time
import uuid

import itertools as _it

from mqtt_communication import Envelope, Topics

_SEQ = _it.count(1)   # per-process monotone sequence numbers for envelopes


class TxClient:
    _ids = itertools.count(1)

    def __init__(self, agent_id: str, bus, clock, pump, timeout: float = 2.0, qos: int = 1):
        self.id, self.bus, self.clock, self.pump, self.timeout, self.qos = agent_id, bus, clock, pump, timeout, qos
        self.replies: dict = {}
        self.cv = threading.Lock()
        self.stats = {"committed": 0, "aborted": 0, "timeouts": 0, "messages": 0}
        bus.subscribe(Topics.agent(agent_id, "tx_reply"), self._on_reply)

    def _on_reply(self, topic, env: Envelope):
        p = env.payload
        with self.cv:
            self.replies[(p["txid"], p["node"], p["op"])] = p

    def _send(self, node, op, txid, **kw):
        self.stats["messages"] += 1
        self.bus.publish(Topics.infra(node, "tx"),
                         Envelope(seq=next(_SEQ), sender=self.id, timestamp=self.clock(),
                                  payload={"op": op, "txid": txid, "reply_to": self.id, **kw}), qos=self.qos)

    def _wait(self, keys):
        t_end = time.monotonic() + self.timeout
        sim_end = self.clock() + self.timeout
        while True:
            with self.cv:
                if all(k in self.replies for k in keys):
                    return [self.replies[k] for k in keys]
            if time.monotonic() > t_end or self.clock() > sim_end:
                return None
            self.pump()

    def new_txid(self, tag="t"):
        return f"{self.id}-{tag}{next(self._ids)}-{uuid.uuid4().hex[:6]}"

    def read_versions(self, nodes):
        txid = self.new_txid("r")
        for n in nodes:
            self._send(n, "read", txid)
        r = self._wait([(txid, n, "read") for n in nodes])
        return None if r is None else {x["node"]: x["version"] for x in r}

    def execute(self, deltas: dict, versions: dict, ttl: float = 1.0, risk_weight=None, eligible=None,
                crash_after_prepare: bool = False):
        """deltas: node -> {holder: [cpu, ram, bw]}. Returns (ok, reason)."""
        txid = self.new_txid()
        nodes = sorted(deltas)
        for n in nodes:
            self._send(n, "prepare", txid, delta=deltas[n], expected_version=versions[n], ttl=ttl,
                       risk_weight=risk_weight or {}, eligible=eligible or [])
        r = self._wait([(txid, n, "prepare") for n in nodes])
        if r is None or not all(x["ok"] for x in r):
            for n in nodes:
                self._send(n, "abort", txid)
            self.stats["aborted"] += 1
            if r is None:
                self.stats["timeouts"] += 1
                return False, "timeout"
            return False, ",".join(f"{x['node']}:{x['reason']}" for x in r if not x["ok"])
        if crash_after_prepare:
            return False, "coordinator_crashed"
        for n in nodes:
            self._send(n, "commit", txid)
        r = self._wait([(txid, n, "commit") for n in nodes])
        if r is None or not all(x["ok"] for x in r):
            return False, "commit_unconfirmed"      # participants resolve by TTL; caller re-reads ledgers
        self.stats["committed"] += 1
        return True, "committed"
