"""distributed coordination study: distributed execution of the R1 dynamics (risk-aware game + coordinated exchanges) over the bus.

Roles
  EpochLeader  rotating coordination role. It publishes the FROZEN snapshot (FPIDE) with its SHA-256
               digest, passes a turn token in agent order, collects exchange candidates, and announces the
               end of the epoch. It never computes best responses and never writes a ledger.
  NashAgent    one per application. It verifies the snapshot digest and computes its own best response
               from the snapshot plus the broadcast profile. It commits its move through two-phase commit
               with the Resource Agents (authoritative ledgers), searches exchanges in which it is the
               lower-indexed party, and validates exchange proposals addressed to it (feasibility,
               RM policy, time guard, strict Phi decrease, all recomputed locally).
Same order of operations as nash_engine.risk_game.run_r1 => identical trajectory on the same snapshot
(tests/test_distributed_protocol.py). The protocol is leader-COORDINATED (token passing), not leaderless.
A leader or agent that stops answering makes the epoch time out => FPIDE fallback (keep reference).
"""
from __future__ import annotations

import hashlib
import itertools as _it
import json

import numpy as np

from mqtt_communication import Envelope, Topics
from nash_engine.risk_game import (RiskInstance, exchange_time_ok, risk_monotone_ok, unilateral_candidates)

from .tx_client import TxClient

_SEQ = _it.count(1)
FIELDS = ("pi", "D", "d", "L_pe", "net", "b", "m", "C", "E", "S", "T_mig", "ref", "T_lo", "adm_ext", "Hd",
          "eligible")
SCALARS = ("T_guard", "lam", "mu", "nu", "eta", "T_mig_ref")


def snapshot_payload(inst: RiskInstance, epoch: int, node_ids: list[str], agent_ids: list[str]) -> dict:
    def enc(a):
        a = np.asarray(a)
        return {"dtype": str(a.dtype), "shape": list(a.shape),
                "data": np.where(np.isinf(a), 1e300, a).tolist() if a.dtype.kind == "f" else a.tolist()}
    body = {"epoch": epoch, "nodes": node_ids, "agents": agent_ids,
            "arrays": {f: enc(getattr(inst, f)) for f in FIELDS}, "scalars": {s: getattr(inst, s) for s in SCALARS}}
    raw = json.dumps(body, sort_keys=True).encode()
    return {"body": body, "digest": hashlib.sha256(raw).hexdigest()}


def decode_snapshot(p: dict) -> tuple[RiskInstance, dict]:
    raw = json.dumps(p["body"], sort_keys=True).encode()
    if hashlib.sha256(raw).hexdigest() != p["digest"]:
        raise ValueError("snapshot digest mismatch")
    b = p["body"]
    arr = {}
    for f, e in b["arrays"].items():
        a = np.array(e["data"], dtype=e["dtype"]).reshape(e["shape"])
        if a.dtype.kind == "f":
            a = np.where(a >= 1e299, np.inf, a)
        arr[f] = a
    return RiskInstance(**arr, **b["scalars"]), b


def _env(sender, payload, now, epoch):
    return Envelope(seq=next(_SEQ), sender=sender, timestamp=now, epoch=epoch, payload=payload)


class NashAgent:
    def __init__(self, idx: int, agent_id: str, bus, clock, pump, eps: float = 1e-9, policy: str = "RM",
                 tx_timeout: float = 2.0, threaded: bool = False):
        self.i, self.id, self.bus, self.clock, self.eps, self.policy = idx, agent_id, bus, clock, eps, policy
        self.tx = TxClient(agent_id, bus, clock, pump, timeout=tx_timeout)
        self.inst = None
        self.alive = True
        self._seen = set()
        self._answer = None
        self.pool = None
        if threaded:   # real MQTT: never block the client's network thread inside a callback
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nash-{agent_id}")
        self.stats = {"moves": 0, "exchanges_led": 0, "exchanges_accepted": 0, "proposals_rejected": 0,
                      "commit_failures": 0, "evaluations": 0}
        bus.subscribe(Topics.agent(agent_id, "nash"), self._on_msg)
        bus.subscribe("osmosis/epoch/+/snapshot", self._on_snapshot)
        bus.subscribe("osmosis/epoch/+/move", self._on_move)

    # ---------------------------------------------------------------- state
    def _on_snapshot(self, topic, env):
        if not self.alive:
            return
        self.inst, body = decode_snapshot(env.payload)
        self.epoch, self.nodes, self.agents = body["epoch"], body["nodes"], body["agents"]
        self.p = self.inst.ref.copy()
        if not self.inst.feasible(self.p)[0]:
            self.p = self.inst.all_local()

    def _on_move(self, topic, env):
        if self.inst is not None and env.epoch == self.epoch and env.msg_id not in self._seen:
            self._seen.add(env.msg_id)
            self.p = np.array(env.payload["profile"], int)

    def _phi(self, P):
        self.stats["evaluations"] += len(np.atleast_2d(P))
        return self.inst.phi(P)

    def _commit(self, q) -> bool:
        deltas = {}
        for x in np.flatnonzero(q != self.p):
            a, b = self.p[x], q[x]
            if a > 0:
                deltas.setdefault(self.nodes[a - 1], {})[self.agents[x]] = (-self.inst.d[x]).tolist()
            if b > 0:
                deltas.setdefault(self.nodes[b - 1], {})[self.agents[x]] = self.inst.d[x].tolist()
        if not deltas:
            return True
        v = self.tx.read_versions(sorted(deltas))
        if v is None:
            return False
        rw = {self.agents[x]: float(self.inst.w[x]) for x in np.flatnonzero(q != self.p)}
        el = [self.agents[x] for x in np.flatnonzero(q != self.p) if self.inst.eligible[x]]
        ok, _ = self.tx.execute(deltas, v, risk_weight=rw, eligible=el)
        if not ok:
            self.stats["commit_failures"] += 1
        return ok

    def _broadcast(self, q, kind):
        self.p = q.copy()
        self.bus.publish(f"osmosis/epoch/{self.epoch}/move",
                         _env(self.id, {"profile": q.tolist(), "by": self.id, "kind": kind}, self.clock(), self.epoch))

    # ---------------------------------------------------------------- protocol
    def _on_msg(self, topic, env):
        if not self.alive or self.inst is None or env.epoch != self.epoch:
            return
        if env.msg_id in self._seen:                 # QoS-1 at-least-once: drop duplicates
            return
        self._seen.add(env.msg_id)
        if env.payload["kind"] == "xanswer":         # must be handled on the network thread (no queueing)
            self._answer = (env.payload["ok"], env.payload["why"])
            return
        if self.pool is not None:
            self.pool.submit(self._handle, env)
        else:
            self._handle(env)

    def _handle(self, env):
        if "profile" in env.payload:                 # leader-carried profile: robust to cross-publisher ordering
            self.p = np.array(env.payload["profile"], int)
        k = env.payload["kind"]
        if k == "turn":
            moved = self.best_response_turn()
            self._reply_leader({"kind": "turn_done", "moved": moved, "profile": self.p.tolist()})
        elif k == "xsearch":
            self._reply_leader({"kind": "xcand", **self.exchange_candidate()})
        elif k == "xexec":
            ok = self.lead_exchange(np.array(env.payload["q"], int), env.payload["j"])
            self._reply_leader({"kind": "xdone", "ok": ok, "profile": self.p.tolist()})
        elif k == "xpropose":
            ok, why = self.validate_exchange(np.array(env.payload["q"], int), env.payload["i"])
            self.bus.publish(Topics.agent(env.sender, "nash"),
                             _env(self.id, {"kind": "xanswer", "ok": ok, "why": why}, self.clock(), self.epoch))

    def _reply_leader(self, payload):
        self.bus.publish("osmosis/epoch/leader", _env(self.id, {**payload, "agent": self.i}, self.clock(), self.epoch))

    def best_response_turn(self) -> bool:
        inst, i = self.inst, self.i
        cur = float(self._phi(self.p)[0])
        c = unilateral_candidates(inst, self.p, i)
        if len(c) == 0:
            return False
        c = c[inst.feasible(c)]
        if len(c) == 0:
            return False
        v = self._phi(c)
        j = int(np.argmin(v))
        if not v[j] < cur - self.eps:
            return False
        if not self._commit(c[j]):
            return False
        self.stats["moves"] += 1
        self._broadcast(c[j], "unilateral")
        return True

    def exchange_candidate(self) -> dict:
        """Best permitted exchange (i, j) with j > i, same scan as risk_game.best_exchange restricted to i."""
        inst, p, i = self.inst, self.p, self.i
        cur = float(self._phi(p)[0])
        S = np.arange(inst.K + 1)
        Lt0 = inst.norm_latency(p)[0]
        best = None
        for j in range(i + 1, inst.N):
            A = S[(S != p[i]) & inst.adm[i]]
            B = S[(S != p[j]) & inst.adm[j]]
            if len(A) == 0 or len(B) == 0:
                continue
            aa, bb = np.meshgrid(A, B, indexing="ij")
            Q = np.repeat(p[None], aa.size, axis=0)
            Q[:, i] = aa.ravel(); Q[:, j] = bb.ravel()
            Q = Q[inst.feasible(Q)]
            if len(Q) == 0:
                continue
            v = self._phi(Q)
            Lt = inst.norm_latency(Q)
            for qi in np.argsort(v):
                if not v[qi] < cur - self.eps:
                    break
                if self.policy == "RM" and not risk_monotone_ok(inst, Lt0, Lt[qi], i, j):
                    continue
                if not exchange_time_ok(inst, p, Q[qi], i, j):
                    continue
                if best is None or v[qi] < best[0]:
                    best = (float(v[qi]), Q[qi].tolist(), j)
                break
        return {"value": None if best is None else best[0], "q": None if best is None else best[1],
                "j": None if best is None else best[2]}

    def validate_exchange(self, q, i) -> tuple[bool, str]:
        inst, p, j = self.inst, self.p, self.i
        if not inst.feasible(q)[0]:
            return False, "infeasible"
        if not float(self._phi(q)[0]) < float(self._phi(p)[0]) - self.eps:
            return False, "no_strict_decrease"
        if self.policy == "RM" and not risk_monotone_ok(inst, inst.norm_latency(p)[0], inst.norm_latency(q)[0], i, j):
            return False, "urgency_policy"
        if not exchange_time_ok(inst, p, q, i, j):
            return False, "time_guard"
        return True, "accepted (policy-enforced)"

    def lead_exchange(self, q, j) -> bool:
        self._answer = None
        self.bus.publish(Topics.agent(self.agents[j], "nash"),
                         _env(self.id, {"kind": "xpropose", "q": q.tolist(), "i": self.i}, self.clock(), self.epoch))
        for _ in range(200_000):
            if self._answer is not None:
                break
            self.tx.pump()
        if not self._answer or not self._answer[0]:
            self.stats["proposals_rejected"] += 1
            return False
        if not self._commit(q):
            return False
        self.stats["exchanges_led"] += 1
        self._broadcast(q, "exchange")
        return True


class EpochLeader:
    def __init__(self, leader_id: str, bus, clock, pump, n_agents: int, agent_ids: list[str], timeout_steps=200_000):
        self.id, self.bus, self.clock, self.pump = leader_id, bus, clock, pump
        self.N, self.agent_ids, self.timeout_steps = n_agents, agent_ids, timeout_steps
        self.inbox = []
        self._seen = set()

        def recv(t, e):
            if e.msg_id not in self._seen:
                self._seen.add(e.msg_id)
                self.inbox.append(e)
        bus.subscribe("osmosis/epoch/leader", recv)
        self.profile = None

        def on_move(t, e):
            if e.epoch == getattr(self, "epoch", None):
                self.profile = list(e.payload["profile"])
        bus.subscribe("osmosis/epoch/+/move", on_move)
        self.log = {"turns": 0, "exchange_rounds": 0, "messages_sent": 0}

    def _send(self, idx, payload):
        if self.profile is not None:
            payload = {**payload, "profile": self.profile}
        self.log["messages_sent"] += 1
        self.bus.publish(Topics.agent(self.agent_ids[idx], "nash"), _env(self.id, payload, self.clock(), self.epoch))

    def _await(self, pred):
        for _ in range(self.timeout_steps):
            for e in list(self.inbox):
                if e.epoch == self.epoch and pred(e.payload):
                    self.inbox.remove(e)
                    return e.payload
            self.pump()
        raise TimeoutError("epoch negotiation timed out (FPIDE fallback)")

    def run(self, snapshot: dict, max_exchanges: int = 10_000) -> dict:
        self.epoch = snapshot["body"]["epoch"]
        ref = np.array(snapshot["body"]["arrays"]["ref"]["data"], int)
        inst, _ = decode_snapshot(snapshot)
        self.profile = (ref if inst.feasible(ref)[0] else inst.all_local()).tolist()
        self.bus.publish(f"osmosis/epoch/{self.epoch}/snapshot", _env(self.id, snapshot, self.clock(), self.epoch))
        self.pump()
        exchanges = 0
        while True:
            # unilateral phase: round-robin turns until a full round without a move
            while True:
                moved = False
                for i in range(self.N):
                    self._send(i, {"kind": "turn"})
                    r = self._await(lambda p, i=i: p["kind"] == "turn_done" and p["agent"] == i)
                    if r["moved"]:
                        self.profile = r["profile"]
                    moved |= r["moved"]
                    self.log["turns"] += 1
                if not moved:
                    break
            if exchanges >= max_exchanges:
                break
            self.log["exchange_rounds"] += 1
            for i in range(self.N):
                self._send(i, {"kind": "xsearch"})
            cands = [self._await(lambda p, i=i: p["kind"] == "xcand" and p["agent"] == i) for i in range(self.N)]
            cands = [c for c in cands if c["value"] is not None]
            if not cands:
                break
            best = min(cands, key=lambda c: (c["value"], c["agent"]))
            self._send(best["agent"], {"kind": "xexec", "q": best["q"], "j": best["j"]})
            r = self._await(lambda p: p["kind"] == "xdone")
            if r["ok"]:
                self.profile = r["profile"]
            if not r["ok"]:
                break                                   # FPIDE: re-snapshot next epoch
            exchanges += 1
        self.bus.publish(f"osmosis/epoch/{self.epoch}/end",
                         _env(self.id, {"exchanges": exchanges, "profile": self.profile}, self.clock(), self.epoch))
        return {"exchanges": exchanges, "profile": list(self.profile), **self.log}
