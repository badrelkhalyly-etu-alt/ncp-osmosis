"""distributed coordination study: message-based synchronous average consensus (R3 aggregation) over the bus.

Agent i publishes (round r, x_i(r), degree) on agents/{i}/consensus. Once it holds the round-r values of
all its neighbours it computes x_i(r+1) = x_i(r) + sum_j W_ij (x_j(r) - x_i(r)), with Metropolis weights
W_ij = 1 / (1 + max(deg_i, deg_j)). Lossless execution reproduces consensus_engine.average_consensus
exactly (tests/test_consensus_protocol.py). A round whose neighbour values do not arrive before the
deadline is completed with the agent's own value for the missing neighbours. That is the symmetric-skip
rule only if both ends miss each other; otherwise mass is not preserved (empirical, documented).
"""
from __future__ import annotations

import itertools as _it

import numpy as np

from mqtt_communication import Envelope, Topics

_SEQ = _it.count(1)


class ConsensusAgent:
    def __init__(self, agent_id: str, neighbours: list[str], bus, clock, tag: str = "r3"):
        self.id, self.nb, self.bus, self.clock, self.tag = agent_id, list(neighbours), bus, clock, tag
        self.deg = len(self.nb)
        self.inbox: dict = {}                     # (session, round) -> {sender: (x, deg)}
        self.messages = 0
        for j in self.nb:
            bus.subscribe(Topics.agent(j, "consensus"), self._on)

    def _on(self, topic, env: Envelope):
        p = env.payload
        if p.get("tag") != self.tag:
            return
        self.inbox.setdefault((p["session"], p["round"]), {})[env.sender] = (np.array(p["x"], float), p["deg"])

    def publish(self, session, r, x):
        self.messages += 1
        self.bus.publish(Topics.agent(self.id, "consensus"),
                         Envelope(seq=next(_SEQ), sender=self.id, timestamp=self.clock(),
                                  payload={"tag": self.tag, "session": session, "round": r, "x": np.asarray(x).tolist(),
                                           "deg": self.deg}))

    def ready(self, session, r):
        return len(self.inbox.get((session, r), {})) >= self.deg

    def step(self, session, r, x):
        got = self.inbox.pop((session, r), {})
        new = np.array(x, float)
        for j in self.nb:
            if j in got:
                xj, dj = got[j]
                new = new + (xj - x) / (1 + max(self.deg, dj))
        return new


def run_consensus(agents: list[ConsensusAgent], x0: np.ndarray, rounds: int, pump, session: str,
                  max_pump: int = 100_000):
    """Drive synchronous rounds; pump() delivers messages (InMemoryBus.advance or a short sleep)."""
    x = [np.array(v, float) for v in x0]
    for r in range(rounds):
        for a, xi in zip(agents, x):
            a.publish(session, r, xi)
        for _ in range(max_pump):
            if all(a.ready(session, r) for a in agents):
                break
            pump()
        x = [a.step(session, r, xi) for a, xi in zip(agents, x)]
    return np.array(x), sum(a.messages for a in agents)
