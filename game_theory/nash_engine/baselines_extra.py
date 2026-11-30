"""mechanism-level analysis: a stronger classical baseline than B07 (re-allocation from scratch).

B07s — incremental priority preemption (sticky). Agents are processed in decreasing pressure.
- Each agent keeps its current placement if it is still admissible and feasible.
- Otherwise it takes its feasible admissible option with minimum normalised latency.
- An urgent agent (pi >= urgent_pi) that is not on its best latency option may preempt the lowest-pressure
  holder of that node. This happens only if the holder has strictly lower pressure; the holder is then
  moved to its best remaining option, and PE is always available.
No potential and no game: this is the scheduler a practitioner would write first. It needs a central,
sorted view of all pressures.
"""
from __future__ import annotations

import numpy as np

from .risk_game import RiskInstance, RunResult


def run_priority_sticky(inst: RiskInstance, urgent_pi: float = 0.5) -> RunResult:
    p = inst.ref.copy()
    if not inst.feasible(p)[0]:
        p = inst.all_local()
    order = np.lexsort((inst.D, -inst.pi))
    preemptions = 0

    def best_option(i, q):
        best, bl = 0, inst.norm_latency(np.r_[q[:i], 0, q[i + 1:]])[0, i]
        for s in np.flatnonzero(inst.adm[i]):
            r = q.copy(); r[i] = s
            if inst.feasible(r)[0]:
                lt = inst.norm_latency(r)[0, i]
                if lt < bl - 1e-12:
                    best, bl = s, lt
        return best

    for i in order:
        cur_ok = inst.adm[i, p[i]] and inst.feasible(p)[0]
        if not cur_ok:
            p[i] = 0
            p[i] = best_option(i, p)
        if inst.pi[i] < urgent_pi:
            continue
        # urgent: try the latency-best admissible node, preempting a lower-pressure holder if needed
        cand = [s for s in np.flatnonzero(inst.adm[i]) if s > 0]
        if not cand:
            continue
        lat = {s: inst.net[i, s - 1] for s in cand}
        target = min(cand, key=lambda s: lat[s])
        if p[i] == target:
            continue
        q = p.copy(); q[i] = target
        if inst.feasible(q)[0]:
            p = q
            continue
        holders = [j for j in np.flatnonzero(p == target) if inst.pi[j] < inst.pi[i]]
        for j in sorted(holders, key=lambda j: inst.pi[j]):
            q = p.copy(); q[j] = 0; q[i] = target
            if inst.feasible(q)[0]:
                q[j] = best_option(j, q)
                p = q
                preemptions += 1
                break
    r = RunResult(p, float(inst.phi(p)[0]))
    r.rejected_exchanges = {"preemptions": preemptions}
    return r
