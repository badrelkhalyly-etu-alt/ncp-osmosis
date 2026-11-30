"""risk-aware placement evaluation / R1: Risk-Aware Predictive Osmotic Game with coordinated (bilateral) exchanges.

Specification: proofs/risk_aware_game_proofs.pdf. All inputs are FROZEN per epoch (FPIDE, A1-A5).

Strategies: s_i in {0 = PE (own Physical Edge, zero shared demand, always admissible), 1..K = shared node k-1}.
Resources r in {cpu, ram, bw}; agent i demands d[i, r] on the node that hosts it.

Normalised latency      Lt_i(s) = L_i(s) / D_i,
  L_i(PE)  = L_pe[i]
  L_i(k)   = net[i, k] + d_cpu[i] * (b[k] + m[k] * load_cpu[k](s))        (affine congestion)
Global potential (risk-weighted social cost):
  Phi(s) = sum_i [ pi_i Lt_i(s) + lam E[i, s_i] + mu M[i, s_i] + nu S[i, s_i] ]
           + eta * sum_k sum_r omega_r (load[k, r] / C[k, r])^2
Agent cost = marginal contribution ("wonderful life" utility, Wolpert & Tumer; Marden & Wierman):
  J_i(s) = Phi(s) - Phi(PE, s_-i)      =>  J_i(s'_i, s_-i) - J_i(s) = Phi(s'_i, s_-i) - Phi(s)   (exact potential)
Hard constraints (shared, vector):  load_all[k, r] <= C[k, r]  and  load_nonEligible[k, r] <= C[k, r] - Hd[k, r]
(Hd = R3 predictive headroom, usable only by eligible = urgent agents).  Per-agent admissibility adm[i, s]
comes from pioP.admissible (deadline, migration + guard, emergency) and the worst-case latency check.

Bilateral exchange X(i, j, a, b): i -> a, j -> b simultaneously (a != s_i, b != s_j). Accepted iff
  (1)-(2) the resulting profile is feasible and admissible for both agents,
  (3) urgency policy RM ("risk-monotone"): an agent whose normalised latency increases must have strictly
      lower frozen pressure than the other party; emergency agents are pinned to PE (admissibility);
      time guard: every agent entering a non-PE location needs T_lo > T_mig,i + T_mig,j + T_guard
      (break-before-make: the exchange completes in at most the sum of both migrations),
  (4) Phi decreases strictly: dPhi < -eps,
  (5) migration is justified: migration costs are inside Phi, so (4) already nets them out,
  (6) atomic commit: performed by nash_engine.transactions (two-phase commit over node ledgers).
Cooperation is ENFORCED BY POLICY (protocol rule accepted at admission); an exchange is generally NOT
individually rational for the agent whose cost increases. `exchange_ir_diagnostics` reports whether a
budget-balanced side payment could compensate it.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace

import numpy as np

OMEGA = np.array([1.0, 0.5, 0.5])        # cpu, ram, bw weights of the soft congestion term


@dataclass
class RiskInstance:
    pi: np.ndarray            # (N,) frozen pressure, floored at eps_pi > 0
    D: np.ndarray             # (N,) control deadline [s], > 0
    d: np.ndarray             # (N, R) demand when remote
    L_pe: np.ndarray          # (N,) local processing latency [s]
    net: np.ndarray           # (N, K) network latency to node k [s]
    b: np.ndarray             # (K,) base per-unit-cpu processing delay
    m: np.ndarray             # (K,) congestion slope
    C: np.ndarray             # (K, R) capacity
    E: np.ndarray             # (N, K+1) normalised energy per strategy
    S: np.ndarray             # (N, K+1) normalised DT-sync error per strategy
    T_mig: np.ndarray         # (N, K+1) migration time to strategy [s] (0 for PE)
    ref: np.ndarray           # (N,) reference (current) strategy -> migration costs
    T_lo: np.ndarray          # (N,) conservative crossing time [s] (inf if none)
    T_guard: float = 1.0
    adm_ext: np.ndarray | None = None    # (N, K+1) external admissibility (pioP); None = all True
    Hd: np.ndarray | None = None         # (K, R) predictive headroom (R3); None = 0
    eligible: np.ndarray | None = None   # (N,) may use headroom
    lam: float = 0.3
    mu: float = 0.5
    nu: float = 0.2
    eta: float = 0.05
    T_mig_ref: float = 10.0              # normalisation of migration cost

    def __post_init__(self):
        self.N, self.K = self.net.shape
        if np.any(self.pi <= 0) or np.any(self.D <= 0):
            raise ValueError("pi and D must be > 0 (floors)")
        if self.Hd is None:
            self.Hd = np.zeros_like(self.C)
        if self.eligible is None:
            self.eligible = np.zeros(self.N, bool)
        if np.any(self.Hd < 0) or np.any(self.Hd > self.C):
            raise ValueError("headroom must satisfy 0 <= Hd <= C")
        self.w = self.pi / self.D
        # migration cost (normalised, frozen against the reference placement)
        M = np.minimum(self.T_mig / self.T_mig_ref, 1.0)
        M[np.arange(self.N), self.ref] = 0.0
        self.M = M
        lin = np.empty((self.N, self.K + 1))
        lin[:, 0] = self.w * self.L_pe
        lin[:, 1:] = self.w[:, None] * (self.net + self.d[:, :1] * self.b[None, :])
        self.lin = lin + self.lam * self.E + self.mu * self.M + self.nu * self.S
        self.adm = self._admissibility()

    # ------------------------------------------------------------------ admissibility
    def worst_latency(self) -> np.ndarray:
        """(N, K) latency with the node CPU fully loaded (decouples deadlines from others' choices)."""
        return self.net + self.d[:, :1] * (self.b + self.m * self.C[:, 0])[None, :]

    def _admissibility(self) -> np.ndarray:
        a = np.ones((self.N, self.K + 1), bool)
        a[:, 1:] = self.worst_latency() <= self.D[:, None]
        a[:, 1:] &= np.all(self.d[:, None, :] <= self.C[None, :, :], axis=2)
        if self.adm_ext is not None:
            a &= self.adm_ext
        a[:, 0] = True                                   # A1: PE always admissible
        return a

    # ------------------------------------------------------------------ evaluation
    def loads(self, P: np.ndarray, mask_agents: np.ndarray | None = None) -> np.ndarray:
        """P: (M, N) profiles -> (M, K, R) loads (optionally restricted to a subset of agents)."""
        P = np.atleast_2d(P)
        d = self.d if mask_agents is None else self.d * mask_agents[:, None]
        oh = (P[:, :, None] == (np.arange(self.K) + 1)[None, None, :]).astype(float)   # (M, N, K)
        return np.einsum("mnk,nr->mkr", oh, d)

    def phi(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        lin = np.take_along_axis(self.lin[None, :, :], P[:, :, None], axis=2)[:, :, 0].sum(1)
        oh = (P[:, :, None] == (np.arange(self.K) + 1)[None, None, :]).astype(float)
        A = np.einsum("mnk,n->mk", oh, self.w * self.d[:, 0])           # risk-weighted cpu demand per node
        l = np.einsum("mnk,nr->mkr", oh, self.d)
        cong = (self.m[None, :] * A * l[:, :, 0]).sum(1)
        soft = self.eta * ((l / self.C[None]) ** 2 * OMEGA[None, None, :]).sum((1, 2))
        return lin + cong + soft

    def feasible(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        ok = self.adm[np.arange(self.N)[None, :], P].all(1)
        l_all = self.loads(P)
        ok &= np.all(l_all <= self.C[None] + 1e-12, axis=(1, 2))
        if np.any(self.Hd > 0):
            l_ne = self.loads(P, mask_agents=(~self.eligible).astype(float))
            ok &= np.all(l_ne <= (self.C - self.Hd)[None] + 1e-12, axis=(1, 2))
        return ok

    def norm_latency(self, P: np.ndarray) -> np.ndarray:
        """(M, N) normalised latency L_i / D_i."""
        P = np.atleast_2d(P)
        l = self.loads(P)[:, :, 0]                                       # (M, K)
        Lr = self.net[None] + self.d[None, :, :1] * (self.b + self.m * l[:, None, :])   # (M, N, K)
        L = np.where(P == 0, self.L_pe[None], np.take_along_axis(
            Lr, np.clip(P - 1, 0, None)[:, :, None], axis=2)[:, :, 0])
        return L / self.D[None]

    def marginal_cost(self, i: int, p: np.ndarray) -> float:
        q = p.copy(); q[i] = 0
        return float(self.phi(p)[0] - self.phi(q)[0])

    def theta_cost(self, i: int, p: np.ndarray, w1=1.0, w3=0.2) -> float:
        """B01 (original NCP game, formal_model S6): theta-weighted OWN cost, no externality."""
        th = w1 * self.pi[i] + w3
        Lt = self.norm_latency(p)[0, i]
        s = p[i]
        return float(th * Lt + self.lam * self.E[i, s] + self.mu * self.M[i, s] + self.nu * self.S[i, s])

    def all_local(self) -> np.ndarray:
        return np.zeros(self.N, int)


# ---------------------------------------------------------------------------- dynamics
@dataclass
class RunResult:
    profile: np.ndarray
    phi: float
    unilateral_moves: int = 0
    exchanges: int = 0
    rejected_exchanges: dict = field(default_factory=dict)
    phi_trace: list = field(default_factory=list)
    exchange_log: list = field(default_factory=list)
    iterations: int = 0
    seconds: float = 0.0
    evaluations: int = 0


def unilateral_candidates(inst: RiskInstance, p: np.ndarray, i: int):
    cand = np.repeat(p[None], inst.K + 1, axis=0)
    cand[:, i] = np.arange(inst.K + 1)
    keep = (np.arange(inst.K + 1) != p[i]) & inst.adm[i]
    return cand[keep]


def improve_unilateral(inst: RiskInstance, p: np.ndarray, eps: float, res: RunResult, max_iter=10_000):
    """Sequential (round-robin) best response on Phi = marginal-contribution best response."""
    cur = float(inst.phi(p)[0])
    for _ in range(max_iter):
        moved = False
        for i in range(inst.N):
            c = unilateral_candidates(inst, p, i)
            if len(c) == 0:
                continue
            c = c[inst.feasible(c)]
            if len(c) == 0:
                continue
            v = inst.phi(c); res.evaluations += len(c)
            j = int(np.argmin(v))
            if v[j] < cur - eps:
                p, cur = c[j].copy(), float(v[j])
                res.unilateral_moves += 1; res.phi_trace.append(cur); moved = True
        res.iterations += 1
        if not moved:
            return p, cur
    raise RuntimeError("unilateral dynamics exceeded max_iter (should be impossible within a frozen epoch)")


def exchange_time_ok(inst: RiskInstance, p: np.ndarray, q: np.ndarray, i: int, j: int) -> bool:
    T_ex = inst.T_mig[i, q[i]] * (q[i] != p[i]) + inst.T_mig[j, q[j]] * (q[j] != p[j])
    for x in (i, j):
        if q[x] != 0 and q[x] != p[x] and not (inst.T_lo[x] > T_ex + inst.T_guard):
            return False
    return True


def risk_monotone_ok(inst: RiskInstance, Lt_before: np.ndarray, Lt_after: np.ndarray, i: int, j: int,
                     tol: float = 1e-12) -> bool:
    for x, y in ((i, j), (j, i)):
        if Lt_after[x] > Lt_before[x] + tol and not (inst.pi[x] < inst.pi[y]):
            return False
    return True


def best_exchange(inst: RiskInstance, p: np.ndarray, cur: float, eps: float, res: RunResult,
                  policy: str = "RM"):
    """Steepest permitted bilateral exchange, or None. Rejection reasons are counted."""
    best = None
    S = np.arange(inst.K + 1)
    Lt0 = inst.norm_latency(p)[0]
    for i, j in itertools.combinations(range(inst.N), 2):
        A = S[(S != p[i]) & inst.adm[i]]
        B = S[(S != p[j]) & inst.adm[j]]
        if len(A) == 0 or len(B) == 0:
            continue
        aa, bb = np.meshgrid(A, B, indexing="ij")
        Q = np.repeat(p[None], aa.size, axis=0)
        Q[:, i] = aa.ravel(); Q[:, j] = bb.ravel()
        feas = inst.feasible(Q)
        res.rejected_exchanges["infeasible"] = res.rejected_exchanges.get("infeasible", 0) + int((~feas).sum())
        Q = Q[feas]
        if len(Q) == 0:
            continue
        v = inst.phi(Q); res.evaluations += len(Q)
        Lt = inst.norm_latency(Q)
        for qi in np.argsort(v):
            if not v[qi] < cur - eps:
                res.rejected_exchanges["no_strict_decrease"] = res.rejected_exchanges.get("no_strict_decrease", 0) + 1
                break
            q = Q[qi]
            if policy == "RM" and not risk_monotone_ok(inst, Lt0, Lt[qi], i, j):
                res.rejected_exchanges["urgency_policy"] = res.rejected_exchanges.get("urgency_policy", 0) + 1
                continue
            if not exchange_time_ok(inst, p, q, i, j):
                res.rejected_exchanges["time_guard"] = res.rejected_exchanges.get("time_guard", 0) + 1
                continue
            if best is None or v[qi] < best[0]:
                best = (float(v[qi]), q.copy(), i, j)
            break
    return best


def run_r1(inst: RiskInstance, start: np.ndarray | None = None, exchanges: bool = True, eps: float = 1e-9,
           policy: str = "RM", commit=None, max_exchanges: int = 10_000) -> RunResult:
    """B02 (exchanges=False) / B03 (exchanges=True). `commit(p, q, i, j) -> bool` performs the atomic
    commit (two-phase over ledgers); a failed commit leaves p unchanged and is counted."""
    t0 = time.perf_counter()
    p = (inst.ref if start is None else start).copy()
    if not inst.feasible(p)[0]:
        p = inst.all_local()                         # FPIDE fallback (A1)
    res = RunResult(p, float(inst.phi(p)[0]))
    res.phi_trace.append(res.phi)
    p, cur = improve_unilateral(inst, p, eps, res)
    while exchanges and res.exchanges < max_exchanges:
        bx = best_exchange(inst, p, cur, eps, res, policy)
        if bx is None:
            break
        v, q, i, j = bx
        if commit is not None and not commit(p, q, i, j):
            res.rejected_exchanges["commit_failed"] = res.rejected_exchanges.get("commit_failed", 0) + 1
            break                                    # epoch would be re-snapshotted (FPIDE)
        res.exchange_log.append({"i": i, "j": j, "from": (int(p[i]), int(p[j])), "to": (int(q[i]), int(q[j])),
                                 "dphi": v - cur, **exchange_ir_diagnostics(inst, p, q, i, j)})
        p, cur = q, v
        res.exchanges += 1; res.phi_trace.append(cur)
        p, cur = improve_unilateral(inst, p, eps, res)
    res.profile, res.phi, res.seconds = p, cur, time.perf_counter() - t0
    return res


def exchange_ir_diagnostics(inst: RiskInstance, p, q, i, j) -> dict:
    """Changes of the agents' own marginal-contribution costs and of their own normalised latency.
    'compensable' = a budget-balanced transfer from the gaining to the losing agent exists (dJ_i + dJ_j < 0)."""
    dJ = [inst.marginal_cost(x, q) - inst.marginal_cost(x, p) for x in (i, j)]
    Lp, Lq = inst.norm_latency(p)[0], inst.norm_latency(q)[0]
    return {"dJ_i": dJ[0], "dJ_j": dJ[1], "individually_rational": bool(max(dJ) <= 1e-12),
            "compensable": bool(dJ[0] + dJ[1] < 0), "dLt_i": float(Lq[i] - Lp[i]), "dLt_j": float(Lq[j] - Lp[j])}


def run_b01(inst: RiskInstance, start=None, eps=1e-9, max_iter=10_000) -> RunResult:
    """Original theta-weighted game (selfish own cost) under the same hard constraints."""
    t0 = time.perf_counter()
    p = (inst.ref if start is None else start).copy()
    if not inst.feasible(p)[0]:
        p = inst.all_local()
    res = RunResult(p, 0.0)
    for _ in range(max_iter):
        moved = False
        for i in range(inst.N):
            c = unilateral_candidates(inst, p, i)
            c = c[inst.feasible(c)] if len(c) else c
            if len(c) == 0:
                continue
            cur = inst.theta_cost(i, p)
            vals = [inst.theta_cost(i, x) for x in c]
            k = int(np.argmin(vals))
            if vals[k] < cur - eps:
                p = c[k].copy(); res.unilateral_moves += 1; moved = True
        res.iterations += 1
        if not moved:
            break
    else:
        raise RuntimeError("B01 did not converge")
    res.profile, res.phi, res.seconds = p, float(inst.phi(p)[0]), time.perf_counter() - t0
    return res


def run_greedy(inst: RiskInstance, order: str) -> RunResult:
    """B06 'edf' (deadline ascending) / B07 'priority' (pressure descending, preemptive re-allocation from
    scratch): each agent in order takes its admissible feasible option of minimum normalised latency."""
    t0 = time.perf_counter()
    if order == "edf":
        seq = np.lexsort((-inst.pi, inst.D))
    elif order == "priority":
        seq = np.lexsort((inst.D, -inst.pi))
    else:
        raise ValueError(order)
    p = inst.all_local()
    placed = np.zeros(inst.N, bool)
    for i in seq:
        best, bl = 0, np.inf
        for s in np.flatnonzero(inst.adm[i]):
            q = p.copy(); q[i] = s
            # feasibility w.r.t. agents placed so far (others are still at PE -> zero demand)
            if not inst.feasible(q)[0]:
                continue
            lt = inst.norm_latency(q)[0, i]
            if lt < bl - 1e-12:
                best, bl = s, lt
        p[i] = best; placed[i] = True
    return RunResult(p, float(inst.phi(p)[0]), seconds=time.perf_counter() - t0)


def enumerate_profiles(inst: RiskInstance, chunk: int = 200_000):
    choices = [np.flatnonzero(inst.adm[i]) for i in range(inst.N)]
    total = int(np.prod([len(c) for c in choices]))
    it = itertools.product(*choices)
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            return
        yield np.array(block, dtype=int), total


def run_exhaustive(inst: RiskInstance, eps: float = 1e-9) -> dict:
    """B09: global optimum + classification of every feasible profile (unilateral-stable = GNE of the
    marginal-contribution game; exchange-stable under policy RM)."""
    t0 = time.perf_counter()
    best_v, best_p, feas_profiles, vals = np.inf, None, [], []
    for P, _ in enumerate_profiles(inst):
        f = inst.feasible(P)
        P = P[f]
        if len(P) == 0:
            continue
        v = inst.phi(P)
        feas_profiles.append(P); vals.append(v)
        k = int(np.argmin(v))
        if v[k] < best_v:
            best_v, best_p = float(v[k]), P[k].copy()
    P = np.concatenate(feas_profiles); V = np.concatenate(vals)
    return {"opt_phi": best_v, "opt_profile": best_p, "profiles": P, "phi": V,
            "n_feasible": int(len(P)), "seconds": time.perf_counter() - t0}


def is_unilateral_stable(inst: RiskInstance, p: np.ndarray, eps=1e-9) -> bool:
    cur = float(inst.phi(p)[0])
    for i in range(inst.N):
        c = unilateral_candidates(inst, p, i)
        if len(c):
            c = c[inst.feasible(c)]
            if len(c) and inst.phi(c).min() < cur - eps:
                return False
    return True


def is_exchange_stable(inst: RiskInstance, p: np.ndarray, eps=1e-9, policy="RM") -> bool:
    if not is_unilateral_stable(inst, p, eps):
        return False
    r = RunResult(p, 0.0)
    return best_exchange(inst, p, float(inst.phi(p)[0]), eps, r, policy) is None


def run_milp(inst: RiskInstance, time_limit: float = 60.0) -> RunResult:
    """B08: centralised constrained optimisation, exact MILP (HiGHS) of min Phi over the feasible set.
    Quadratic congestion terms x_ik x_jk are linearised with y_ijk >= x_ik + x_jk - 1, y >= 0 (exact for
    binaries because all quadratic coefficients are non-negative and the objective is minimised)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    t0 = time.perf_counter()
    N, K, R = inst.N, inst.K, inst.d.shape[1]
    nx = N * (K + 1)
    pairs = [(i, j, k) for k in range(K) for i in range(N) for j in range(i + 1, N)]
    ny = len(pairs)
    X = lambda i, s: i * (K + 1) + s                      # noqa: E731
    c = np.zeros(nx + ny)
    dc = inst.d[:, 0]
    q_diag = lambda i, k: (inst.m[k] * inst.w[i] * dc[i] * dc[i]                       # noqa: E731
                           + inst.eta * np.sum(OMEGA * inst.d[i] ** 2 / inst.C[k] ** 2))
    for i in range(N):
        for s in range(K + 1):
            c[X(i, s)] = inst.lin[i, s] + (q_diag(i, s - 1) if s > 0 else 0.0)
    for n, (i, j, k) in enumerate(pairs):
        c[nx + n] = (inst.m[k] * (inst.w[i] + inst.w[j]) * dc[i] * dc[j]
                     + 2 * inst.eta * np.sum(OMEGA * inst.d[i] * inst.d[j] / inst.C[k] ** 2))
    rows, lb, ub = [], [], []
    A = lil_matrix((N + 2 * K * R + ny, nx + ny))
    r = 0
    for i in range(N):                                    # one strategy each
        for s in range(K + 1):
            A[r, X(i, s)] = 1
        lb.append(1); ub.append(1); r += 1
    for k in range(K):
        for rr in range(R):
            for i in range(N):
                A[r, X(i, k + 1)] = inst.d[i, rr]
            lb.append(-np.inf); ub.append(inst.C[k, rr]); r += 1
            for i in range(N):
                if not inst.eligible[i]:
                    A[r, X(i, k + 1)] = inst.d[i, rr]
            lb.append(-np.inf); ub.append(inst.C[k, rr] - inst.Hd[k, rr]); r += 1
    for n, (i, j, k) in enumerate(pairs):                 # y - x_ik - x_jk >= -1
        A[r, nx + n] = 1; A[r, X(i, k + 1)] = -1; A[r, X(j, k + 1)] = -1
        lb.append(-1); ub.append(np.inf); r += 1
    ubx = np.ones(nx + ny)
    for i in range(N):
        for s in range(K + 1):
            if not inst.adm[i, s]:
                ubx[X(i, s)] = 0
    integrality = np.r_[np.ones(nx), np.zeros(ny)]
    sol = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integrality,
               bounds=Bounds(np.zeros(nx + ny), ubx), options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
    if sol.x is None:
        raise RuntimeError(f"MILP failed: {sol.message}")
    p = np.array([int(np.argmax(sol.x[X(i, 0):X(i, 0) + K + 1])) for i in range(N)])
    out = RunResult(p, float(inst.phi(p)[0]), seconds=time.perf_counter() - t0)
    out.rejected_exchanges = {"milp_status": int(sol.status), "milp_message": str(sol.message)}
    return out


# ---------------------------------------------------------------------------- metrics
def swappable_inversions(inst: RiskInstance, p: np.ndarray, margin: float = 0.1) -> int:
    """Pairs (i, j) with pi_i > pi_j + margin, Lt_i > Lt_j, and the location swap feasible + admissible
    and lowering Lt_i: a critical agent served worse than a less critical one that it could swap with."""
    Lt = inst.norm_latency(p)[0]
    n = 0
    for i in range(inst.N):
        for j in range(inst.N):
            if i == j or not (inst.pi[i] > inst.pi[j] + margin) or not (Lt[i] > Lt[j] + 1e-9) or p[i] == p[j]:
                continue
            q = p.copy(); q[i], q[j] = p[j], p[i]
            if inst.feasible(q)[0] and inst.norm_latency(q)[0, i] < Lt[i] - 1e-9:
                n += 1
    return n


def metrics(inst: RiskInstance, p: np.ndarray, opt_phi: float | None = None) -> dict:
    Lt = inst.norm_latency(p)[0]
    crit = inst.pi >= np.quantile(inst.pi, 0.75)
    out = {"phi": float(inst.phi(p)[0]), "feasible": bool(inst.feasible(p)[0]),
           "risk_weighted_latency": float((inst.pi * Lt).sum()),
           "critical_mean_Lt": float(Lt[crit].mean()), "max_Lt": float(Lt.max()),
           "deadline_violations": int((Lt > 1 + 1e-9).sum()),
           "energy": float(inst.E[np.arange(inst.N), p].sum()),
           "migrations": int((p != inst.ref).sum()), "remote_share": float((p > 0).mean()),
           "swappable_inversions": swappable_inversions(inst, p)}
    if opt_phi is not None:
        out["gap"] = float(out["phi"] / opt_phi - 1.0)
    return out


def with_headroom(inst: RiskInstance, Hd: np.ndarray, eligible: np.ndarray) -> RiskInstance:
    """Copy of the instance with R3 headroom (re-derives cached terms)."""
    fields = {f: getattr(inst, f) for f in inst.__dataclass_fields__}
    fields.update(Hd=Hd, eligible=eligible)
    return RiskInstance(**fields)


__all__ = ["RiskInstance", "RunResult", "run_r1", "run_b01", "run_greedy", "run_exhaustive", "run_milp",
           "is_unilateral_stable", "is_exchange_stable", "metrics", "swappable_inversions",
           "exchange_ir_diagnostics", "with_headroom", "replace"]
