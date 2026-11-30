"""Water-tank controllers for local-versus-remote control evaluation: EKF (augmented inflow disturbance) and LTV-MPC (condensed bounded LS).

The MPC model uses NOMINAL parameters (WaterTank defaults) and only measured level + applied inputs.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import lsq_linear

G = 9.80665
NOM = dict(A=0.5, q_max=0.010, eta_p=1.0, Cd=0.6, a_o=1.963e-3, tau_p=2.0, tau_v=1.0)
# Split-range actuation (amendment 1): v in [-1, 1]; v >= 0 drives the pump (valve at 0.5),
# v < 0 stops the pump and opens the valve from 0.5 to 1.0.


def split(v):
    return max(v, 0.0), 0.5 + 0.5 * max(-v, 0.0)


def unsplit(u_pump, u_valve):
    return u_pump if u_pump > 0 else -(u_valve - 0.5) / 0.5


def f_cont(x, u, p=NOM):
    h, pump, valve, qd = x
    up, uv = split(u)
    hp = max(h, 1e-6)
    dh = (p["q_max"] * p["eta_p"] * pump - valve * p["Cd"] * p["a_o"] * np.sqrt(2 * G * hp) + qd) / p["A"]
    return np.array([dh, (up - pump) / p["tau_p"], (uv - valve) / p["tau_v"], 0.0])


def step(x, u, dt, n_sub=4):
    for _ in range(n_sub):
        x = x + dt / n_sub * f_cont(x, u)
        x[0] = max(x[0], 0.0); x[1:3] = np.clip(x[1:3], 0.0, 1.0)
    return x


def _jc(x, u, p=NOM):
    """Analytic continuous-time Jacobians of f_cont (one-sided derivative of the split at v = 0)."""
    h, pump, valve, qd = x
    hp = max(h, 1e-6)
    s = np.sqrt(2 * G * hp)
    A = np.zeros((4, 4))
    A[0, 0] = -valve * p["Cd"] * p["a_o"] * G / s / p["A"] if h > 1e-6 else 0.0
    A[0, 1] = p["q_max"] * p["eta_p"] / p["A"]
    A[0, 2] = -p["Cd"] * p["a_o"] * s / p["A"]
    A[0, 3] = 1.0 / p["A"]
    A[1, 1] = -1.0 / p["tau_p"]
    A[2, 2] = -1.0 / p["tau_v"]
    B = np.zeros(4)
    if u >= 0:
        B[1] = 1.0 / p["tau_p"]
    else:
        B[2] = -0.5 / p["tau_v"]
    return A, B


def jac(x, u, dt, n_sub=4):
    """Discrete step and its Jacobians (product of the Euler-substep Jacobians)."""
    d = dt / n_sub
    Ad, Bd = np.eye(4), np.zeros(4)
    x = x.copy()
    for _ in range(n_sub):
        A, B = _jc(x, u)
        J = np.eye(4) + d * A
        Ad = J @ Ad
        Bd = J @ Bd + d * B
        x = x + d * f_cont(x, u)
        x[0] = max(x[0], 0.0); x[1:3] = np.clip(x[1:3], 0.0, 1.0)
    return x, Ad, Bd


class TankEKF:
    def __init__(self, h0=1.0, r_meas=0.005 ** 2, q=(1e-7, 1e-4, 1e-4, 4e-9)):
        self.x = np.array([h0, 0.5, 0.5, 0.0])
        self.P = np.diag([0.01, 0.1, 0.1, 1e-6])
        self.Q, self.R = np.diag(q), r_meas
        self.t = None

    def predict(self, u, dt):
        if dt <= 0:
            return
        n = max(1, int(round(dt)))
        for _ in range(n):
            f0, A, _ = jac(self.x, u, dt / n)
            self.x = f0
            self.P = A @ self.P @ A.T + self.Q * (dt / n)

    def update(self, y):
        if y is None or not np.isfinite(y):
            return
        H = np.array([1.0, 0.0, 0.0, 0.0])
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * (y - self.x[0])
        self.P = (np.eye(4) - np.outer(K, H)) @ self.P
        self.x[3] = float(np.clip(self.x[3], -0.02, 0.02))


class TankMPC:
    """min sum q (h_k - r_k)^2 + rho (du_k)^2 + w (h_k - h_soft)_+^2, u in [0,1] (move blocking)."""

    def __init__(self, N=60, block=5, q=1.0, rho=0.05, w_soft=200.0, h_soft=1.75, dt=1.0, iters=2):
        self.N, self.block, self.q, self.rho, self.w, self.h_soft, self.dt, self.iters = N, block, q, rho, w_soft, h_soft, dt, iters
        nb = int(np.ceil(N / block))
        self.M = np.zeros((N, nb))
        for k in range(N):
            self.M[k, min(k // block, nb - 1)] = 1.0
        self.U = np.full(N, 0.3)

    def solve(self, x0, u_prev, r):
        t0 = time.perf_counter()
        N, dt = self.N, self.dt
        U = np.r_[self.U[1:], self.U[-1]]
        r = np.asarray(r, float)[:N]
        for it in range(self.iters):
            xs, As, Bs = [x0.copy()], [], []
            for k in range(N):
                f0, A, B = jac(xs[-1], U[k], dt)
                As.append(A); Bs.append(B); xs.append(f0)
            hbar = np.array([x[0] for x in xs[1:]])
            S = np.zeros((N, N))                       # dh_k / du_j (k index = step k+1)
            for j in range(N):
                v = Bs[j].copy()
                for k in range(j, N):
                    if k > j:
                        v = As[k] @ v
                    S[k, j] = v[0]
            SM = S @ self.M
            rows, rhs = [np.sqrt(self.q) * SM], [np.sqrt(self.q) * (r - hbar + S @ U)]
            D = np.eye(N) - np.eye(N, k=-1)
            rows.append(np.sqrt(self.rho) * D @ self.M)
            d0 = np.zeros(N); d0[0] = u_prev
            rhs.append(np.sqrt(self.rho) * d0)
            viol = hbar > self.h_soft - 0.02
            if it > 0 and viol.any():
                rows.append(np.sqrt(self.w) * SM[viol])
                rhs.append(np.sqrt(self.w) * (self.h_soft - hbar[viol] + (S @ U)[viol]))
            res = lsq_linear(np.vstack(rows), np.concatenate(rhs), bounds=(-1.0, 1.0), method="bvls")
            U = self.M @ res.x
        self.U = U
        h_pred = hbar + S @ (U - U)                    # = hbar of last linearisation
        xs = [x0.copy()]
        for k in range(N):
            xs.append(step(xs[-1].copy(), U[k], dt))
        self.last_solve_s = time.perf_counter() - t0
        return U.copy(), np.array([x[0] for x in xs[1:]])


def setpoint(t):
    for t_end, v in ((300, 1.0), (700, 1.5), (1100, 0.7), (1500, 1.6), (1e18, 1.0)):
        if t < t_end:
            return v
    return 1.0
