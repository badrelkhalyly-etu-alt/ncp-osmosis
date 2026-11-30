"""HVAC controllers for local-versus-remote control evaluation: linear 2R2C model (nominal parameters), Kalman filter with an additive heat
disturbance state, and economic MPC (LP, HiGHS). Humidity is not modelled by the MPC (monitored only)."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

NOM = dict(C_in=2.0e6, C_w=2.0e7, R_iw=2.0e-3, R_wo=4.0e-3, R_win=1.0e-2, P_el_max=5.0e3, COP0=3.0, tau_h=120.0,
           q_occ=100.0, T_out_mean=303.15, T_out_amp=5.0, Q_sol_peak=2.0e3)
DAY = 86400.0


def cont_matrices(p=NOM):
    A = np.array([[-(1 / p["R_iw"] + 1 / p["R_win"]) / p["C_in"], 1 / (p["R_iw"] * p["C_in"]), 1 / p["C_in"], 1 / p["C_in"]],
                  [1 / (p["R_iw"] * p["C_w"]), -(1 / p["R_wo"] + 1 / p["R_iw"]) / p["C_w"], 0.0, 0.0],
                  [0.0, 0.0, -1 / p["tau_h"], 0.0],
                  [0.0, 0.0, 0.0, 0.0]])                         # x = [T_in, T_wall, P, b]  (b: unmodelled heat, W)
    B = np.array([[0.0], [0.0], [p["COP0"] * p["P_el_max"] / p["tau_h"]], [0.0]])   # v = u_heat - u_cool
    E = np.array([[1 / (p["R_win"] * p["C_in"]), 1 / p["C_in"]],
                  [1 / (p["R_wo"] * p["C_w"]), 0.0], [0.0, 0.0], [0.0, 0.0]])        # w = [T_out, Q_int]
    return A, B, E


@lru_cache(maxsize=64)
def disc(dt: float):
    A, B, E = cont_matrices()
    n = 4
    M = np.zeros((n + 3, n + 3))
    M[:n, :n], M[:n, n:n + 1], M[:n, n + 1:] = A, B, E
    Md = expm(M * dt)
    return Md[:n, :n], Md[:n, n:n + 1], Md[:n, n + 1:]


def nominal_disturbance(t):
    hour = (t / 3600.0) % 24
    phase = 2 * np.pi * (t / DAY - 0.625)
    occ = 10.0 if 8 <= hour < 18 else 0.0
    sol = NOM["Q_sol_peak"] * max(np.sin(np.pi * (hour - 6) / 12), 0.0) if 6 <= hour <= 18 else 0.0
    return NOM["T_out_mean"] + NOM["T_out_amp"] * np.cos(phase), occ * NOM["q_occ"] + sol


def comfort_band(t):
    hour = (t / 3600.0) % 24
    return (296.15, 298.15) if 8 <= hour < 18 else (294.15, 300.15)


class HVACKF:
    def __init__(self, T0=297.15, r_meas=0.1 ** 2):
        self.x = np.array([T0, T0 + 2.0, 0.0, 0.0])
        self.P = np.diag([0.5, 4.0, 1e6, 1e6])
        self.Qc = np.diag([1e-6, 1e-6, 1e2, 4.0])               # per second
        self.R = r_meas

    def predict(self, v, w, dt):
        if dt <= 0:
            return
        Ad, Bd, Ed = disc(float(round(dt, 3)))
        self.x = Ad @ self.x + (Bd[:, 0] * v) + Ed @ np.asarray(w, float)
        self.P = Ad @ self.P @ Ad.T + self.Qc * dt

    def update(self, y):
        if y is None or not np.isfinite(y):
            return
        H = np.array([1.0, 0, 0, 0])
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.x = self.x + K * (y - self.x[0])
        self.P = (np.eye(4) - np.outer(K, H)) @ self.P


class HVACMPC:
    """Economic MPC: min energy [kWh] + rho * comfort slack [K*h]  s.t. linear dynamics, u_heat, u_cool in [0,1]."""

    def __init__(self, N=144, dt=300.0, rho_kwh_per_Kh=10.0):
        self.N, self.dt = N, dt
        self.ce = NOM["P_el_max"] * dt / 3.6e6
        self.rs = rho_kwh_per_Kh * dt / 3600.0
        Ad, Bd, Ed = disc(dt)
        self.Ad, self.Bd, self.Ed = Ad, Bd, Ed
        Np = N
        self.G = np.zeros((Np, Np))                               # T_in,k+1 response to v_j
        pw = [np.eye(4)]
        for _ in range(Np):
            pw.append(Ad @ pw[-1])
        self.pw = pw
        for k in range(Np):
            for j in range(k + 1):
                self.G[k, j] = (pw[k - j] @ Bd)[0, 0]

    def solve(self, x0, t0, forecast):
        """forecast(t) -> (T_out, Q_int). Returns (u_heat, u_cool, T_pred) arrays of length N."""
        tic = time.perf_counter()
        N = self.N
        W = np.array([forecast(t0 + k * self.dt) for k in range(N)])
        f = np.zeros(N)
        x = x0.copy()
        for k in range(N):
            x = self.Ad @ x + self.Ed @ W[k]
            f[k] = x[0]
        lo = np.array([comfort_band(t0 + (k + 1) * self.dt)[0] for k in range(N)])
        hi = np.array([comfort_band(t0 + (k + 1) * self.dt)[1] for k in range(N)])
        # variables [uh (N), uc (N), s (N)]
        c = np.r_[np.full(N, self.ce), np.full(N, self.ce), np.full(N, self.rs)]
        I = np.eye(N)
        A_ub = np.block([[self.G, -self.G, -I], [-self.G, self.G, -I]])
        b_ub = np.r_[hi - f, f - lo]
        bounds = [(0, 1)] * (2 * N) + [(0, None)] * N
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        uh, uc = res.x[:N], res.x[N:2 * N]
        T_pred = f + self.G @ (uh - uc)
        self.last_solve_s = time.perf_counter() - tic
        return uh, uc, T_pred
