"""Environment A - intelligent water tank (Torricelli outflow, leakage, pump/valve lag).

A dh/dt = q_max*eta_p*p - v*Cd*a_o*sqrt(2 g h) - c_leak*sqrt(2 g h) + q_d(t)
tau_p dp/dt = u_pump - p ;  tau_v dv/dt = u_valve - v
Overflow: above h_tank the excess spills (modelled as a stiff spill term).
"""
import numpy as np

from ..core import PhysicalEnvironment, Threshold

G = 9.80665


class WaterTank(PhysicalEnvironment):
    state_names = ("h", "pump", "valve")
    state_units = ("m", "1", "1")
    input_names = ("u_pump", "u_valve")
    disturbance_names = ("q_d",)
    monitored = "h"

    def default_params(self):
        return dict(A=0.5, h_tank=2.0, q_max=0.010, eta_p=1.0, Cd=0.6, a_o=1.963e-3,
                    c_leak=0.0, tau_p=2.0, tau_v=1.0, k_spill=0.05,
                    h_crit_high=1.90, h_crit_low=0.05)

    def default_state(self):
        return dict(h=1.0, pump=0.5, valve=0.5)

    def default_disturbance(self, t):
        return {"q_d": 0.0}

    def rhs(self, t, x, u, d, p):
        h, pump, valve = x
        hp = max(h, 0.0)
        s = np.sqrt(2 * G * hp)
        q_in = p["q_max"] * p["eta_p"] * pump
        q_out = valve * p["Cd"] * p["a_o"] * s
        q_leak = p["c_leak"] * s
        q_spill = p["k_spill"] * max(h - p["h_tank"], 0.0)
        dh = (q_in - q_out - q_leak - q_spill + d["q_d"]) / p["A"]
        if h <= 0.0 and dh < 0.0:
            dh = 0.0
        return np.array([dh, (u["u_pump"] - pump) / p["tau_p"], (u["u_valve"] - valve) / p["tau_v"]])

    def project(self, x):
        x = x.copy()
        x[0] = max(x[0], 0.0)
        x[1:] = np.clip(x[1:], 0.0, 1.0)
        return x

    def thresholds(self):
        return [Threshold("h", high=self.p["h_crit_high"], low=self.p["h_crit_low"],
                          description="overflow (high) / pump dry-run (low)")]

    # analytic special case used by validation: valve fixed, pump fixed, no leak, no spill
    @staticmethod
    def analytic_drain(h0, t, A, Cd, a_o, valve):
        """q_in = 0: sqrt(h(t)) = sqrt(h0) - k t / 2,  k = valve*Cd*a_o*sqrt(2g)/A."""
        k = valve * Cd * a_o * np.sqrt(2 * G) / A
        r = np.sqrt(h0) - 0.5 * k * t
        return np.maximum(r, 0.0) ** 2
