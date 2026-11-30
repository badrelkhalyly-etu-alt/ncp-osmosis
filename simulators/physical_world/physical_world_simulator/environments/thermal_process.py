"""Environment D - jacketed industrial thermal process (energy balances).

m c_p dT/dt     = Q_h - UA (T - T_j) - h_a (T - T_a) + Q_d(t)
m_j c_j dT_j/dt = u_c * mdot_c c_w (T_cin - T_j) + UA (T - T_j)
tau_q dQ_h/dt   = u_h Q_max - Q_h
"""
import numpy as np

from ..core import PhysicalEnvironment, Threshold


class ThermalProcess(PhysicalEnvironment):
    state_names = ("T", "T_j", "Q_h")
    state_units = ("K", "K", "W")
    input_names = ("u_h", "u_c")
    disturbance_names = ("Q_d", "T_a", "T_cin")
    monitored = "T"

    def default_params(self):
        return dict(m_cp=200.0 * 4180.0, mj_cj=50.0 * 4180.0, UA=2000.0, h_a=50.0, mdot_c=1.0,
                    c_w=4180.0, Q_max=50.0e3, tau_q=30.0, T_a0=298.15, T_cin0=288.15,
                    T_max=368.15, T_min=278.15)

    def default_state(self):
        return dict(T=323.15, T_j=310.15, Q_h=0.0)

    def default_disturbance(self, t):
        return {"Q_d": 0.0, "T_a": self.p["T_a0"], "T_cin": self.p["T_cin0"]}

    def rhs(self, t, x, u, d, p):
        T, Tj, Qh = x
        dT = (Qh - p["UA"] * (T - Tj) - p["h_a"] * (T - d["T_a"]) + d["Q_d"]) / p["m_cp"]
        dTj = (u["u_c"] * p["mdot_c"] * p["c_w"] * (d["T_cin"] - Tj) + p["UA"] * (T - Tj)) / p["mj_cj"]
        dQ = (u["u_h"] * p["Q_max"] - Qh) / p["tau_q"]
        return np.array([dT, dTj, dQ])

    def thresholds(self):
        return [Threshold("T", high=self.p["T_max"], low=self.p["T_min"], description="thermal emergency")]

    def steady_state(self, u_h, u_c, Q_d=0.0):
        p = self.p
        Qh = u_h * p["Q_max"]
        G = u_c * p["mdot_c"] * p["c_w"]
        # linear 2x2: [UA+h_a, -UA; -UA, UA+G] [T;Tj] = [Qh + h_a T_a + Q_d; G T_cin]
        M = np.array([[p["UA"] + p["h_a"], -p["UA"]], [-p["UA"], p["UA"] + G]])
        rhs = np.array([Qh + p["h_a"] * p["T_a0"] + Q_d, G * p["T_cin0"]])
        T, Tj = np.linalg.solve(M, rhs)
        return T, Tj, Qh
