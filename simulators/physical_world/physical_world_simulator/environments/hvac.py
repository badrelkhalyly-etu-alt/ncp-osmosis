"""Environment C - HVAC zone: 2R2C envelope + humidity-ratio balance + HVAC lag & degradation.

C_in dT_in/dt  = (T_wall-T_in)/R_iw + (T_out-T_in)/R_win + P + Q_occ + Q_sol
C_w  dT_wall/dt = (T_out-T_wall)/R_wo + (T_in-T_wall)/R_iw
rho V dW/dt    = m_gen + m_inf (W_out - W) - k_dh * max(-P, 0) * max(W - W_coil, 0)
(latent removal stops once the coil apparatus dew point W_coil is reached)
tau_h dP/dt    = COP(t) * P_el_max * (u_heat - u_cool) - P,   COP(t) = COP0 * (1 - deg * t)
Inputs u_heat, u_cool in [0,1]; positive P heats.
"""
import numpy as np

from ..core import PhysicalEnvironment, Threshold

DAY = 86400.0


class HVACZone(PhysicalEnvironment):
    state_names = ("T_in", "T_wall", "W", "P")
    state_units = ("K", "K", "kg/kg", "W")
    input_names = ("u_heat", "u_cool")
    disturbance_names = ("T_out", "n_occ", "Q_sol", "W_out")
    monitored = "T_in"

    def default_params(self):
        return dict(C_in=2.0e6, C_w=2.0e7, R_iw=2.0e-3, R_wo=4.0e-3, R_win=1.0e-2,
                    rho=1.2, V=300.0, ach=0.5, P_el_max=5.0e3, COP0=3.0, deg=0.0, tau_h=120.0,
                    q_occ=100.0, m_occ=1.5e-5, k_dh=2.2e-5, W_coil=0.008,
                    T_out_mean=303.15, T_out_amp=5.0, W_out0=0.012, Q_sol_peak=2.0e3,
                    T_crit_high=303.15, T_crit_low=288.15, W_crit_high=0.016)

    def default_state(self):
        return dict(T_in=297.15, T_wall=299.15, W=0.010, P=0.0)

    def default_disturbance(self, t):
        p = self.p
        phase = 2 * np.pi * (t / DAY - 0.625)   # outdoor peak ~15:00
        hour = (t / 3600.0) % 24
        occ = 10.0 if 8 <= hour < 18 else 0.0
        sol = p["Q_sol_peak"] * max(np.sin(np.pi * (hour - 6) / 12), 0.0) if 6 <= hour <= 18 else 0.0
        return {"T_out": p["T_out_mean"] + p["T_out_amp"] * np.cos(phase), "n_occ": occ,
                "Q_sol": sol, "W_out": p["W_out0"]}

    def rhs(self, t, x, u, d, p):
        Ti, Tw, W, P = x
        m_inf = p["rho"] * p["V"] * p["ach"] / 3600.0
        dTi = ((Tw - Ti) / p["R_iw"] + (d["T_out"] - Ti) / p["R_win"] + P
               + d["n_occ"] * p["q_occ"] + d["Q_sol"]) / p["C_in"]
        dTw = ((d["T_out"] - Tw) / p["R_wo"] + (Ti - Tw) / p["R_iw"]) / p["C_w"]
        dW = (d["n_occ"] * p["m_occ"] + m_inf * (d["W_out"] - W) - p["k_dh"] * max(-P, 0.0) * max(W - p["W_coil"], 0.0)) / (p["rho"] * p["V"])
        cop = p["COP0"] * max(1.0 - p["deg"] * t, 0.1)
        dP = (cop * p["P_el_max"] * (u["u_heat"] - u["u_cool"]) - P) / p["tau_h"]
        return np.array([dTi, dTw, dW, dP])

    def project(self, x):
        x = x.copy()
        x[2] = max(x[2], 0.0)
        return x

    def thresholds(self):
        return [Threshold("T_in", high=self.p["T_crit_high"], low=self.p["T_crit_low"],
                          description="critical zone temperature band"),
                Threshold("W", high=self.p["W_crit_high"], description="condensation risk")]

    def electrical_power(self, u):
        return self.p["P_el_max"] * (u.get("u_heat", 0.0) + u.get("u_cool", 0.0))
