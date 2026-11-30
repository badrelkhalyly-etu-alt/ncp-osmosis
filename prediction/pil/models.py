"""Batched differentiable physics models (torch) used by ALL physics-based predictors
(P05-P10) and by the oracle P11. They are re-implementations of the World-A equations and
are cross-checked against the NumPy ground-truth rhs in tests/test_pil_models.py.

DC motor: singularly-perturbed REDUCED model (electrical/mechanical states quasi-steady,
time constants 2 ms / 40 ms << 1 s logging period); dynamic state = T_w only. This is a
documented model mismatch w.r.t. the full ground-truth model, identical for all predictors.

Parameters are a dict of tensors broadcastable to the batch: nominal values times
exp(log-multiplier) for the calibrated/learned variants.
"""
from __future__ import annotations

import math

import torch

G = 9.80665


def _relu(x):
    return torch.clamp(x, min=0.0)


class PhysModel:
    system: str
    dyn: tuple[str, ...]          # dynamic model states
    observed: tuple[str, ...]
    inputs: tuple[str, ...]
    scale: dict                   # normalisation scale per dynamic state / observed var
    offset: dict

    def f(self, x, u, d, p):      # x: (B, n_dyn) -> dx/dt (B, n_dyn)
        raise NotImplementedError

    def outputs(self, x, u, d, p):  # -> dict name -> (B,) for observed vars and all dataset states
        raise NotImplementedError

    def d_nom(self, t, p):        # nominal (known) disturbance profile, t: (B,)
        raise NotImplementedError

    def project(self, x):
        return x

    def rk4(self, x, u, t, h, p, n_sub=1, d_fn=None):
        d_fn = d_fn or self.d_nom
        hs = h / n_sub
        for _ in range(n_sub):
            d1 = d_fn(t, p); k1 = self.f(x, u, d1, p)
            dm = d_fn(t + hs / 2, p)
            k2 = self.f(x + hs / 2 * k1, u, dm, p)
            k3 = self.f(x + hs / 2 * k2, u, dm, p)
            d4 = d_fn(t + hs, p); k4 = self.f(x + hs * k3, u, d4, p)
            x = self.project(x + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            t = t + hs
        return x


class TankModel(PhysModel):
    system = "water_tank"
    dyn = ("h", "pump", "valve")
    observed = ("h",)
    inputs = ("u_pump", "u_valve")
    scale = {"h": 0.5, "pump": 0.5, "valve": 0.5}
    offset = {"h": 1.0, "pump": 0.5, "valve": 0.5}
    n_sub = 4

    def f(self, x, u, d, p):
        h, pump, valve = x[:, 0], x[:, 1], x[:, 2]
        s = torch.sqrt(2 * G * _relu(h) + 1e-9)
        q = p["q_max"] * p["eta_p"] * pump - valve * p["Cd"] * p["a_o"] * s - p["c_leak"] * s \
            - p["k_spill"] * _relu(h - p["h_tank"]) + d["q_d"]
        return torch.stack([q / p["A"], (u[:, 0] - pump) / p["tau_p"], (u[:, 1] - valve) / p["tau_v"]], 1)

    def project(self, x):
        return torch.stack([_relu(x[:, 0]), x[:, 1].clamp(0, 1), x[:, 2].clamp(0, 1)], 1)

    def outputs(self, x, u, d, p):
        return {"h": x[:, 0], "pump": x[:, 1], "valve": x[:, 2]}

    def d_nom(self, t, p):
        return {"q_d": torch.zeros_like(t)}


class MotorReducedModel(PhysModel):
    system = "dc_motor"
    dyn = ("T_w",)
    observed = ("i", "w", "T_w")
    inputs = ("u_v",)
    scale = {"T_w": 30.0, "i": 4.0, "w": 150.0}
    offset = {"T_w": 330.0, "i": 3.0, "w": 300.0}
    n_sub = 1

    def quasi_steady(self, T, u, d, p):
        R = p["R0"] * (1 + p["alpha_cu"] * (T - p["T0"]))
        V = u[:, 0] * p["V_max"]
        load = p["tau_c"] + d["tau_L"]
        det = R * p["b"] + p["Ke"] * p["Kt"]
        w = (p["Kt"] * V - R * load) / det
        i = (p["b"] * V + p["Ke"] * load) / det
        stall = w < 0
        w = torch.where(stall, torch.zeros_like(w), w)
        i = torch.where(stall, V / R, i)
        return i, w, R

    def f(self, x, u, d, p):
        T = x[:, 0]
        i, w, R = self.quasi_steady(T, u, d, p)
        return ((R * i * i - (T - d["T_amb"]) / p["Rth"]) / p["Cth"]).unsqueeze(1)

    def outputs(self, x, u, d, p):
        i, w, _ = self.quasi_steady(x[:, 0], u, d, p)
        return {"i": i, "w": w, "T_w": x[:, 0]}

    def d_nom(self, t, p):
        return {"tau_L": torch.full_like(t, 0.10), "T_amb": torch.full_like(t, 298.15)}


class HVACModel(PhysModel):
    system = "hvac"
    dyn = ("T_in", "T_wall", "W", "P")
    observed = ("T_in", "W")
    inputs = ("u_heat", "u_cool")
    scale = {"T_in": 3.0, "T_wall": 3.0, "W": 0.002, "P": 5000.0}
    offset = {"T_in": 297.0, "T_wall": 298.0, "W": 0.010, "P": -3000.0}
    n_sub = 5

    def f(self, x, u, d, p):
        Ti, Tw, W, P = x.unbind(1)
        m_inf = p["rho"] * p["V"] * p["ach"] / 3600.0
        dTi = ((Tw - Ti) / p["R_iw"] + (d["T_out"] - Ti) / p["R_win"] + P + d["n_occ"] * p["q_occ"] + d["Q_sol"]) / p["C_in"]
        dTw = ((d["T_out"] - Tw) / p["R_wo"] + (Ti - Tw) / p["R_iw"]) / p["C_w"]
        dW = (d["n_occ"] * p["m_occ"] + m_inf * (d["W_out"] - W) - p["k_dh"] * _relu(-P) * _relu(W - p["W_coil"])) / (p["rho"] * p["V"])
        dP = (p["COP0"] * p["P_el_max"] * (u[:, 0] - u[:, 1]) - P) / p["tau_h"]
        return torch.stack([dTi, dTw, dW, dP], 1)

    def project(self, x):
        return torch.cat([x[:, :2], _relu(x[:, 2:3]), x[:, 3:]], 1)

    def outputs(self, x, u, d, p):
        return dict(zip(self.dyn, x.unbind(1)))

    def d_nom(self, t, p):
        phase = 2 * math.pi * (t / 86400.0 - 0.625)
        hour = torch.remainder(t / 3600.0, 24.0)
        occ = torch.where((hour >= 8) & (hour < 18), torch.full_like(t, 10.0), torch.zeros_like(t))
        sol = torch.where((hour >= 6) & (hour <= 18), p["Q_sol_peak"] * _relu(torch.sin(math.pi * (hour - 6) / 12)),
                          torch.zeros_like(t))
        return {"T_out": p["T_out_mean"] + p["T_out_amp"] * torch.cos(phase), "n_occ": occ, "Q_sol": sol,
                "W_out": torch.full_like(t, 0.012)}


class ProcessModel(PhysModel):
    system = "thermal_process"
    dyn = ("T", "T_j", "Q_h")
    observed = ("T", "T_j")
    inputs = ("u_h", "u_c")
    scale = {"T": 15.0, "T_j": 15.0, "Q_h": 2.0e4}
    offset = {"T": 335.0, "T_j": 320.0, "Q_h": 2.0e4}
    n_sub = 2

    def f(self, x, u, d, p):
        T, Tj, Qh = x.unbind(1)
        dT = (Qh - p["UA"] * (T - Tj) - p["h_a"] * (T - d["T_a"]) + d["Q_d"]) / p["m_cp"]
        dTj = (u[:, 1] * p["mdot_c"] * p["c_w"] * (d["T_cin"] - Tj) + p["UA"] * (T - Tj)) / p["mj_cj"]
        dQ = (u[:, 0] * p["Q_max"] - Qh) / p["tau_q"]
        return torch.stack([dT, dTj, dQ], 1)

    def outputs(self, x, u, d, p):
        return dict(zip(self.dyn, x.unbind(1)))

    def d_nom(self, t, p):
        return {"Q_d": torch.zeros_like(t), "T_a": torch.full_like(t, 298.15), "T_cin": torch.full_like(t, 288.15)}


MODELS = {m.system: m for m in (TankModel(), MotorReducedModel(), HVACModel(), ProcessModel())}


def param_tensors(p_nominal: dict, log_mult: dict | None = None, batch_values: dict | None = None):
    """Nominal params as float64 tensors; optional learnable log-multipliers; optional per-batch
    true values (oracle only)."""
    out = {k: torch.as_tensor(float(v), dtype=torch.float64) for k, v in p_nominal.items()
           if isinstance(v, (int, float))}
    if log_mult:
        for k, lm in log_mult.items():
            out[k] = out[k] * torch.exp(lm)
            if k == "Ke" and "Kt" in out:
                out["Kt"] = out["Ke"]
    if batch_values:
        for k, v in batch_values.items():
            out[k] = torch.as_tensor(v, dtype=torch.float64)
            if k == "Ke":
                out["Kt"] = out["Ke"]
    return out
