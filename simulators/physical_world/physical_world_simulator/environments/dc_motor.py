"""Environment B - permanent-magnet DC motor with winding thermal model.

L di/dt   = V - R(T) i - Ke w
J dw/dt   = Kt i - b w - tau_c tanh(w/w_s) - tau_L(t)
Cth dT/dt = R(T) i^2 - (T - T_amb)/Rth,     R(T) = R0 (1 + alpha_cu (T - T0))
V = u_v * V_max (driver modelled as ideal within a control period).
"""
import numpy as np

from ..core import PhysicalEnvironment, Threshold


class DCMotor(PhysicalEnvironment):
    state_names = ("i", "w", "T_w")
    state_units = ("A", "rad/s", "K")
    input_names = ("u_v",)
    disturbance_names = ("tau_L", "T_amb")
    monitored = "T_w"

    def default_params(self):
        return dict(V_max=24.0, R0=1.0, alpha_cu=0.00393, T0=293.15, L=2.0e-3, Ke=0.05, Kt=0.05,
                    J=1.0e-4, b=1.0e-5, tau_c=2.0e-3, w_s=1.0, Cth=50.0, Rth=2.0,
                    tau_L0=0.10, T_amb0=298.15, T_w_max=393.15, i_max=15.0)

    def default_state(self):
        return dict(i=0.0, w=0.0, T_w=298.15)

    def default_disturbance(self, t):
        return {"tau_L": self.p["tau_L0"], "T_amb": self.p["T_amb0"]}

    def rhs(self, t, x, u, d, p):
        i, w, T = x
        R = p["R0"] * (1 + p["alpha_cu"] * (T - p["T0"]))
        V = u["u_v"] * p["V_max"]
        di = (V - R * i - p["Ke"] * w) / p["L"]
        # passive (dissipative) load and Coulomb friction oppose motion; smoothed sign(w)
        sgn = np.tanh(w / p["w_s"])
        dw = (p["Kt"] * i - p["b"] * w - (p["tau_c"] + d["tau_L"]) * sgn) / p["J"]
        dT = (R * i * i - (T - d["T_amb"]) / p["Rth"]) / p["Cth"]
        return np.array([di, dw, dT])

    def thresholds(self):
        return [Threshold("T_w", high=self.p["T_w_max"], description="winding insulation limit"),
                Threshold("i", high=self.p["i_max"], description="overcurrent")]

    def steady_state(self, V, tau_L, T_amb):
        """Analytic steady state for constant V, tau_L (w>>w_s), solved for the coupled R(T)."""
        p = self.p
        T = T_amb
        for _ in range(200):
            R = p["R0"] * (1 + p["alpha_cu"] * (T - p["T0"]))
            # Kt i = b w + tau_c + tau_L ; V = R i + Ke w
            # => i (R + Ke*Kt/b ... ) solve 2x2 linear system
            Amat = np.array([[R, p["Ke"]], [p["Kt"], -p["b"]]])
            i, w = np.linalg.solve(Amat, [V, p["tau_c"] + tau_L])
            T = T_amb + R * i * i * p["Rth"]
        return i, w, T
