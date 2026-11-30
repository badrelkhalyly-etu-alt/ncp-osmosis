"""Application controllers (the MIGRATABLE workload) and safety filters (NEVER migrated).

Application controllers are checkpointable (get_state/set_state) so that the orchestrator
can relocate them statefully (checkpoint -> restore), see the closed-loop orchestrator (orchestration/closed_loop).
Safety filters act on *measured* values only (never on ground truth).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PI:
    kp: float
    ki: float
    u_min: float = 0.0
    u_max: float = 1.0
    integ: float = 0.0

    def __call__(self, err: float, dt: float) -> float:
        u_unsat = self.kp * err + self.ki * (self.integ + err * dt)
        u = min(max(u_unsat, self.u_min), self.u_max)
        if u == u_unsat:  # conditional integration (anti-windup)
            self.integ += err * dt
        return u


class AppController:
    """Base class: compute(measurements, dt) -> actuator dict."""
    name = "app"

    def compute(self, y: dict, dt: float) -> dict:
        raise NotImplementedError

    def get_state(self) -> dict:
        return {k: v.integ for k, v in self.__dict__.items() if isinstance(v, PI)}

    def set_state(self, s: dict):
        for k, v in s.items():
            getattr(self, k).integ = v


class TankLevelController(AppController):
    name = "tank_level_pi"

    def __init__(self, h_ref=1.0, u_valve=0.5):
        self.h_ref, self.u_valve = h_ref, u_valve
        self.pi = PI(kp=2.0, ki=0.02)

    def compute(self, y, dt):
        return {"u_pump": self.pi(self.h_ref - y["h"], dt), "u_valve": self.u_valve}


class MotorSpeedController(AppController):
    name = "motor_speed_pi"

    def __init__(self, w_ref=300.0):
        self.w_ref = w_ref
        self.pi = PI(kp=0.002, ki=0.02)

    def compute(self, y, dt):
        return {"u_v": self.pi(self.w_ref - y["w"], dt)}


class HVACController(AppController):
    name = "hvac_pi"

    def __init__(self, T_ref=297.15):
        self.T_ref = T_ref
        self.pi = PI(kp=0.5, ki=0.002, u_min=-1.0, u_max=1.0)

    def compute(self, y, dt):
        u = self.pi(self.T_ref - y["T_in"], dt)
        return {"u_heat": max(u, 0.0), "u_cool": max(-u, 0.0)}


class ProcessTempController(AppController):
    name = "process_temp_pi"

    """Split-range PI: v in [-1, 1]; v>0 drives the heater (coolant at minimum flow u_c_min),
    v<0 opens the coolant valve with the heater off."""

    def __init__(self, T_ref=343.15, u_c_min=0.05):
        self.T_ref, self.u_c_min = T_ref, u_c_min
        self.pi = PI(kp=0.2, ki=0.002, u_min=-1.0, u_max=1.0)

    def compute(self, y, dt):
        v = self.pi(self.T_ref - y["T"], dt)
        return {"u_h": max(v, 0.0), "u_c": max(self.u_c_min, -v)}


APP_CONTROLLERS = {"water_tank": TankLevelController, "dc_motor": MotorSpeedController,
                   "hvac": HVACController, "thermal_process": ProcessTempController}


# ---------------- safety filters (local, non-migratable) -----------------------------------
class SafetyFilter:
    """filter(u, y) -> (u_safe, tripped: bool). Uses measured values; latching with hysteresis."""

    def __init__(self, **limits):
        self.limits = limits
        self.tripped = False

    def filter(self, u: dict, y: dict) -> tuple[dict, bool]:
        raise NotImplementedError


class TankSafety(SafetyFilter):
    def __init__(self, h_trip=1.80, h_reset=1.60, h_low=0.10):
        super().__init__(h_trip=h_trip, h_reset=h_reset, h_low=h_low)

    def filter(self, u, y):
        h = y.get("h")
        if h is None:
            return u, self.tripped
        L = self.limits
        if h >= L["h_trip"]:
            self.tripped = True
        elif h <= L["h_reset"]:
            self.tripped = False
        u = dict(u)
        if self.tripped:
            u.update(u_pump=0.0, u_valve=1.0)
        if h <= L["h_low"]:
            u["u_valve"] = 0.0
        return u, self.tripped


class MotorSafety(SafetyFilter):
    """Latching thermal trip + back-EMF current limiter.

    Current limit uses NOMINAL firmware parameters (R_nom, Ke_nom), not the plant's true ones:
    u_v <= (Ke_nom*w + R_nom*i_lim)/V_max keeps the steady-state current below i_lim.
    """

    def __init__(self, T_trip=383.15, T_reset=363.15, i_lim=10.0, R_nom=1.0, Ke_nom=0.05, V_max=24.0):
        super().__init__(T_trip=T_trip, T_reset=T_reset, i_lim=i_lim, R_nom=R_nom, Ke_nom=Ke_nom, V_max=V_max)

    def filter(self, u, y):
        L = self.limits
        T, w = y.get("T_w"), y.get("w")
        if T is not None and T >= L["T_trip"]:
            self.tripped = True
        elif T is not None and T <= L["T_reset"]:
            self.tripped = False
        if self.tripped:
            return {"u_v": 0.0}, True
        u = dict(u)
        if w is not None:
            u_max = (L["Ke_nom"] * max(w, 0.0) + L["R_nom"] * L["i_lim"]) / L["V_max"]
            if u.get("u_v", 0.0) > u_max:
                u["u_v"] = u_max
                return u, True
        return u, False


class HVACSafety(SafetyFilter):
    def __init__(self, T_high=302.15, T_low=289.15):
        super().__init__(T_high=T_high, T_low=T_low)

    def filter(self, u, y):
        T = y.get("T_in")
        if T is None:
            return u, False
        if T >= self.limits["T_high"]:
            return {"u_heat": 0.0, "u_cool": 1.0}, True
        if T <= self.limits["T_low"]:
            return {"u_heat": 1.0, "u_cool": 0.0}, True
        return dict(u), False


class ProcessSafety(SafetyFilter):
    def __init__(self, T_trip=363.15, T_reset=353.15):
        super().__init__(T_trip=T_trip, T_reset=T_reset)

    def filter(self, u, y):
        T = y.get("T")
        if T is None:
            return u, self.tripped
        if T >= self.limits["T_trip"]:
            self.tripped = True
        elif T <= self.limits["T_reset"]:
            self.tripped = False
        return ({"u_h": 0.0, "u_c": 1.0} if self.tripped else dict(u)), self.tripped


SAFETY_FILTERS = {"water_tank": TankSafety, "dc_motor": MotorSafety, "hvac": HVACSafety,
                  "thermal_process": ProcessSafety}
