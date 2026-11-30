"""Ground-truth physical environment base class (World A, software emulation).

Ground truth: adaptive implicit/explicit switching integrator (SciPy LSODA) at tight
tolerances, inputs held constant over each actuation interval (zero-order hold).
Baseline predictors must NOT reuse this integrator: see reference_solvers.py (fixed-step
RK4/Euler with possibly mismatched parameters).  All quantities are SI units.
"""
from __future__ import annotations

import copy
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Threshold:
    variable: str
    high: float | None = None
    low: float | None = None
    description: str = ""

    def violated(self, value: float) -> bool:
        return (self.high is not None and value >= self.high) or (self.low is not None and value <= self.low)


@dataclass
class ScenarioEvent:
    """Timed change: kind in {'param', 'disturbance', 'actuator_fault'}."""
    t: float
    kind: str
    target: str
    value: Any


@dataclass
class EventLog:
    records: list[dict] = field(default_factory=list)

    def log(self, t: float, env_id: str, event: str, **data):
        self.records.append({"t": round(float(t), 9), "env": env_id, "event": event, **data})

    def to_jsonl(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, default=float) + "\n")


SIMULATOR_VERSION = "pws-0.2.0"


class PhysicalEnvironment(ABC):
    """An independent cyber-physical process. Subclasses define rhs(), params, thresholds."""

    state_names: tuple[str, ...] = ()
    state_units: tuple[str, ...] = ()
    input_names: tuple[str, ...] = ()
    disturbance_names: tuple[str, ...] = ()
    monitored: str = ""          # scalar that the risk model monitors

    def __init__(self, env_id: str, params: dict | None = None, x0: dict | None = None,
                 seed: int = 0, rtol: float = 1e-8, atol: float = 1e-10,
                 events: list[ScenarioEvent] | None = None,
                 disturbance_fn: Callable[[float, np.random.Generator], dict] | None = None):
        self.env_id = env_id
        self.p0 = {**self.default_params(), **(params or {})}
        self.x0_cfg = {**self.default_state(), **(x0 or {})}
        self.seed = seed
        self.rtol, self.atol = rtol, atol
        self.events_cfg = sorted(events or [], key=lambda e: e.t)
        self.disturbance_fn = disturbance_fn
        self.log = EventLog()
        self.reset()

    # ---- to implement --------------------------------------------------
    @abstractmethod
    def default_params(self) -> dict: ...

    @abstractmethod
    def default_state(self) -> dict: ...

    @abstractmethod
    def default_disturbance(self, t: float) -> dict: ...

    @abstractmethod
    def rhs(self, t: float, x: np.ndarray, u: dict, d: dict, p: dict) -> np.ndarray: ...

    @abstractmethod
    def thresholds(self) -> list[Threshold]: ...

    def project(self, x: np.ndarray) -> np.ndarray:
        """Domain projection after each step (e.g. h >= 0). Default: identity."""
        return x

    def outputs(self, x: np.ndarray) -> dict:
        return dict(zip(self.state_names, map(float, x)))

    # ---- generic machinery ---------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.p = copy.deepcopy(self.p0)
        self.t = 0.0
        self.x = np.array([self.x0_cfg[n] for n in self.state_names], dtype=float)
        self._pending = list(self.events_cfg)
        self.faults: dict[str, Any] = {}
        self.dist_override: dict[str, float] = {}
        self.log = EventLog()
        self.log.log(0.0, self.env_id, "reset", seed=self.seed, params=self.p)
        self._violation_state = {th.variable: False for th in self.thresholds()}
        return self.outputs(self.x)

    def disturbance(self, t: float) -> dict:
        d = self.default_disturbance(t)
        if self.disturbance_fn is not None:
            d.update(self.disturbance_fn(t, self.rng))
        d.update(self.dist_override)
        return d

    def _apply_events(self, t_end: float):
        while self._pending and self._pending[0].t <= t_end + 1e-12:
            ev = self._pending.pop(0)
            if ev.kind == "param":
                self.p[ev.target] = ev.value
            elif ev.kind == "disturbance":
                self.dist_override[ev.target] = ev.value
            elif ev.kind == "actuator_fault":
                self.faults[ev.target] = ev.value
            else:
                raise ValueError(ev.kind)
            self.log.log(ev.t, self.env_id, "scenario_event", kind=ev.kind, target=ev.target, value=ev.value)

    def effective_inputs(self, u: dict) -> dict:
        """Actuator faults: value 'stuck:<x>' or float gain multiplier."""
        u = {k: float(np.clip(u.get(k, 0.0), 0.0, 1.0)) for k in self.input_names}
        for k, f in self.faults.items():
            if isinstance(f, str) and f.startswith("stuck:"):
                u[k] = float(f.split(":")[1])
            elif isinstance(f, (int, float)):
                u[k] *= float(f)
        return u

    def step(self, u: dict, dt: float) -> dict:
        """Advance ground truth by dt under zero-order-hold inputs u."""
        self._apply_events(self.t)
        ue = self.effective_inputs(u)
        t0 = self.t
        # disturbances are sampled once per step (ZOH, deterministic given the seed); choose dt
        # small relative to disturbance bandwidth.
        d_mid = self.disturbance(t0 + 0.5 * dt)
        self.last_disturbance, self.last_effective_input = dict(d_mid), dict(ue)

        def f(t, x):
            return self.rhs(t, x, ue, d_mid, self.p)

        sol = solve_ivp(f, (t0, t0 + dt), self.x, method="LSODA", rtol=self.rtol, atol=self.atol)
        if not sol.success:
            self.log.log(t0, self.env_id, "solver_failure", message=sol.message)
            raise RuntimeError(sol.message)
        self.x = self.project(sol.y[:, -1])
        self.t = t0 + dt
        self._check_thresholds()
        return self.outputs(self.x)

    def _check_thresholds(self):
        out = self.outputs(self.x)
        for th in self.thresholds():
            v = out[th.variable]
            viol = th.violated(v)
            if viol != self._violation_state[th.variable]:
                self.log.log(self.t, self.env_id, "threshold_violation_start" if viol else "threshold_violation_end",
                             variable=th.variable, value=v)
                self._violation_state[th.variable] = viol

    def violations(self) -> dict[str, bool]:
        return dict(self._violation_state)

    def describe(self) -> dict:
        return {"env_id": self.env_id, "class": type(self).__name__, "states": list(self.state_names),
                "units": list(self.state_units), "inputs": list(self.input_names),
                "disturbances": list(self.disturbance_names), "params": self.p0,
                "thresholds": [th.__dict__ for th in self.thresholds()], "monitored": self.monitored}


def ou_process(theta: float, sigma: float, dt: float, key: str, mean: float = 0.0):
    """Ornstein-Uhlenbeck disturbance generator (stateful closure, seeded via env rng)."""
    state = {"v": mean, "t": None}

    def fn(t, rng):
        if state["t"] is None or t > state["t"]:
            h = dt if state["t"] is None else t - state["t"]
            a = np.exp(-theta * h)
            state["v"] = mean + a * (state["v"] - mean) + sigma * np.sqrt((1 - a * a) / (2 * theta)) * rng.standard_normal()
            state["t"] = t
        return {key: state["v"]}

    return fn
