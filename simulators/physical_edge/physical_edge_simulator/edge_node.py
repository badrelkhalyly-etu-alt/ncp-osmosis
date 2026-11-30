"""Physical Edge controller: emulated microcontroller attached to ONE physical process.

Control loop per period Ts:
  1. ADC acquisition of available (possibly delayed/missing) measurements -> last-known values
  2. publish measurements + heartbeat (MODE 2/3) through the transport
  3. choose application command:
       LOCAL         -> local application controller
       VIRTUAL_EDGE / VIRTUAL_FOG -> latest validated remote command if age <= max_cmd_age,
                        otherwise FALLBACK (local safe controller), recorded as fallback event
  4. safety filter (always local, never migrated) overrides the command if needed
  5. actuate (ZOH) and advance the physical process (separate component) by Ts

The plant object is only touched via step()/sensing: the controller never reads ground truth
except through the sensor model.
"""
from __future__ import annotations

from enum import Enum

from mqtt_communication import Envelope, Topics
from physical_world_simulator import DEFAULT_SENSORS, PhysicalEnvironment, Sensor, SensorSpec

from .command_validator import CommandValidator
from .controllers import APP_CONTROLLERS, SAFETY_FILTERS


class Mode(str, Enum):
    LOCAL = "LOCAL"
    VIRTUAL_EDGE = "VIRTUAL_EDGE"
    VIRTUAL_FOG = "VIRTUAL_FOG"


class EdgeEnergyModel:
    """MODELLED energy (not measured): P = P_idle + P_cpu*util ; + E_tx per byte sent."""

    def __init__(self, p_idle=0.10, p_cpu=0.40, e_tx_per_byte=2.0e-7):
        self.p_idle, self.p_cpu, self.e_tx = p_idle, p_cpu, e_tx_per_byte
        self.energy_j = 0.0

    def account(self, dt, util, bytes_sent):
        self.energy_j += (self.p_idle + self.p_cpu * util) * dt + self.e_tx * bytes_sent


class PhysicalEdge:
    def __init__(self, env_kind: str, plant: PhysicalEnvironment, transport, period: float,
                 mode: Mode = Mode.LOCAL, sensors: list[SensorSpec] | None = None,
                 max_cmd_age: float | None = None, cpu_hz: float = 80e6,
                 app_cycles: float = 2.0e5, controller_kwargs: dict | None = None,
                 safety_kwargs: dict | None = None, qos: int = 1, telemetry_always: bool = False):
        self.kind, self.plant, self.bus, self.Ts = env_kind, plant, transport, period
        self.telemetry_always = telemetry_always   # MQTT and digital-twin integration: Digital Twins need telemetry in LOCAL mode too
        self.obj = plant.env_id
        self.mode = Mode(mode)
        self.sensors = [Sensor(s, plant.rng, period) for s in (sensors or DEFAULT_SENSORS[env_kind])]
        self.app = APP_CONTROLLERS[env_kind](**(controller_kwargs or {}))
        self.safety = SAFETY_FILTERS[env_kind](**(safety_kwargs or {}))
        self.validator = CommandValidator(self.obj, plant.input_names)
        self.max_cmd_age = max_cmd_age if max_cmd_age is not None else 3 * period
        self.cpu_hz, self.app_cycles, self.qos = cpu_hz, app_cycles, qos
        self.energy = EdgeEnergyModel()
        self.y: dict[str, float] = {}          # last known measured values
        self.y_time: dict[str, float] = {}
        self.remote_cmd: dict | None = None
        self.remote_cmd_time = -1e18
        self.seq = 0
        self.u_applied = {k: 0.0 for k in plant.input_names}
        self.trace: list[dict] = []
        self.counters = {"fallback_steps": 0, "safety_trips": 0, "remote_steps": 0, "local_steps": 0}
        if hasattr(transport, "subscribe"):
            transport.subscribe(Topics.actuator_cmd(self.obj), self._on_command)
            transport.subscribe(f"osmosis/{self.obj}/ownership", self._on_ownership)

    # -- remote interfaces ------------------------------------------------------------
    def _on_command(self, topic, env: Envelope):
        ok, reason = self.validator.validate(env, now=self.plant.t)
        ack = Envelope(sender=f"pe-{self.obj}", object_id=self.obj, timestamp=self.plant.t,
                       seq=self._next_seq(), epoch=env.epoch,
                       payload={"cmd_msg_id": env.msg_id, "accepted": ok, "reason": reason})
        self.bus.publish(Topics.actuator_ack(self.obj), ack, qos=self.qos)
        if ok:
            self.remote_cmd = env.payload["u"]
            self.remote_cmd_time = env.timestamp  # age measured from the state it was computed for

    def _on_ownership(self, topic, env: Envelope):
        self.validator.grant(env.epoch, env.payload["owner"])
        if "mode" in env.payload:
            self.mode = Mode(env.payload["mode"])

    def _next_seq(self):
        self.seq += 1
        return self.seq

    # -- control loop -----------------------------------------------------------------
    def tick(self) -> dict:
        t = self.plant.t
        truth = self.plant.outputs(self.plant.x)
        bytes_sent = 0
        for s in self.sensors:
            s.sample(t, truth[s.spec.variable])
            for m in s.read_available(t):
                if m.value is not None:
                    self.y[m.variable] = m.value
                    self.y_time[m.variable] = m.t_sample
        if self.mode != Mode.LOCAL or self.telemetry_always:
            env = Envelope(sender=f"pe-{self.obj}", object_id=self.obj, timestamp=t, seq=self._next_seq(),
                           epoch=self.validator.max_epoch,
                           payload={"y": self.y, "y_time": self.y_time, "u_applied": self.u_applied,
                                    "synthetic": True}, expires_at=t + self.max_cmd_age)
            self.bus.publish(Topics.state(self.obj), env, qos=self.qos)
            bytes_sent += len(env.to_json())

        source = "local"
        util = 0.02
        if not self.y:
            u = {k: 0.0 for k in self.plant.input_names}
            source = "no_data"
        elif self.mode == Mode.LOCAL:
            u = self.app.compute(self.y, self.Ts)
            util = min(self.app_cycles / self.cpu_hz / self.Ts, 1.0)
            self.counters["local_steps"] += 1
        elif self.remote_cmd is not None and t - self.remote_cmd_time <= self.max_cmd_age:
            u = dict(self.remote_cmd)
            source = "remote"
            self.counters["remote_steps"] += 1
        else:
            u = self.app.compute(self.y, self.Ts)  # local safe fallback controller
            source = "fallback"
            self.counters["fallback_steps"] += 1
        u_safe, tripped = self.safety.filter(u, self.y)
        self.counters["safety_trips"] += int(tripped)
        self.u_applied = {k: float(u_safe.get(k, 0.0)) for k in self.plant.input_names}
        self.energy.account(self.Ts, util, bytes_sent)
        out = self.plant.step(self.u_applied, self.Ts)
        rec = {"t": t, "mode": self.mode.value, "source": source, "safety": tripped,
               **{f"u_{k}" if not k.startswith("u_") else k: v for k, v in self.u_applied.items()},
               **{f"x_{k}": v for k, v in out.items()},
               **{f"y_{k}": v for k, v in self.y.items()},
               "violation": any(self.plant.violations().values())}
        self.trace.append(rec)
        return rec
