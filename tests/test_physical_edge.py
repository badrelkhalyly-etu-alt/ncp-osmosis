import numpy as np
import pytest

from mqtt_communication import Envelope, InMemoryBus, Topics
from physical_edge_simulator import CommandValidator, Mode, PhysicalEdge, RemoteAppService
from physical_world_simulator import REGISTRY, ScenarioEvent, Sensor, SensorSpec

PERIODS = {"water_tank": 1.0, "dc_motor": 0.01, "hvac": 60.0, "thermal_process": 5.0}
STEPS = {"water_tank": 900, "dc_motor": 1500, "hvac": 720, "thermal_process": 900}
TRACK = {"water_tank": ("h", 1.0, 0.05), "dc_motor": ("w", 300.0, 10.0),
         "hvac": ("T_in", 297.15, 0.8), "thermal_process": ("T", 343.15, 1.5)}


def run_loop(edge, bus, n):
    for _ in range(n):
        bus.advance(edge.plant.t)
        edge.tick()


@pytest.mark.parametrize("kind", list(REGISTRY))
def test_local_mode_tracks_setpoint_without_violation(kind):
    bus = InMemoryBus()
    plant = REGISTRY[kind](f"{kind}-1", seed=1)
    edge = PhysicalEdge(kind, plant, bus, PERIODS[kind], mode=Mode.LOCAL)
    run_loop(edge, bus, STEPS[kind])
    var, ref, tol = TRACK[kind]
    assert abs(plant.outputs(plant.x)[var] - ref) < tol
    assert not any(r["violation"] for r in edge.trace)
    assert edge.counters["fallback_steps"] == 0


def _remote_setup(kind="water_tank", delay=0.2, seed=0):
    bus = InMemoryBus(seed=seed, delay=delay)
    plant = REGISTRY[kind]("obj1", seed=seed)
    edge = PhysicalEdge(kind, plant, bus, PERIODS[kind], mode=Mode.VIRTUAL_EDGE)
    svc = RemoteAppService("ve-svc-1", kind, "obj1", bus, PERIODS[kind], epoch=1)
    edge.validator.grant(1, "ve-svc-1")
    return bus, plant, edge, svc


def test_remote_mode_uses_validated_remote_commands():
    bus, plant, edge, svc = _remote_setup()
    run_loop(edge, bus, 600)
    assert edge.counters["remote_steps"] > 550
    assert edge.counters["fallback_steps"] <= 5   # first steps before the first command arrives
    assert abs(plant.x[0] - 1.0) < 0.05


def test_fallback_when_remote_service_disappears():
    bus, plant, edge, svc = _remote_setup()
    run_loop(edge, bus, 300)
    svc.active = False
    before = edge.counters["fallback_steps"]
    run_loop(edge, bus, 300)
    srcs = [r["source"] for r in edge.trace[300:]]
    first_fb = srcs.index("fallback")
    assert first_fb <= int(np.ceil(edge.max_cmd_age / edge.Ts)) + 1
    assert edge.counters["fallback_steps"] - before >= 290
    assert abs(plant.x[0] - 1.0) < 0.05   # local safe controller keeps regulating


def test_fencing_rejects_old_owner_after_migration():
    bus, plant, edge, svc = _remote_setup()
    run_loop(edge, bus, 50)
    new = RemoteAppService("vf-svc-1", "water_tank", "obj1", bus, 1.0, epoch=2)
    new.restore(svc.checkpoint())
    edge.validator.grant(2, "vf-svc-1")          # SWITCH OWNERSHIP
    run_loop(edge, bus, 50)                      # old owner still running (not yet released)
    st = edge.validator.stats
    assert st["stale_epoch"] >= 40               # every old-owner command rejected
    assert st["accepted"] > 90


def test_validator_dedup_expiry_order():
    v = CommandValidator("o", ("u_pump", "u_valve"))
    v.grant(3, "svc")
    mk = lambda seq, ts=0.0, ep=3, snd="svc", u=None, exp=None: Envelope(
        sender=snd, object_id="o", timestamp=ts, seq=seq, epoch=ep, payload={"u": u or {"u_pump": 0.5}},
        expires_at=exp)
    assert v.validate(mk(1), 0.0) == (True, "accepted")
    assert v.validate(mk(1), 0.0) == (False, "duplicate")
    assert v.validate(mk(3), 0.0)[0]
    assert v.validate(mk(2), 0.0) == (False, "out_of_order")
    assert v.validate(mk(4, exp=1.0), 2.0) == (False, "expired")
    assert v.validate(mk(5, ep=2), 0.0) == (False, "stale_epoch")
    assert v.validate(mk(6, snd="intruder"), 0.0) == (False, "not_owner")
    assert v.validate(mk(7, ep=4), 0.0) == (False, "not_owner")    # token not granted yet
    assert v.validate(mk(8, u={"u_pump": 3.0}), 0.0) == (False, "invalid_payload")
    assert v.validate(mk(9, u={"rm_rf": 1.0}), 0.0) == (False, "invalid_payload")


def test_safety_overrides_unsafe_remote_commands_tank():
    """A (buggy/compromised) remote owner keeps commanding full pump: the local interlock holds."""
    bus = InMemoryBus(delay=0.1)
    plant = REGISTRY["water_tank"]("obj1", seed=0, x0={"h": 1.5})
    edge = PhysicalEdge("water_tank", plant, bus, 1.0, mode=Mode.VIRTUAL_EDGE)
    edge.validator.grant(1, "bad")
    for k in range(600):
        bus.advance(plant.t)
        bus.publish(Topics.actuator_cmd("obj1"), Envelope(sender="bad", object_id="obj1", timestamp=plant.t,
                    seq=k + 1, epoch=1, payload={"u": {"u_pump": 1.0, "u_valve": 0.0}}))
        edge.tick()
    assert edge.counters["safety_trips"] > 0
    assert max(r["x_h"] for r in edge.trace) < plant.p["h_crit_high"]


def test_safety_motor_overload_event():
    bus = InMemoryBus()
    plant = REGISTRY["dc_motor"]("m1", seed=0,
                                 events=[ScenarioEvent(5.0, "disturbance", "tau_L", 0.45)])
    edge = PhysicalEdge("dc_motor", plant, bus, 0.05, mode=Mode.LOCAL)
    for _ in range(int(1500 / 0.05)):
        edge.tick()
    assert edge.counters["safety_trips"] > 0
    assert max(r["x_T_w"] for r in edge.trace) < plant.p["T_w_max"]


def test_sensor_missing_delay_quantization():
    rng = np.random.default_rng(0)
    s = Sensor(SensorSpec("h", noise_std=0.0, adc_bits=8, range_min=0, range_max=2.55,
                          p_missing=0.3, delay_samples=2), rng, period=1.0)
    for k in range(1000):
        s.sample(float(k), 1.234)
    got = s.read_available(999.0)
    assert len(got) == 998                     # last two still in flight
    vals = [m.value for m in got if m.value is not None]
    assert 0.6 < len(vals) / len(got) < 0.8
    assert all(abs(v - 1.23) < 1e-9 for v in vals)  # 8-bit step 0.01
    assert all(m.t_available - m.t_sample == 2.0 for m in got)


def test_determinism_same_seed():
    def trace(seed):
        bus, plant, edge, _ = _remote_setup(seed=seed)
        bus.jitter, bus.p_dup = 0.5, 0.1
        run_loop(edge, bus, 200)
        return [(r["x_h"], r["source"]) for r in edge.trace]
    assert trace(7) == trace(7)
    assert trace(7) != trace(8)
