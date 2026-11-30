"""Fast end-to-end smoke test (< 1 min): physics, edge modes, Nash engine.

Runs without a broker (in-memory bus). For the real-broker check use
`python -m pytest tests/test_mqtt_integration.py` after `docker compose up -d`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402,F401

from mqtt_communication import InMemoryBus  # noqa: E402
from nash_engine import conflict_free_rounds, random_game  # noqa: E402
from physical_edge_simulator import Mode, PhysicalEdge, RemoteAppService  # noqa: E402
from physical_world_simulator import REGISTRY  # noqa: E402

PERIOD = {"water_tank": 1.0, "dc_motor": 0.01, "hvac": 60.0, "thermal_process": 5.0}
ok = True
for kind, Ts in PERIOD.items():
    bus = InMemoryBus(seed=0, delay=0.2 * Ts)
    plant = REGISTRY[kind]("obj", seed=0)
    edge = PhysicalEdge(kind, plant, bus, Ts, mode=Mode.VIRTUAL_EDGE)
    RemoteAppService("svc", kind, "obj", bus, Ts, epoch=1)
    edge.validator.grant(1, "svc")
    for _ in range(300):
        bus.advance(plant.t)
        edge.tick()
    viol = sum(r["violation"] for r in edge.trace)
    print(f"{kind:16s} remote={edge.counters['remote_steps']:4d} fallback={edge.counters['fallback_steps']:3d} "
          f"violations={viol} msgs={bus.stats['published']}")
    ok &= edge.counters["remote_steps"] > 250 and viol == 0

g = random_game(50, 6, seed=0)
res = conflict_free_rounds(g, g.all_local_profile(), eps=1e-6)
print(f"nash: converged={res.converged} rounds={res.iterations} moves={res.moves} "
      f"exploitability={g.exploitability(res.profile):.2e} feasible={g.feasible(res.profile)}")
ok &= res.converged and g.feasible(res.profile)
print("SMOKE TEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
