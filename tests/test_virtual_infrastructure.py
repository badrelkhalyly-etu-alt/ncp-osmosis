"""Kubernetes deployment validation: virtual node emulation (latency injection off the network thread, crash/recovery schedule)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402,F401
from mas import TxClient  # noqa: E402
from mqtt_communication import InMemoryBus  # noqa: E402
from vinfra import VirtualNode  # noqa: E402


class ThreadSafeBus(InMemoryBus):
    """InMemoryBus whose deliveries happen immediately (wall clock) for this unit test."""

    def publish(self, topic, env, qos=1, extra_delay=0.0):
        super().publish(topic, env, qos, extra_delay)
        self.advance(self.now)


def test_latency_injection_and_failure_recovery_schedule():
    bus = ThreadSafeBus()
    vn = VirtualNode("ve1", "VE", [2.0, 2.5, 1.2], bus, rtt=0.2, fail_at=0.4, recover_after=0.4)
    tx = TxClient("c", bus, time.monotonic, lambda: time.sleep(0.005), timeout=2.0)
    t0 = time.perf_counter()
    assert tx.read_versions(["ve1"]) is not None
    assert time.perf_counter() - t0 >= 0.1, "reply delayed by rtt/2"
    time.sleep(0.45)
    assert vn.tick() == "down"
    tx.timeout = 0.3
    assert tx.read_versions(["ve1"]) is None, "crashed node does not answer"
    time.sleep(0.45)
    assert vn.tick() == "up"
    tx.timeout = 2.0
    assert tx.read_versions(["ve1"]) is not None
