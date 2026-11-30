"""Integration tests against a REAL Eclipse Mosquitto broker (docker compose up -d).

Skipped automatically if no broker is reachable at NCP_MQTT_HOST:NCP_MQTT_PORT (default localhost:18830).
Timing numbers printed here are wall-clock measurements on the local host, not simulated.
"""
import os
import socket
import subprocess
import threading
import time
import uuid

import pytest

from mqtt_communication import Envelope, MqttTransport, Topics
from physical_edge_simulator import Mode, PhysicalEdge, RemoteAppService
from physical_world_simulator import WaterTank

HOST = os.environ.get("NCP_MQTT_HOST", "localhost")
PORT = int(os.environ.get("NCP_MQTT_PORT", "18830"))


def _broker_up():
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.mqtt, pytest.mark.skipif(not _broker_up(), reason="no MQTT broker")]


def _client(name):
    c = MqttTransport(f"{name}-{uuid.uuid4().hex[:6]}", HOST, PORT)
    assert c.start(5.0)
    return c


@pytest.mark.parametrize("qos", [0, 1, 2])
def test_roundtrip_all_qos(qos):
    pub, sub = _client("pub"), _client("sub")
    topic = f"test/{uuid.uuid4().hex}/rt"
    got, lat = [], []
    done = threading.Event()

    def cb(t, env):
        lat.append(time.perf_counter() - env.payload["t_send"])
        got.append(env.seq)
        if len(got) == 200:
            done.set()

    sub.subscribe(topic, cb, qos=qos)
    time.sleep(0.3)
    for k in range(200):
        pub.publish(topic, Envelope(sender="p", payload={"t_send": time.perf_counter()},
                                    timestamp=time.time(), seq=k), qos=qos)
    done.wait(10)
    pub.stop(); sub.stop()
    assert len(got) == 200 and sorted(got) == list(range(200))
    lat.sort()
    print(f"QoS{qos}: median {1e3 * lat[100]:.2f} ms, p95 {1e3 * lat[190]:.2f} ms (localhost, wall clock)")


def test_closed_loop_over_real_broker():
    pe_t, svc_t = _client("pe"), _client("svc")
    lock = threading.Lock()
    obj = f"tank-{uuid.uuid4().hex[:6]}"
    plant = WaterTank(obj, seed=3)

    class LockedEdge(PhysicalEdge):
        def _on_command(self, topic, env):
            with lock:
                super()._on_command(topic, env)

    edge = LockedEdge("water_tank", plant, pe_t, 1.0, mode=Mode.VIRTUAL_EDGE, max_cmd_age=3.0)
    RemoteAppService("ve-1", "water_tank", obj, svc_t, 1.0, epoch=1)
    edge.validator.grant(1, "ve-1")
    time.sleep(0.3)
    for _ in range(150):           # 1 s of plant time per 40 ms wall time (accelerated)
        with lock:
            edge.tick()
        time.sleep(0.04)
    pe_t.stop(); svc_t.stop()
    assert edge.counters["remote_steps"] > 120
    assert edge.validator.stats["accepted"] > 120
    assert not any(r["violation"] for r in edge.trace)


@pytest.mark.skipif(os.environ.get("NCP_ALLOW_BROKER_RESTART") != "1",
                    reason="set NCP_ALLOW_BROKER_RESTART=1 to restart the ncp-mosquitto container")
def test_reconnect_after_broker_restart():
    c = _client("rc")
    topic = f"test/{uuid.uuid4().hex}/rc"
    got = threading.Event()
    c.subscribe(topic, lambda t, e: got.set(), qos=1)
    t0 = time.perf_counter()
    subprocess.run(["docker", "restart", "ncp-mosquitto"], check=True, capture_output=True)
    deadline = time.time() + 30
    while not c.connected.is_set() and time.time() < deadline:
        time.sleep(0.05)
    t_reconnect = time.perf_counter() - t0
    assert c.connected.is_set()
    time.sleep(0.3)
    c.publish(topic, Envelope(sender="rc", payload={}, timestamp=time.time(), seq=1), qos=1)
    assert got.wait(5), "resubscription after reconnect failed"
    print(f"reconnect incl. container restart: {t_reconnect:.2f} s")
    c.stop()
