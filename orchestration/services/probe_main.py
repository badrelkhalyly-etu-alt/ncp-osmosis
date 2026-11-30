"""In-cluster measurement probe: read and 2PC (prepare+commit, then release) round trips against the
node agents, over the in-cluster broker. Prints one JSON line with all samples (wall-clock, seconds)."""
import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402,F401
from mas import TxClient  # noqa: E402
from mqtt_communication import MqttTransport  # noqa: E402


def main():
    nodes = os.environ.get("NODES", "ve1,ve2,vf1").split(",")
    n = int(os.environ.get("N_ITER", "30"))
    t = MqttTransport(f"probe-{uuid.uuid4().hex[:6]}", os.environ.get("MQTT_HOST", "mosquitto"), int(os.environ.get("MQTT_PORT", "1883")))
    assert t.start(10.0)
    tx = TxClient(f"probe-{uuid.uuid4().hex[:6]}", t, time.monotonic, lambda: time.sleep(0.0005), timeout=5.0)
    time.sleep(1.0)
    out = {"node": os.environ.get("NODE_NAME"), "read": {k: [] for k in nodes}, "tx2pc": {k: [] for k in nodes}, "failures": 0}
    for i in range(n):
        for k in nodes:
            t0 = time.perf_counter(); v = tx.read_versions([k]); out["read"][k].append(time.perf_counter() - t0)
            if v is None:
                out["failures"] += 1
                continue
            h = f"probe-{i}"
            t0 = time.perf_counter()
            ok, _ = tx.execute({k: {h: [0.1, 0.1, 0.05]}}, v)
            out["tx2pc"][k].append(time.perf_counter() - t0)
            if ok:
                tx.execute({k: {h: [-0.1, -0.1, -0.05]}}, tx.read_versions([k]))
            else:
                out["failures"] += 1
    print("PROBE_RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
