"""Container entrypoint: one emulated virtual node (Resource Agent) connected to the MQTT broker.

Environment: NODE_ID, TIER (VE|VF), CAPACITY ("cpu,ram,bw"), RTT [s], JITTER [s], FAIL_AT [s, optional],
RECOVER_AFTER [s, optional], MQTT_HOST, MQTT_PORT.
"""
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402,F401
from mqtt_communication import MqttTransport  # noqa: E402
from vinfra import VirtualNode  # noqa: E402


def env_float(k, default=None):
    v = os.environ.get(k)
    return default if v in (None, "") else float(v)


def _sigterm(signum, frame):
    # PID 1 in a container has no default SIGTERM action: exit explicitly so that Kubernetes does not
    # wait for the whole grace period (otherwise old and new ledger owners coexist; Kubernetes deployment validation K6).
    sys.exit(0)


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    node = os.environ["NODE_ID"]
    # client id unique per pod: a restarted pod must not fight the terminating one for the same id
    t = MqttTransport(f"node-{node}-{os.environ.get('HOSTNAME', os.getpid())}", os.environ.get("MQTT_HOST", "localhost"), int(os.environ.get("MQTT_PORT", "1883")))
    for _ in range(30):
        if t.start(5.0):
            break
        print("waiting for broker...", flush=True)
    else:
        sys.exit("broker unreachable")
    vn = VirtualNode(node, os.environ.get("TIER", "VE"), [float(x) for x in os.environ.get("CAPACITY", "2,2.5,1.2").split(",")],
                     t, rtt=env_float("RTT", 0.02), jitter=env_float("JITTER", 0.0), fail_at=env_float("FAIL_AT"),
                     recover_after=env_float("RECOVER_AFTER"))
    print(f"virtual node {node} ({vn.tier}) up, capacity {vn.ra.ledger.capacity.tolist()}", flush=True)
    last = None
    while True:
        s = vn.tick()
        if s != last:
            print(f"{time.strftime('%H:%M:%S')} state={s}", flush=True)
            last = s
        time.sleep(1.0)


if __name__ == "__main__":
    main()
