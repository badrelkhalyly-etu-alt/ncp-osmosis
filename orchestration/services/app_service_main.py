"""Container entrypoint: relocatable application-controller service (World B) for one physical object.

The pod announces itself on osmosis/{obj}/service/announce (service id = pod name) and listens to
osmosis/{obj}/ownership. It controls (publishes commands) ONLY while it is the granted owner, stamping its
commands with the granted epoch; the Physical Edge (World A, outside the cluster) rejects everything else.
Environment: OBJECT_ID, SYSTEM, PERIOD, MQTT_HOST, MQTT_PORT, NODE_NAME (downward API), HOSTNAME.
"""
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402,F401
from mqtt_communication import Envelope, MqttTransport  # noqa: E402
from physical_edge_simulator import RemoteAppService  # noqa: E402


def _sigterm(signum, frame):
    # PID 1 in a container has no default SIGTERM action: exit explicitly so that Kubernetes does not
    # wait for the whole grace period (otherwise old and new ledger owners coexist; Kubernetes deployment validation K6).
    sys.exit(0)


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    obj, system = os.environ["OBJECT_ID"], os.environ["SYSTEM"]
    sid = os.environ.get("HOSTNAME", "svc")
    node = os.environ.get("NODE_NAME", "?")
    t = MqttTransport(f"svc-{sid}", os.environ.get("MQTT_HOST", "localhost"), int(os.environ.get("MQTT_PORT", "1883")))
    while not t.start(5.0):
        print("waiting for broker...", flush=True)
    svc = RemoteAppService(sid, system, obj, t, float(os.environ.get("PERIOD", "1.0")), epoch=0)
    svc.active = False

    def on_own(topic, env):
        mine = env.payload.get("owner") == sid
        svc.epoch = env.epoch if mine else svc.epoch
        svc.active = mine
        print(f"{time.time():.3f} ownership epoch={env.epoch} owner={env.payload.get('owner')} active={mine}", flush=True)
    t.subscribe(f"osmosis/{obj}/ownership", on_own)
    seq = 0
    while True:
        seq += 1
        t.publish(f"osmosis/{obj}/service/announce",
                  Envelope(sender=sid, seq=seq, timestamp=time.time(), object_id=obj,
                           payload={"service_id": sid, "node": node, "active": svc.active, "epoch": svc.epoch}))
        time.sleep(0.5)


if __name__ == "__main__":
    main()
