"""Kubernetes deployment validation: actual Kubernetes experiments (Docker Desktop, kind provisioning). EXPLORATORY measurements.

World A (water-tank plant + Physical Edge with safety filter) runs on the HOST and talks to the in-cluster
broker through `kubectl port-forward`; World B (broker, node agents, relocatable app service) runs in the
cluster. All times are wall-clock on the development workstation.

K1  fresh deployment of the app service: apply -> pod Ready -> first announce
K2  in-cluster MQTT + 2PC latency (probe Job, no port-forward)
K3  host -> cluster 2PC latency (through port-forward)
K4  service relocation edge <-> fog (nodeSelector patch), break-before-make with ownership fencing
K5  replication: owner pod deleted; failover to hot standby (replicas=2) vs reschedule (replicas=1)
K6  node-agent pod deleted -> in-memory ledger lost -> detection and reconciliation of holdings
K7  worker drain of the node hosting the app service -> rescheduling (node uncordoned afterwards)
"""
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ncp_paths  # noqa: E402
from mas import TxClient  # noqa: E402
from mqtt_communication import Envelope, MqttTransport, Topics  # noqa: E402
from physical_edge_simulator import Mode, PhysicalEdge  # noqa: E402
from physical_world_simulator import WaterTank  # noqa: E402

NS = "ncp-osmosis"
PF_PORT = 18831
OUT = ncp_paths.ROOT / "results" / "kubernetes_validation"
LOG = []


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.append(line)


def kc(*args, check=True, timeout=300):
    r = subprocess.run(["kubectl", "-n", NS, *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def pods(selector):
    out = json.loads(kc("get", "pods", "-l", selector, "-o", "json"))
    return [{"name": p["metadata"]["name"], "node": p["spec"].get("nodeName"), "phase": p["status"].get("phase"),
             "deleting": "deletionTimestamp" in p["metadata"],
             "ready": any(c["type"] == "Ready" and c["status"] == "True" for c in p["status"].get("conditions", []))}
            for p in out["items"]]


def node_tier():
    out = json.loads(subprocess.run(["kubectl", "get", "nodes", "-o", "json"], capture_output=True, text=True).stdout)
    return {n["metadata"]["name"]: n["metadata"]["labels"].get("ncp/tier") for n in out["items"]}


class Harness:
    """Host side: Physical Edge (World A) + observer/orchestrator over the port-forwarded broker."""

    def __init__(self, speed=5.0):
        self.speed = speed
        self.c_edge = MqttTransport(f"pe-{uuid.uuid4().hex[:5]}", "localhost", PF_PORT)
        self.c_orch = MqttTransport(f"orch-{uuid.uuid4().hex[:5]}", "localhost", PF_PORT)
        assert self.c_edge.start(10) and self.c_orch.start(10)
        self.plant = WaterTank(env_id="tank1", seed=11)
        self.edge = PhysicalEdge("water_tank", self.plant, self.c_edge, period=1.0, mode=Mode.LOCAL)
        self.epoch = 0
        self.ann = {}                  # service_id -> (last wall time, node, active)
        self.cmds = {}                 # msg_id -> (wall, sender, epoch)
        self.acc = []                  # (wall, sender, epoch) accepted commands
        self.lock = threading.Lock()
        self.c_orch.subscribe("osmosis/tank1/service/announce", self._on_ann)
        self.c_orch.subscribe(Topics.actuator_cmd("tank1"), self._on_cmd)
        self.c_orch.subscribe(Topics.actuator_ack("tank1"), self._on_ack)
        self.stop = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        time.sleep(0.5)
        self.th.start()

    def _on_ann(self, t, e):
        with self.lock:
            self.ann[e.payload["service_id"]] = (time.time(), e.payload["node"], e.payload["active"])

    def _on_cmd(self, t, e):
        with self.lock:
            self.cmds[e.msg_id] = (time.time(), e.sender, e.epoch)

    def _on_ack(self, t, e):
        with self.lock:
            c = self.cmds.get(e.payload["cmd_msg_id"])
            if c and e.payload["accepted"]:
                self.acc.append((time.time(), c[1], c[2]))

    def _loop(self):
        while not self.stop:
            self.edge.tick()
            time.sleep(1.0 / self.speed)

    def grant(self, owner, mode):
        self.epoch += 1
        self.c_orch.publish("osmosis/tank1/ownership",
                            Envelope(sender="orchestrator", seq=self.epoch, timestamp=time.time(), epoch=self.epoch,
                                     payload={"owner": owner, "mode": mode.value}))
        return time.time()

    def new_services(self, known, tier=None, max_age=1.5):
        tiers = node_tier()
        return [sv for sv, v in self.alive_services(max_age).items()
                if sv not in known and (tier is None or tiers.get(v[1]) == tier)]

    def alive_services(self, max_age=1.5):
        now = time.time()
        with self.lock:
            return {s: v for s, v in self.ann.items() if now - v[0] <= max_age}

    def wait(self, pred, timeout=180.0, poll=0.05):
        t_end = time.time() + timeout
        while time.time() < t_end:
            r = pred()
            if r:
                return r
            time.sleep(poll)
        raise TimeoutError

    def first_accept_from(self, sender, after):
        with self.lock:
            xs = [t for t, s, _ in self.acc if s == sender and t >= after]
        return min(xs) if xs else None

    def accepted_from_after(self, sender, after):
        with self.lock:
            return sum(1 for t, s, _ in self.acc if s == sender and t > after)

    def counters(self):
        return dict(self.edge.counters)

    def close(self):
        self.stop = True
        self.th.join(timeout=5)
        self.c_edge.stop(); self.c_orch.stop()


def grant_to_running(h, exclude=()):
    svc = h.wait(lambda: next((s for s in h.alive_services() if s not in exclude), None))
    t = h.grant(svc, Mode.VIRTUAL_EDGE)
    acc = h.wait(lambda: h.first_accept_from(svc, t), timeout=30)
    return svc, t, acc


def k1_deploy(h):
    kc("delete", "deployment", "app-tank1", "--ignore-not-found", "--wait=true")
    time.sleep(2)
    t0 = time.time()
    subprocess.run(["kubectl", "apply", "-f", str(ncp_paths.ROOT / "kubernetes" / "app-service.yaml")], check=True,
                   capture_output=True)
    kc("rollout", "status", "deployment/app-tank1", "--timeout=180s")
    t_ready = time.time()
    svc = h.wait(lambda: next(iter(h.alive_services()), None))
    t_ann = time.time()
    svc, t_g, t_acc = grant_to_running(h)
    node = h.alive_services()[svc][1]
    return {"apply_to_ready_s": t_ready - t0, "apply_to_announce_s": t_ann - t0, "grant_to_first_accepted_s": t_acc - t_g,
            "pod": svc, "node": node, "tier": node_tier().get(node)}


def k2_probe():
    kc("delete", "job", "probe-2pc", "--ignore-not-found", "--wait=true")
    subprocess.run(["kubectl", "apply", "-f", str(ncp_paths.ROOT / "kubernetes" / "probe-job.yaml")], check=True,
                   capture_output=True)
    kc("wait", "--for=condition=complete", "job/probe-2pc", "--timeout=300s", timeout=320)
    logs = kc("logs", "job/probe-2pc")
    res = json.loads(next(l for l in logs.splitlines() if l.startswith("PROBE_RESULT "))[13:])
    summ = {k: {"read_ms_median": 1e3 * float(np.median(res["read"][k])), "read_ms_p95": 1e3 * float(np.quantile(res["read"][k], 0.95)),
                "tx2pc_ms_median": 1e3 * float(np.median(res["tx2pc"][k])), "tx2pc_ms_p95": 1e3 * float(np.quantile(res["tx2pc"][k], 0.95)),
                "n": len(res["tx2pc"][k])} for k in res["read"]}
    return {"probe_node": res["node"], "failures": res["failures"], "per_node": summ}


def k3_host_2pc(n=20):
    c = MqttTransport(f"h2pc-{uuid.uuid4().hex[:5]}", "localhost", PF_PORT)
    assert c.start(10)
    tx = TxClient(f"h2pc-{uuid.uuid4().hex[:5]}", c, time.monotonic, lambda: time.sleep(0.0005), timeout=5)
    time.sleep(0.5)
    xs = {k: [] for k in ("ve1", "vf1")}
    for i in range(n):
        for k in xs:
            v = tx.read_versions([k])
            t0 = time.perf_counter()
            ok, _ = tx.execute({k: {f"h{i}": [0.1, 0.1, 0.05]}}, v)
            xs[k].append(time.perf_counter() - t0)
            tx.execute({k: {f"h{i}": [-0.1, -0.1, -0.05]}}, tx.read_versions([k]))
    c.stop()
    return {k: {"tx2pc_ms_median": 1e3 * float(np.median(v)), "tx2pc_ms_p95": 1e3 * float(np.quantile(v, 0.95))} for k, v in xs.items()}


def k4_relocation(h, n=5):
    rows = []
    tiers = ["fog", "edge"] * n
    for k, tier in enumerate(tiers[:2 * n]):
        known = set(h.ann)                                         # every pod ever seen: never "new"
        old = next(iter(h.alive_services()))
        c0 = h.counters()
        t0 = h.grant(f"pe-tank1", Mode.LOCAL)                       # break-before-make: edge local first
        kc("patch", "deployment", "app-tank1", "--type=merge", "-p",
           json.dumps({"spec": {"template": {"spec": {"nodeSelector": {"ncp/tier": tier}}}}}))
        new = h.wait(lambda: next(iter(h.new_services(known, tier)), None))
        t_ann = time.time()
        t_g = h.grant(new, Mode.VIRTUAL_EDGE)
        t_acc = h.wait(lambda: h.first_accept_from(new, t_g), timeout=30)
        kc("rollout", "status", "deployment/app-tank1", "--timeout=180s")
        time.sleep(1.0)
        c1 = h.counters()
        node = h.ann[new][1]
        rows.append({"to_tier": tier, "node": node, "node_tier": node_tier().get(node),
                     "patch_to_new_announce_s": t_ann - t0, "grant_to_first_accepted_s": t_acc - t_g,
                     "control_gap_s": t_acc - t0, "old_accepted_after_grant": h.accepted_from_after(old, t_g),
                     "local_steps_during": c1["local_steps"] - c0["local_steps"],
                     "fallback_steps_during": c1["fallback_steps"] - c0["fallback_steps"]})
        log(f"K4 relocation -> {tier}: gap {rows[-1]['control_gap_s']:.2f}s node {node}")
    return rows


def k5_failover(h, replicas, n=5):
    kc("scale", "deployment", "app-tank1", f"--replicas={replicas}")
    kc("rollout", "status", "deployment/app-tank1", "--timeout=180s")
    h.wait(lambda: len(h.alive_services()) >= replicas)
    rows = []
    for k in range(n):
        owner = None
        for cand in list(h.alive_services()):              # owner = a pod that demonstrably controls
            t_g0 = h.grant(cand, Mode.VIRTUAL_EDGE)
            try:
                h.wait(lambda: h.first_accept_from(cand, t_g0), timeout=10)
                owner = cand
                break
            except TimeoutError:
                log(f"K5 candidate {cand} did not take control within 10 s; trying another")
        if owner is None:
            raise RuntimeError("no pod took control")
        c0 = h.counters()
        known = set(h.ann)
        standby = [sv for sv in h.alive_services() if sv != owner]
        t_kill = time.time()
        kc("delete", "pod", owner, "--wait=false")
        # detection: owner's announcements stop (heartbeat timeout 1.5 s)
        h.wait(lambda: owner not in h.alive_services(max_age=1.5), timeout=60)
        t_det = time.time()
        h.grant(f"pe-tank1", Mode.LOCAL)
        if replicas > 1:   # hot standby: an already-running replica other than the killed owner
            new = h.wait(lambda: next((sv for sv in standby if sv in h.alive_services()), None), timeout=240)
        else:              # reschedule: a pod never seen before the kill
            new = h.wait(lambda: next(iter(h.new_services(known)), None), timeout=240)
        t_g = h.grant(new, Mode.VIRTUAL_EDGE)
        t_acc = h.wait(lambda: h.first_accept_from(new, t_g), timeout=30)
        c1 = h.counters()
        rows.append({"replicas": replicas, "detect_s": t_det - t_kill, "kill_to_control_restored_s": t_acc - t_kill,
                     "local_or_fallback_steps": (c1["local_steps"] - c0["local_steps"]) + (c1["fallback_steps"] - c0["fallback_steps"]),
                     "killed_pod_accepted_after_regrant": h.accepted_from_after(owner, t_g)})
        log(f"K5 replicas={replicas}: restored {rows[-1]['kill_to_control_restored_s']:.2f}s")
        kc("rollout", "status", "deployment/app-tank1", "--timeout=180s")
        h.wait(lambda: len(h.alive_services()) >= replicas, timeout=240)
        time.sleep(2)
    return rows


def k6_ledger_loss(n=3):
    c = MqttTransport(f"k6-{uuid.uuid4().hex[:5]}", "localhost", PF_PORT)
    assert c.start(10)
    tx = TxClient(f"k6-{uuid.uuid4().hex[:5]}", c, time.monotonic, lambda: time.sleep(0.001), timeout=3)
    time.sleep(0.5)
    rows = []
    held = {f"agent{i}": [1.0, 1.0, 0.5] for i in range(3)}
    for k in range(n):
        v = tx.read_versions(["vf1"])
        ok, why = tx.execute({"vf1": held}, v)
        assert ok, why
        v_before = tx.read_versions(["vf1"])["vf1"]
        pod = [x for x in pods("ncp/node=vf1") if not x["deleting"]][0]["name"]
        t0 = time.time()
        kc("delete", "pod", pod, "--wait=false")
        # detection: version regression on read (ledger restarted empty)
        def regressed():
            r = tx.read_versions(["vf1"])
            return r is not None and r["vf1"] < v_before
        t_det_v = None
        while time.time() - t0 < 240:
            if regressed():
                t_det_v = time.time()
                break
            time.sleep(0.2)
        v = tx.read_versions(["vf1"])
        ok, why = tx.execute({"vf1": held}, v)                  # reconciliation from the agents' placements
        t_rec = time.time()
        rows.append({"detect_s": None if t_det_v is None else t_det_v - t0, "reconciled_s": t_rec - t0,
                     "reconcile_ok": ok})
        log(f"K6 vf1 ledger loss: reconciled after {t_rec - t0:.2f}s ok={ok}")
        v = tx.read_versions(["vf1"])
        tx.execute({"vf1": {a: [-x for x in d] for a, d in held.items()}}, v)
    c.stop()
    return rows


def k7_drain(h):
    pod = [p for p in pods("ncp/object=tank1") if not p["deleting"]][0]
    node = pod["node"]
    if any(p["node"] == node for p in pods("app=mosquitto")):
        return {"skipped": True, "reason": f"app pod shares node {node} with the broker (port-forward would break)"}
    others = [q["metadata"]["name"] for q in json.loads(kc("get", "pods", "-o", "json"))["items"]
              if q["spec"].get("nodeName") == node]
    old = next(iter(h.alive_services()))
    h.grant(old, Mode.VIRTUAL_EDGE)
    time.sleep(2)
    known = set(h.ann)
    t0 = time.time()
    r = subprocess.run(["kubectl", "drain", node, "--ignore-daemonsets", "--delete-emptydir-data", "--timeout=180s"],
                       capture_output=True, text=True, timeout=240)
    t_drained = time.time()
    h.wait(lambda: old not in h.alive_services(max_age=1.5), timeout=60)
    h.grant("pe-tank1", Mode.LOCAL)
    new = h.wait(lambda: next(iter(h.new_services(known)), None), timeout=240)
    t_g = h.grant(new, Mode.VIRTUAL_EDGE)
    t_acc = h.wait(lambda: h.first_accept_from(new, t_g), timeout=30)
    newnode = h.alive_services()[new][1]
    subprocess.run(["kubectl", "uncordon", node], capture_output=True, text=True)
    return {"drained_node": node, "pods_on_node": others, "drain_rc": r.returncode, "drain_s": t_drained - t0,
            "drain_to_control_restored_s": t_acc - t0, "new_node": newnode, "new_node_tier": node_tier().get(newnode),
            "uncordoned": True}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="K1,K2,K3,K4,K5,K6,K7")
    only = set(ap.parse_args().only.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    pf = subprocess.Popen(["kubectl", "-n", NS, "port-forward", "svc/mosquitto", f"{PF_PORT}:1883"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    time.sleep(3)
    res = {"cluster": {"context": subprocess.run(["kubectl", "config", "current-context"], capture_output=True, text=True).stdout.strip(),
                       "nodes": node_tier(),
                       "server_version": json.loads(subprocess.run(["kubectl", "version", "-o", "json"], capture_output=True, text=True).stdout).get("serverVersion", {}).get("gitVersion")},
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    h = Harness()
    try:
        if "K1" in only:
            res["K1_deploy"] = k1_deploy(h); log(f"K1 {res['K1_deploy']}")
        else:                                               # attach to the running app service
            h.wait(lambda: len(h.alive_services()) >= 1, timeout=60)
        if "K2" in only:
            res["K2_incluster_2pc"] = k2_probe(); log(f"K2 {res['K2_incluster_2pc']['per_node']}")
        if "K3" in only:
            res["K3_host_2pc_portforward"] = k3_host_2pc(); log(f"K3 {res['K3_host_2pc_portforward']}")
        if "K4" in only:
            res["K4_relocation"] = k4_relocation(h)
        if "K5" in only:
            res["K5_failover_replicas2"] = k5_failover(h, 2)
            res["K5_failover_replicas1"] = k5_failover(h, 1)
        if "K6" in only:
            res["K6_ledger_loss"] = k6_ledger_loss()
        if "K7" in only:
            res["K7_drain"] = k7_drain(h); log(f"K7 {res['K7_drain']}")
        res["edge_counters_total"] = h.counters()
        res["edge_validation"] = dict(h.edge.validator.stats)
        res["plant_violations"] = dict(h.plant.violations())
    finally:
        h.close()
        pf.terminate()
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        f = OUT / "k8s_results.json"
        prev = json.loads(f.read_text()) if f.exists() and only != {"K1", "K2", "K3", "K4", "K5", "K6", "K7"} else {}
        prev.update(res)
        f.write_text(json.dumps(prev, indent=1, default=str))
        (OUT / "k8s_log.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
