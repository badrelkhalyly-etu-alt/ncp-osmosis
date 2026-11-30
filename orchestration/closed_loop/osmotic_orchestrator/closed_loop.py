"""integration study: complete NCP-Osmosis closed loop (two worlds, one simulated clock).

WORLD A (never migrates): plant emulators, sensors, Physical Edge with local app controller and the
NON-MIGRATABLE safety filter, LOCAL/VE/VF modes, fencing-token command validation.
WORLD B: Digital Twin owner replicas (forecaster P04 by default; any physical prediction benchmark predictor pluggable), Resource
Agents with authoritative VectorLedgers, remote application services on virtual nodes (per-node latency via
LatencyLink), and the decision engine:
  * every T_epoch: FPIDE snapshot from the latest twin predictions (forecast age taken into account by
    pioP.admissible v2), PIOP, admissible sets, RiskInstance -> placement method:
      local     all agents on their Physical Edge (no offloading)
      static_ve / static_vf  fixed remote tier when admissible, else PE
      B01       original theta-weighted game              B03  R1 (risk-aware game + exchanges)
      B05       R1 + R3 headroom (consensus = exact mean, lossless)   B07  priority greedy
    with `distributed=True` the B03 decision is executed by the distributed coordination study protocol (leader + Nash agents +
    2PC) over the same bus; otherwise the centralised solver (shown equivalent in distributed coordination study) and a 2PC commit.
  * migration = break-before-make: old service deactivated, Physical Edge switched to LOCAL under a new
    ownership epoch, new service activated after T_mig with checkpoint restore and a higher epoch.
  * between epochs: an emergency prediction for a remotely controlled object triggers an immediate LOCAL
    fallback and ledger release (FPIDE invalidation).
Synthetic infrastructure parameters are configuration, not measurements.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import ncp_paths
from digital_twin_engine import DigitalTwinService, ForecastModel
from mas import EpochLeader, NashAgent, ResourceAgent, TxClient, snapshot_payload
from mqtt_communication import Envelope, InMemoryBus, LatencyLink
from nash_engine.risk_game import RiskInstance, run_b01, run_greedy, run_r1
from ncp_osmosis.pioP import SYSTEM_RISK, PIOPConfig, admissible, pressure
from ncp_osmosis.reservation_r3 import R3Config, aggregate_exact, headroom, local_contributions
from physical_edge_simulator import Mode, PhysicalEdge, RemoteAppService
from physical_world_simulator import datasets as DS
from physical_world_simulator.environments import REGISTRY

TIERS = ("PE", "VE", "VF")
DEMAND = {"water_tank": [0.6, 0.8, 0.3], "dc_motor": [1.2, 1.0, 0.6], "thermal_process": [0.8, 1.2, 0.4],
          "hvac": [0.5, 0.8, 0.3]}
WORKLOAD = {"water_tank": 0.3, "dc_motor": 0.7, "thermal_process": 0.5, "hvac": 0.4}


@dataclass
class NodeSpec:
    node_id: str
    tier: str              # VE | VF
    rtt: float             # round-trip network + processing latency [s]
    capacity: tuple        # cpu, ram, bw
    t_mig: float           # migration time to this node [s]


DEFAULT_NODES = (NodeSpec("ve1", "VE", 0.02, (2.0, 2.5, 1.2), 3.0), NodeSpec("ve2", "VE", 0.02, (2.0, 2.5, 1.2), 3.0),
                 NodeSpec("vf1", "VF", 0.25, (12.0, 16.0, 8.0), 10.0))


def make_plant(system: str, regime: str, seed: int, duration: float, env_id: str, dist_mult: float | None = None):
    """Plant with the dataset generator's parameter sampling and disturbance/fault events (no OU).
    Only the regime's PARAMETER settings apply here (B/D: +-20 % parameters); its sensor settings (noise,
    missing data, delay) are not used because the Physical Edge has its own sensor models. `dist_mult`
    scales the disturbance-event magnitudes (dataset default 1.0)."""
    spec = DS.SYSTEMS[system]
    cfg = DS.regime_config(regime, False)
    if dist_mult is not None:
        cfg["dist_mult"] = dist_mult
    rng = np.random.default_rng(seed)
    cls = REGISTRY[system]
    p_nom = cls.default_params(cls.__new__(cls))
    p_true, _ = DS._sample_params(spec, p_nom, cfg, rng)
    events = DS._disturbance_events(spec, rng, cfg, duration)
    return cls(env_id, params=p_true, seed=seed, events=events)


@dataclass
class LoopConfig:
    objects: tuple = (("tank1", "water_tank"), ("tank2", "water_tank"), ("motor1", "dc_motor"),
                      ("motor2", "dc_motor"), ("proc1", "thermal_process"), ("proc2", "thermal_process"))
    regime: str = "B"
    dist_mult: float = 1.0
    duration: float = 1200.0
    dt: float = 0.05
    t_epoch: float = 20.0
    method: str = "B03"
    distributed: bool = False
    predictor: str = "P04"
    seed: int = 0
    nodes: tuple = DEFAULT_NODES
    base_delay: float = 0.002
    max_forecast_age: float = 30.0
    r3: R3Config = field(default_factory=lambda: R3Config(z=1.0, h_max=0.5))
    node_failure: tuple | None = None      # (node_id, t_fail): node dies (services stop answering)
    piop: PIOPConfig = field(default_factory=PIOPConfig)


class ClosedLoop:
    def __init__(self, cfg: LoopConfig):
        self.cfg = cfg
        self.bus = InMemoryBus(seed=cfg.seed, delay=cfg.base_delay)
        self.clock = lambda: self.bus.now
        self.pump = lambda: self.bus.advance(self.bus.now + 0.001)
        self.nodes = list(cfg.nodes)
        self.ras = {n.node_id: ResourceAgent(n.node_id, n.capacity, self.bus, self.clock) for n in self.nodes}
        self.tx = TxClient("orchestrator", self.bus, self.clock, self.pump, timeout=1.0)
        self.objs = []
        for k, (oid, system) in enumerate(cfg.objects):
            plant = make_plant(system, cfg.regime, 10_000 * cfg.seed + k, cfg.duration, oid, cfg.dist_mult)
            Tc = DS.SYSTEMS[system].Tc
            edge = PhysicalEdge(system, plant, self.bus, period=Tc, mode=Mode.LOCAL, telemetry_always=True)
            mp = ncp_paths.ROOT / "digital_twins" / "models" / "dt" / f"{system}_{cfg.predictor}.pkl"
            fm = ForecastModel.load(mp)
            twin = DigitalTwinService(oid, system, fm, LatencyLink(self.bus, 0.25), f"dt-{oid}", owner=True, epoch=1)
            self.objs.append({"id": oid, "system": system, "plant": plant, "edge": edge, "twin": twin, "Tc": Tc,
                              "tier_node": None, "own_epoch": 0, "service": None, "pending": None,
                              "pred": None, "D_ctl": min(SYSTEM_RISK[system].D_ctl, edge.max_cmd_age)})
            self.bus.subscribe(f"twin/{oid}/prediction", self._on_pred(k))
        self.metrics = {"epochs": 0, "migrations": 0, "emergency_fallbacks": 0, "decision_ms": [], "commit_failures": 0,
                        "exchanges": 0, "placements": [], "violations_steps": 0, "node_failures": 0}
        self.failed_nodes: set = set()

    # ------------------------------------------------------------------ twin predictions / emergencies
    def _on_pred(self, k):
        def cb(topic, env):
            o = self.objs[k]
            o["pred"] = env.payload
            if env.payload.get("emergency") and o["tier_node"] is not None:
                self._fallback_local(k, reason="emergency")
        return cb

    def _grant(self, k, owner, mode):
        o = self.objs[k]
        o["own_epoch"] += 1
        self.bus.publish(f"osmosis/{o['id']}/ownership",
                         Envelope(sender="orchestrator", payload={"owner": owner, "mode": mode.value},
                                  timestamp=self.clock(), seq=o["own_epoch"], epoch=o["own_epoch"]))
        return o["own_epoch"]

    def _release(self, k):
        o = self.objs[k]
        if o["tier_node"] is None:
            return True
        v = self.tx.read_versions([o["tier_node"]])
        ok, _ = self.tx.execute({o["tier_node"]: {o["id"]: (-np.array(DEMAND[o["system"]])).tolist()}}, v) if v else (False, "")
        if not ok:
            self.metrics["commit_failures"] += 1
        return ok

    def _fallback_local(self, k, reason):
        o = self.objs[k]
        if o["service"] is not None:
            o["service"].active = False
        o["pending"] = None
        self._grant(k, f"pe-{o['id']}", Mode.LOCAL)
        self._release(k)
        o["tier_node"], o["service"] = None, None
        if reason == "emergency":
            self.metrics["emergency_fallbacks"] += 1

    # ------------------------------------------------------------------ epoch decision
    def _instance(self, now):
        objs, nodes = self.objs, self.nodes
        N, K = len(objs), len(nodes)
        tier_lat = {"VE": min(n.rtt for n in nodes if n.tier == "VE"), "VF": min(n.rtt for n in nodes if n.tier == "VF")}
        tier_mig = {"VE": min(n.t_mig for n in nodes if n.tier == "VE"), "VF": min(n.t_mig for n in nodes if n.tier == "VF")}
        pi, D, T_lo, adm_rows = [], [], [], []
        for o in objs:
            sr = SYSTEM_RISK[o["system"]]
            p = o["pred"]
            cur = "PE" if o["tier_node"] is None else next(n.tier for n in nodes if n.node_id == o["tier_node"])
            if p is None:                                           # no forecast yet: fail-safe local
                pi.append(0.05); D.append(o["D_ctl"]); T_lo.append(0.0)
                adm_rows.append(np.r_[True, np.zeros(K, bool)])
                continue
            Tl = np.inf if p["T_lo"] is None else p["T_lo"]
            Dv = min(p["D"], o["D_ctl"])
            lat = 0.0 if cur == "PE" else tier_lat[cur]
            c = {"T_lo": np.array([Tl]), "D": np.array([Dv]), "emergency": np.array([p["emergency"]]),
                 "R": np.array([p["R"]]), "U": np.array([p["U"]]), "W": np.array([WORKLOAD[o["system"]]]),
                 "Q": np.array([min(lat / max(Dv, 1e-9), 1.0) if Dv > 0 else 1.0])}
            Pi = float(pressure(c, self.cfg.piop)[0])
            age = max(now - p["issued_at"], 0.0)
            a = admissible(c, sr, tier_lat, tier_mig, current=np.array([cur]), age=age, max_age=self.cfg.max_forecast_age)
            row = np.r_[True, [bool(a[n.tier][0]) and n.node_id not in self.failed_nodes for n in nodes]]
            pi.append(max(Pi, 0.05)); D.append(max(Dv, 1e-3)); T_lo.append(Tl - age); adm_rows.append(row)
        d = np.array([DEMAND[o["system"]] for o in objs], float)
        Dv = np.array(D)
        net = np.array([[n.rtt for n in nodes] for _ in objs])
        ref = np.array([0 if o["tier_node"] is None else 1 + [n.node_id for n in nodes].index(o["tier_node"])
                        for o in objs])
        E = np.c_[np.full(N, 0.6), np.full((N, K), 0.3)]                 # edge CPU energy vs offload (normalised)
        S = np.c_[np.full(N, 0.4), [[0.2 if n.tier == "VE" else 0.05 for n in nodes] for _ in objs]]  # twin on VF
        T_mig = np.c_[np.full(N, 0.5), [[n.t_mig for n in nodes] for _ in objs]]
        L_pe = 0.6 * Dv                                                   # degraded local processing
        return RiskInstance(pi=np.array(pi), D=Dv, d=d, L_pe=L_pe, net=net, b=np.full(K, 0.002), m=np.full(K, 0.001),
                            C=np.array([n.capacity for n in nodes], float), E=E, S=S, T_mig=T_mig, ref=ref,
                            T_lo=np.array(T_lo), T_guard=1.0, adm_ext=np.array(adm_rows), mu=0.1)

    def _decide(self, inst, now):
        m = self.cfg.method
        K = len(self.nodes)
        if m == "local":
            return inst.all_local(), 0
        if m in ("static_ve", "static_vf"):
            tier = "VE" if m == "static_ve" else "VF"
            p = inst.all_local()
            for i in range(inst.N):
                for k, n in enumerate(self.nodes):
                    q = p.copy(); q[i] = k + 1
                    if n.tier == tier and inst.adm[i, k + 1] and inst.feasible(q)[0]:
                        p = q
                        break
            return p, 0
        if m == "B01":
            return run_b01(inst).profile, 0
        if m == "B07":
            return run_greedy(inst, "priority").profile, 0
        if m == "B05":
            on_fast = np.isin(inst.ref, [k + 1 for k, n in enumerate(self.nodes) if n.tier == "VE"])
            pr = np.clip(inst.pi, 0, 1)                                   # pressure as a proxy probability
            x, v, s = local_contributions(pr * (inst.pi > 0.5), inst.d, on_fast)
            M, V = aggregate_exact(x, v, s, self.cfg.r3.rho)
            fast = [k for k, n in enumerate(self.nodes) if n.tier == "VE"]
            Hf = headroom(M, V, inst.C[fast], np.zeros_like(inst.C[fast]), self.cfg.r3)
            Hd = np.zeros_like(inst.C); Hd[fast] = Hf
            l_ne = inst.loads(inst.ref[None], mask_agents=(inst.pi <= 0.5).astype(float))[0]
            Hd = np.minimum(Hd, np.maximum(inst.C - l_ne, 0))
            fields = {f: getattr(inst, f) for f in inst.__dataclass_fields__}
            fields.update(Hd=Hd, eligible=inst.pi > 0.5)
            inst = RiskInstance(**fields)
        if self.cfg.distributed and m == "B03":
            return self._decide_distributed(inst, now)
        r = run_r1(inst, start=inst.ref)
        return r.profile, r.exchanges

    def _decide_distributed(self, inst, now):
        e = self.metrics["epochs"] + 1
        agents = [o["id"] for o in self.objs]
        nodes = [n.node_id for n in self.nodes]
        if not hasattr(self, "_nash"):
            self._nash = [NashAgent(i, a, self.bus, self.clock, self.pump) for i, a in enumerate(agents)]
            self._leader = EpochLeader("leader", self.bus, self.clock, self.pump, len(agents), agents)
        out = self._leader.run(snapshot_payload(inst, e, nodes, agents))
        self._committed_by_protocol = True
        return np.array(out["profile"]), out["exchanges"]

    def _apply(self, p_new, now):
        """Commit the whole placement change of the epoch as ONE atomic multi-node 2PC transaction (net
        deltas per node: releases and acquisitions together), then actuate break-before-make migrations.
        Per-object sequential commits would transiently violate capacity when objects swap nodes."""
        nodes = self.nodes
        committed = getattr(self, "_committed_by_protocol", False)
        self._committed_by_protocol = False
        changes = []
        for k, o in enumerate(self.objs):
            new_node = None if p_new[k] == 0 else nodes[p_new[k] - 1].node_id
            if new_node != o["tier_node"]:
                changes.append((k, new_node))
        if not changes:
            return
        if not committed:
            deltas = {}
            for k, new_node in changes:
                o = self.objs[k]
                if o["tier_node"] is not None:
                    deltas.setdefault(o["tier_node"], {})[o["id"]] = (-np.array(DEMAND[o["system"]])).tolist()
                if new_node is not None:
                    deltas.setdefault(new_node, {})[o["id"]] = list(DEMAND[o["system"]])
            v = self.tx.read_versions(sorted(deltas))
            ok, _ = self.tx.execute(deltas, v) if v else (False, "no_versions")
            if not ok:
                self.metrics["commit_failures"] += 1           # epoch keeps the reference placement (FPIDE)
                return
        for k, new_node in changes:
            o = self.objs[k]
            self.metrics["migrations"] += 1
            if o["service"] is not None:                          # break-before-make
                o["service"].active = False
            o["service"] = None
            self._grant(k, f"pe-{o['id']}", Mode.LOCAL)
            o["tier_node"] = new_node
            o["pending"] = None
            if new_node is not None:
                ns = nodes[p_new[k] - 1]
                o["pending"] = (now + ns.t_mig, ns)

    def _activate_pending(self, now):
        for k, o in enumerate(self.objs):
            if o["pending"] is None or now < o["pending"][0]:
                continue
            ns = o["pending"][1]
            o["pending"] = None
            if ns.node_id in self.failed_nodes:
                self._fallback_local(k, reason="node_failed")
                continue
            sid = f"svc-{o['id']}-{ns.node_id}-{o['own_epoch'] + 1}"
            ep = o["own_epoch"] + 1
            svc = RemoteAppService(sid, o["system"], o["id"], LatencyLink(self.bus, ns.rtt), o["Tc"], epoch=ep)
            svc.app.set_state(o["edge"].app.get_state())         # checkpoint restore from the local controller
            o["service"] = svc
            self._grant(k, sid, Mode.VIRTUAL_EDGE if ns.tier == "VE" else Mode.VIRTUAL_FOG)

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        cfg = self.cfg
        n_steps = int(round(cfg.duration / cfg.dt))
        next_epoch = cfg.t_epoch
        t_wall = time.perf_counter()
        for s in range(n_steps):
            t = s * cfg.dt
            self.bus.advance(t)
            if cfg.node_failure and not self.failed_nodes and t >= cfg.node_failure[1]:
                self._fail_node(cfg.node_failure[0])
            self._activate_pending(t)
            if t + 1e-9 >= next_epoch:
                next_epoch += cfg.t_epoch
                t0 = time.perf_counter()
                inst = self._instance(t)
                p, nex = self._decide(inst, t)
                self._apply(p, t)
                self.metrics["decision_ms"].append(1e3 * (time.perf_counter() - t0))
                self.metrics["epochs"] += 1
                self.metrics["exchanges"] += nex
                self.metrics["placements"].append([TIERS[0] if x == 0 else self.nodes[x - 1].tier for x in p])
            for o in self.objs:
                if abs((t / o["Tc"]) - round(t / o["Tc"])) < 1e-6:
                    rec = o["edge"].tick()
                    self.metrics["violations_steps"] += int(rec["violation"])
        return self.summary(time.perf_counter() - t_wall)

    def _fail_node(self, node_id):
        self.failed_nodes.add(node_id)
        self.ras[node_id].fail()
        self.metrics["node_failures"] += 1
        for k, o in enumerate(self.objs):
            if o["tier_node"] == node_id:
                if o["service"] is not None:
                    o["service"].active = False                  # crash-stop: commands stop arriving
                o["service"] = None                              # edge falls back on stale commands (World A)
                o["pending"] = None
                o["tier_node"] = None
                self._grant(k, f"pe-{o['id']}", Mode.LOCAL)      # heartbeat-loss detection (assumed immediate)

    def summary(self, wall):
        per = {}
        for o in self.objs:
            e = o["edge"]
            per[o["id"]] = {"system": o["system"], **e.counters, "energy_j": e.energy.energy_j,
                            "violations": dict(o["plant"].violations()),
                            "cmd_validation": dict(e.validator.stats),
                            "forecasts": o["twin"].stats["forecasts"],
                            "forecast_ms_median": float(np.median(o["twin"].stats["forecast_ms"])) if o["twin"].stats["forecast_ms"] else None}
        pl = np.array(self.metrics["placements"]) if self.metrics["placements"] else np.zeros((0, 0))
        share = {t: float((pl == t).mean()) for t in TIERS} if pl.size else {}
        return {"config": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                           for k, v in self.cfg.__dict__.items()},
                "wall_seconds": wall, "bus": dict(self.bus.stats), "tier_share": share,
                **{k: v for k, v in self.metrics.items() if k not in ("placements", "decision_ms")},
                "decision_ms_median": float(np.median(self.metrics["decision_ms"])) if self.metrics["decision_ms"] else None,
                "objects": per}
