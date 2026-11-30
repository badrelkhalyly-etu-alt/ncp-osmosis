"""Digital Twin processing service (World B). One LOGICAL twin identity per physical object; possibly
several computational REPLICAS, exactly one of which is the owner for a given ownership epoch.

The owner replica:
  * consumes telemetry iot/{obj}/state (observable data only),
  * runs the configured, predictor-agnostic forecaster (default P04 GRU per project decision; any physical prediction benchmark
    predictor can be plugged in) plus its split-conformal band,
  * publishes twin/{obj}/prediction: conservative crossing time T_lo, R, U, deadline D, emergency flag,
    issue time (for the forecast-age rule of pioP v2) and the band of the monitored variable,
  * publishes twin/{obj}/sync checkpoints for follower replicas.
Followers restore checkpoints and take over only when granted a higher ownership epoch
(twin/{obj}/ownership); a stale owner's messages are ignored by epoch (fencing).
The twin never actuates and is never part of the non-migratable safety path.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import itertools as _it

from mqtt_communication import Envelope, Topics

_SEQ = _it.count(1)   # per-process monotone sequence numbers for envelopes
from ncp_osmosis.pioP import SYSTEM_RISK, components
from pil.evaluate import REGISTRY_MON
from pil.models import MODELS

from .live_window import LiveBuffer


@dataclass
class ForecastModel:
    system: str
    code: str
    predictor: object
    q90: np.ndarray            # (H, n_obs) conformal quantiles at alpha = 0.1
    trained_on: str            # provenance (profile/regime/split, budget, seed)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "ForecastModel":
        with open(path, "rb") as f:
            return pickle.load(f)

    def band(self, ws):
        mu, sd = self.predictor.predict(ws)
        s = torch.ones_like(mu) if sd is None else sd
        q = torch.as_tensor(self.q90, dtype=mu.dtype)
        vi = list(MODELS[self.system].observed).index(REGISTRY_MON[self.system])
        return (mu[:, :, vi].numpy(), (mu - q * s)[:, :, vi].numpy(), (mu + q * s)[:, :, vi].numpy())


class DigitalTwinService:
    def __init__(self, object_id: str, system: str, model: ForecastModel, bus, replica_id: str,
                 owner: bool = False, epoch: int = 0, sync_every: int = 5, qos: int = 1):
        self.obj, self.system, self.model, self.bus = object_id, system, model, bus
        self.id, self.owner, self.epoch, self.qos = replica_id, owner, epoch, qos
        self.buf = LiveBuffer(system)
        self.sr = SYSTEM_RISK[system]
        self.sync_every = sync_every
        self.n_samples = 0
        self.last_forecast_slot = None
        self.last_prediction: dict | None = None
        self.stats = {"forecasts": 0, "forecast_ms": [], "syncs_sent": 0, "syncs_applied": 0, "ignored_stale": 0}
        self.alive = True
        bus.subscribe(Topics.state(object_id), self._on_state)
        bus.subscribe(Topics.twin(object_id, "sync"), self._on_sync)
        bus.subscribe(Topics.twin(object_id, "ownership"), self._on_ownership)

    # ---------------------------------------------------------------- messages
    def _on_state(self, topic, env: Envelope):
        if not self.alive or not self.owner:
            return
        self.buf.push(env.timestamp, env.payload["y"], env.payload.get("u_applied", {}), env.payload.get("y_time"))
        self.n_samples += 1
        slot = self.buf._slot
        if self.buf.ready() and slot != self.last_forecast_slot:
            self.last_forecast_slot = slot
            self.forecast_and_publish(env.timestamp)
        if self.n_samples % self.sync_every == 0:
            self._send_sync(env.timestamp)

    def _send_sync(self, now):
        rows = [(t, y.tolist(), m.tolist(), u.tolist()) for t, y, m, u in self.buf.rows]
        self.bus.publish(Topics.twin(self.obj, "sync"),
                         Envelope(seq=next(_SEQ), sender=self.id, object_id=self.obj, timestamp=now, epoch=self.epoch,
                                  payload={"rows": rows, "slot": self.buf._slot}), qos=self.qos)
        self.stats["syncs_sent"] += 1

    def _on_sync(self, topic, env: Envelope):
        if not self.alive or self.owner or env.sender == self.id:
            return
        if env.epoch < self.epoch:
            self.stats["ignored_stale"] += 1
            return
        self.buf.rows.clear()
        for t, y, m, u in env.payload["rows"]:
            self.buf.rows.append((t, np.array(y, float), np.array(m, float), np.array(u, float)))
        self.buf._slot = env.payload["slot"]
        self.sync_time = env.timestamp
        self.stats["syncs_applied"] += 1

    def _on_ownership(self, topic, env: Envelope):
        if env.epoch <= self.epoch:
            self.stats["ignored_stale"] += 1
            return
        self.epoch = env.epoch
        self.owner = env.payload["owner"] == self.id

    # ---------------------------------------------------------------- forecasting
    def forecast_and_publish(self, now: float) -> dict:
        t0 = time.perf_counter()
        ws = self.buf.window()
        mu, lo, hi = self.model.band(ws)
        c = components(lo, hi, self.sr, latency_obs=np.array([0.0]), workload=np.array([0.0]))
        ms = 1e3 * (time.perf_counter() - t0)
        pred = {"T_lo": float(c["T_lo"][0]), "R": float(c["R"][0]), "U": float(c["U"][0]), "D": float(c["D"][0]),
                "emergency": bool(c["emergency"][0]), "issued_at": float(ws.t0[0]), "predictor": self.model.code,
                "mu": mu[0].tolist(), "lo": lo[0].tolist(), "hi": hi[0].tolist(), "forecast_ms": ms}
        self.last_prediction = pred
        self.stats["forecasts"] += 1
        self.stats["forecast_ms"].append(ms)
        self.bus.publish(Topics.twin(self.obj, "prediction"),
                         Envelope(seq=next(_SEQ), sender=self.id, object_id=self.obj, timestamp=now, epoch=self.epoch,
                                  payload={k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                           for k, v in pred.items()}), qos=self.qos)
        return pred

    def fail(self):
        """Crash-stop failure injection."""
        self.alive = False
