"""Streaming adapter: builds a one-window pil.data.WindowSet from live telemetry so that every physical prediction benchmark
predictor (P01-P11 except the oracle) runs unchanged inside a Digital Twin service.

Telemetry arrives at the control period Tc; the predictors were trained at the logging period Tr, so the
buffer keeps the LAST sample of each Tr interval (zero-order hold), exactly like the dataset logger.
Only OBSERVABLE quantities are used (measurements, masks, applied inputs, timestamps).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch

from physical_world_simulator.datasets import SYSTEMS
from pil.data import WindowSet
from pil.models import MODELS


class LiveBuffer:
    def __init__(self, system: str):
        self.system = system
        self.spec = SYSTEMS[system]
        self.model = MODELS[system]
        self.obs = list(self.model.observed)
        self.inp = list(self.model.inputs)
        self.rows: deque = deque(maxlen=self.spec.L + 4)
        self._slot = None
        self._last_y = {v: np.nan for v in self.obs}

    def push(self, t: float, y: dict, u: dict, y_time: dict | None = None):
        """Record a telemetry sample; measurements older than this Tr slot count as missing (mask 0)."""
        slot = math.floor(t / self.spec.Tr + 1e-9)
        yv, mv = [], []
        for v in self.obs:
            fresh = v in y and (y_time is None or y_time.get(v, -np.inf) > (slot - 1) * self.spec.Tr)
            yv.append(float(y[v]) if fresh else np.nan)
            mv.append(1.0 if fresh else 0.0)
        row = (slot * self.spec.Tr, np.array(yv), np.array(mv), np.array([float(u.get(k, 0.0)) for k in self.inp]))
        if self._slot == slot and self.rows:
            self.rows[-1] = row
        else:
            self.rows.append(row)
            self._slot = slot

    def ready(self) -> bool:
        return len(self.rows) >= self.spec.L and np.isfinite(np.vstack([r[1] for r in self.rows])).any(0).all()

    def window(self) -> WindowSet:
        if not self.ready():
            raise RuntimeError("not enough telemetry for a window")
        L, H = self.spec.L, self.spec.H
        rows = list(self.rows)[-L:]
        y = np.vstack([r[1] for r in rows])
        yff = _ffill_bfill(y)
        m = np.vstack([r[2] for r in rows])
        u = np.vstack([r[3] for r in rows])
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
        nan = np.full((1, H, len(self.obs)), np.nan)
        return WindowSet(self.system, "live", "live", ["live"], np.array([0]), np.array([L - 1]),
                         T([rows[-1][0]]), T(yff[None]), T(m[None]), T(u[None]), T(u[-1][None]), T(yff[-1][None]),
                         T(nan), T(nan), np.array([False]), np.array([np.inf]),
                         [{"t": np.array([r[0] for r in rows]), "y": y, "mask": m, "u": u,
                           "noise": np.zeros(len(self.obs)), "yff": yff}], None)


def _ffill_bfill(y):
    out = y.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        idx = np.where(np.isfinite(col))[0]
        if len(idx) == 0:
            continue
        col[:idx[0]] = col[idx[0]]
        for k in range(idx[0] + 1, len(col)):
            if not np.isfinite(col[k]):
                col[k] = col[k - 1]
    return out
