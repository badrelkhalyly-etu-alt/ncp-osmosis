"""Sensor model: sampling, Gaussian noise, bias, ADC quantization, dropout, transport delay.

Measurements are SYNTHETIC (software-emulated sensors), flagged as such in every record.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorSpec:
    variable: str
    noise_std: float = 0.0
    bias: float = 0.0
    adc_bits: int | None = 12
    range_min: float = 0.0
    range_max: float = 1.0
    p_missing: float = 0.0
    delay_samples: int = 0


@dataclass
class Measurement:
    variable: str
    t_sample: float          # physical sampling time
    t_available: float       # time it becomes available to the controller (after delay)
    value: float | None      # None = missing
    raw_adc: int | None
    synthetic: bool = True


class Sensor:
    def __init__(self, spec: SensorSpec, rng: np.random.Generator, period: float):
        self.spec, self.rng, self.period = spec, rng, period
        self.buffer: deque[Measurement] = deque()

    def _quantize(self, v: float) -> tuple[float, int | None]:
        s = self.spec
        if s.adc_bits is None:
            return v, None
        levels = 2 ** s.adc_bits - 1
        frac = np.clip((v - s.range_min) / (s.range_max - s.range_min), 0.0, 1.0)
        code = int(round(frac * levels))
        return s.range_min + code / levels * (s.range_max - s.range_min), code

    def sample(self, t: float, true_value: float) -> None:
        s = self.spec
        if self.rng.random() < s.p_missing:
            m = Measurement(s.variable, t, t + s.delay_samples * self.period, None, None)
        else:
            v = true_value + s.bias + s.noise_std * self.rng.standard_normal()
            q, code = self._quantize(v)
            m = Measurement(s.variable, t, t + s.delay_samples * self.period, q, code)
        self.buffer.append(m)

    def read_available(self, t_now: float) -> list[Measurement]:
        out = []
        while self.buffer and self.buffer[0].t_available <= t_now + 1e-12:
            out.append(self.buffer.popleft())
        return out


DEFAULT_SENSORS = {
    "water_tank": [SensorSpec("h", 0.005, adc_bits=12, range_min=0.0, range_max=2.5)],
    "dc_motor": [SensorSpec("w", 1.0, adc_bits=12, range_min=-100.0, range_max=700.0),
                 SensorSpec("i", 0.05, adc_bits=12, range_min=-20.0, range_max=20.0),
                 SensorSpec("T_w", 0.3, adc_bits=12, range_min=273.15, range_max=473.15)],
    "hvac": [SensorSpec("T_in", 0.1, adc_bits=12, range_min=263.15, range_max=323.15),
             SensorSpec("W", 0.0003, adc_bits=12, range_min=0.0, range_max=0.03)],
    "thermal_process": [SensorSpec("T", 0.2, adc_bits=12, range_min=273.15, range_max=423.15),
                        SensorSpec("T_j", 0.2, adc_bits=12, range_min=273.15, range_max=423.15)],
}
