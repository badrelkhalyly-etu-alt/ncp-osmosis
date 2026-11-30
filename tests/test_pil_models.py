"""Torch physics models must match the NumPy ground-truth equations (except the documented
reduced motor model, which must match the full model's quasi-steady state)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prediction"))
from pil.models import MODELS, param_tensors  # noqa: E402

from physical_world_simulator import REGISTRY  # noqa: E402


@pytest.mark.parametrize("system", ["water_tank", "hvac", "thermal_process"])
def test_torch_rhs_matches_numpy(system):
    env = REGISTRY[system]("x")
    model = MODELS[system]
    rng = np.random.default_rng(0)
    p = param_tensors(env.p)
    for _ in range(50):
        x = env.x * (1 + 0.1 * rng.standard_normal(len(env.x)))
        if system == "water_tank":
            x = np.clip(x, 0, [2.2, 1, 1])
        u = {k: float(rng.uniform()) for k in env.input_names}
        t = float(rng.uniform(0, 86400))
        d = env.default_disturbance(t)
        ref = env.rhs(t, x, u, d, env.p)
        dt = {k: torch.tensor([v], dtype=torch.float64) for k, v in d.items()}
        got = model.f(torch.tensor(np.array([x]), dtype=torch.float64),
                      torch.tensor([[u[k] for k in model.inputs]], dtype=torch.float64), dt, p)[0].numpy()
        np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-10)  # tank sqrt uses a 1e-9 regulariser


def test_hvac_nominal_disturbance_matches():
    env = REGISTRY["hvac"]("x")
    p = param_tensors(env.p)
    t = torch.linspace(0, 2 * 86400, 577, dtype=torch.float64)
    d = MODELS["hvac"].d_nom(t, p)
    for j in range(0, 577, 37):
        ref = env.default_disturbance(float(t[j]))
        for k in ref:
            assert float(d[k][j]) == pytest.approx(ref[k], rel=1e-9, abs=1e-9)


def test_reduced_motor_matches_full_quasi_steady():
    env = REGISTRY["dc_motor"]("m")
    p = param_tensors(env.p)
    for V, tl in [(1.0, 0.1), (0.7, 0.3), (0.4, 0.05)]:
        i_ss, w_ss, T_ss = env.steady_state(V * 24.0, tl, 298.15)
        m = MODELS["dc_motor"]
        d = {"tau_L": torch.tensor([tl], dtype=torch.float64), "T_amb": torch.tensor([298.15], dtype=torch.float64)}
        out = m.outputs(torch.tensor([[T_ss]], dtype=torch.float64), torch.tensor([[V]], dtype=torch.float64), d, p)
        assert float(out["i"]) == pytest.approx(i_ss, rel=1e-6)
        assert float(out["w"]) == pytest.approx(w_ss, rel=1e-4)   # tanh(w/w_s) ~ 1 at these speeds
        dT = m.f(torch.tensor([[T_ss]], dtype=torch.float64), torch.tensor([[V]], dtype=torch.float64), d, p)
        assert abs(float(dT)) < 1e-8
