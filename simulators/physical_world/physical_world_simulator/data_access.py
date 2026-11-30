"""Information-regime access policy for dataset columns (prevents ground-truth leakage).

Every column belongs to exactly one access class. Deployed predictors receive only
OBSERVABLE + KNOWN_METADATA columns; NOMINAL parameters come from the environment's
default_params() (manufacturer/datasheet knowledge), never from the p_* columns.
The oracle (P11) is the only consumer allowed to read hidden columns, and it is labelled.
"""
from __future__ import annotations

import re

ACCESS = {
    "observable": "available to deployed predictors at run time",
    "known_metadata": "experiment bookkeeping or design knowledge available to predictors",
    "hidden_state": "ground-truth physical state (labels/oracle only)",
    "hidden_parameter": "true physical parameter (oracle only)",
    "hidden_disturbance": "true disturbance realisation (oracle only)",
    "label": "evaluation label (never an input)",
}

RULES = [
    (r"^y_", "observable", "synthetic sensor measurement, NaN when missing", "SI unit of the variable"),
    (r"^mask_", "observable", "1 if the measurement at this instant is available", "1"),
    (r"^u_", "observable", "effective actuator input applied over the next control interval", "1 (normalised 0..1)"),
    (r"^setpoint$", "observable", "application-controller setpoint", "SI unit of the controlled variable"),
    (r"^safety_tripped$", "observable", "local safety filter active at this instant", "bool"),
    (r"^simulation_time$", "observable", "simulation time since trajectory start", "s"),
    (r"^noise_std_", "known_metadata", "sensor noise standard deviation (datasheet)", "SI unit"),
    (r"^thr_", "known_metadata", "critical threshold of the variable", "SI unit"),
    (r"^(trajectory_id|scenario_id|physical_system_id|regime|split|random_seed|sampling_period|"
     r"simulator_version|safety_enabled|window_id|row|t0|k|tau)$", "known_metadata", "bookkeeping", "-"),
    (r"^x_", "hidden_state", "ground-truth state from the reference integrator", "SI unit of the state"),
    (r"^xcf_", "label", "hold-input counterfactual ground-truth state at t0 + tau", "SI unit"),
    (r"^ycf_", "label", "noisy synthetic measurement of the counterfactual (training target)", "SI unit"),
    (r"^ycfmask_", "label", "availability of the counterfactual measurement", "1"),
    (r"^p_", "hidden_parameter", "true (possibly drifting) physical parameter", "SI unit of the parameter"),
    (r"^d_", "hidden_disturbance", "true disturbance realisation", "SI unit of the disturbance"),
    (r"^viol_", "label", "ground-truth critical-threshold violation", "bool"),
    (r"^(event_high|event_low|t_cross)$", "label", "counterfactual threshold crossing within horizon", "bool / s"),
]


def classify(col: str) -> tuple[str, str, str]:
    for pat, cls, desc, unit in RULES:
        if re.match(pat, col):
            return cls, desc, unit
    raise KeyError(f"column {col!r} has no access class - refusing to guess")


def observable_columns(columns) -> list[str]:
    return [c for c in columns if classify(c)[0] in ("observable", "known_metadata")]


def assert_no_leakage(columns):
    bad = [c for c in columns if classify(c)[0] not in ("observable", "known_metadata")]
    if bad:
        raise PermissionError(f"hidden/label columns given to a deployed predictor: {bad}")
