"""Make the repository packages importable without installation (scripts, notebooks, tests).

The canonical route is `pip install -e .`; this helper lets `python scripts/...` and
`python experiments/...` work from a fresh clone. Import names are unchanged.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_DIRS = [
    "simulators/physical_world",
    "simulators/physical_edge",
    "simulators/virtual_edge_fog",
    "communication",
    "game_theory",
    "consensus",
    "prediction",
    "placement",
    "digital_twins",
    "orchestration/multi_agent",
    "orchestration/closed_loop",
    "control",
]


def install() -> Path:
    for d in PACKAGE_DIRS:
        p = str(ROOT / d)
        if p not in sys.path:
            sys.path.insert(0, p)
    return ROOT


install()
