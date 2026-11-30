import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "placement"))
from ncp_osmosis.pioP import SYSTEM_RISK, PIOPConfig, admissible, components, pressure, time_to_threshold  # noqa: E402

SR = SYSTEM_RISK["water_tank"]
LAT = {"VE": 0.05, "VF": 0.4}
MIG = {"VE": 3.0, "VF": 10.0}


def bands(level_hi, H=60):
    hi = np.tile(np.linspace(1.0, level_hi, H), (1, 1))
    return hi - 0.1, hi


def test_weights_validated():
    with pytest.raises(ValueError):
        PIOPConfig(alpha=0.5, beta=0.5, gamma=0.5, delta=0.0)
    with pytest.raises(ValueError):
        PIOPConfig(alpha=-0.1, beta=0.5, gamma=0.3, delta=0.3)


def test_time_to_threshold_conservative_upper_bound():
    lo, hi = bands(2.0)                     # upper bound crosses 1.90 near the end
    t = time_to_threshold(lo, hi, SR)
    k = np.argmax(hi[0] >= SR.high) + 1
    assert t[0] == k * SR.Tr
    lo2, hi2 = bands(1.5)
    assert np.isinf(time_to_threshold(lo2, hi2, SR)[0])


def test_pressure_in_unit_interval_and_monotone_in_risk():
    cfg = PIOPConfig()
    rs = []
    for top in (1.5, 2.5, 4.0, 10.0):       # earlier crossing -> higher risk
        lo, hi = bands(top)
        c = components(lo, hi, SR, np.array([0.1]), np.array([0.5]))
        p = pressure(c, cfg)
        assert 0 <= p[0] <= 1
        rs.append(c["R"][0])
    assert rs == sorted(rs)
    assert 0 <= pressure(c, PIOPConfig(combine="noisy_or"))[0] <= 1


def test_emergency_restricts_to_physical_edge_regardless_of_pressure():
    lo = np.full((1, 60), 1.80); hi = np.full((1, 60), 1.95)    # crossing at the first step
    c = components(lo, hi, SR, np.array([0.0]), np.array([0.0]))
    assert c["emergency"][0]
    adm = admissible(c, SR, LAT, MIG)
    assert adm["PE"][0] and not adm["VE"][0] and not adm["VF"][0]


def test_low_pressure_never_makes_remote_admissible():
    """Hard/soft separation: admissibility depends on deadlines and migration guards only."""
    lo = np.full((1, 60), 1.0); hi = np.full((1, 60), 1.0)
    hi[0, 3:] = 2.0                           # conservative crossing at 8 s: VF migration (10 s) impossible
    c = components(lo, hi, SR, np.array([0.0]), np.array([0.0]))
    c["W"][:] = 0.0
    adm = admissible(c, SR, LAT, MIG)
    assert not adm["VF"][0]
    adm_stay = admissible(c, SR, LAT, MIG, current=np.array(["VF"]))
    assert adm_stay["VF"][0] == (c["D"][0] >= LAT["VF"])   # staying needs no migration, deadline still applies
