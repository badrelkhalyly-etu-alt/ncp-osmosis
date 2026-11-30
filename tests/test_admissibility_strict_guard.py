"""risk-aware placement evaluation, Decision 4: boundary tests for the reconciled admissibility rule (formal_model S5 ).
The v1 rule (physical prediction benchmark benchmark, frozen) omitted T_guard in the migration guard."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "placement"))
from ncp_osmosis.pioP import SystemRisk, admissible, admissible_v1, age_components  # noqa: E402

# Custom risk spec so that the migration boundary is not masked by the emergency boundary
SR = SystemRisk(Tr=1.0, H=60, low=None, high=1.0, band=1.0, D_ctl=10.0, T_guard=1.0)
LAT = {"VE": 0.1}
MIG = {"VE": 5.0}


def comp(T):
    T = np.atleast_1d(np.asarray(T, float))
    D = np.minimum(SR.D_ctl, 0.5 * (T - SR.T_guard))
    return {"T_lo": T, "D": D, "emergency": D <= 0}


def test_crossing_equal_migration_time_rejected_by_both_rules():
    c = comp(5.0)                                   # T_lo == T_mig, D = 2 > L, no emergency
    assert not c["emergency"][0]
    assert not admissible(c, SR, LAT, MIG)["VE"][0]
    assert not admissible_v1(c, LAT, MIG)["VE"][0]


def test_crossing_equal_migration_plus_guard_divergence():
    c = comp(6.0)                                   # T_lo == T_mig + T_guard
    assert admissible_v1(c, LAT, MIG)["VE"][0], "v1 admitted it (the documented divergence)"
    assert not admissible(c, SR, LAT, MIG)["VE"][0], "v2: strict inequality T_lo > T_mig + T_guard"
    assert admissible(comp(6.0 + 1e-9), SR, LAT, MIG)["VE"][0]


def test_emergency_local_fallback_even_when_staying():
    c = comp(1.0)                                   # D = 0 -> emergency
    assert c["emergency"][0]
    a = admissible(c, SR, LAT, MIG, current=np.array(["VE"]))
    assert a["PE"][0] and not a["VE"][0]


def test_staying_on_remote_needs_no_migration_but_deadline_applies():
    c = comp(5.5)
    assert not admissible(c, SR, LAT, MIG)["VE"][0]
    assert admissible(c, SR, LAT, MIG, current=np.array(["VE"]))["VE"][0]
    tight = {"VE": 3.0}                            # loop latency 3 s > D = 2.25 s
    assert not admissible(c, SR, tight, MIG, current=np.array(["VE"]))["VE"][0]


@pytest.mark.parametrize("age,expected", [(0.0, True), (1.5, True), (2.5, False)])
def test_stale_forecast_shifts_crossing_time(age, expected):
    c = comp(8.0)                                   # remaining 8 - age must exceed 6
    assert admissible(c, SR, LAT, MIG, age=age)["VE"][0] == expected


def test_stale_beyond_max_age_is_fail_safe_local():
    c = comp(50.0)
    a = admissible(c, SR, LAT, MIG, current=np.array(["VE"]), age=3.0, max_age=2.0)
    assert a["PE"][0] and not a["VE"][0]


def test_age_can_create_emergency():
    c = age_components(comp(3.0), SR, age=2.5)     # remaining 0.5 s < T_guard
    assert c["emergency"][0]
    with pytest.raises(ValueError):
        age_components(comp(3.0), SR, age=-1.0)


def test_vectorised_mixed_population():
    c = comp([1.0, 5.0, 6.0, 7.0, np.inf])
    a = admissible(c, SR, LAT, MIG, current=np.array(["PE", "PE", "PE", "PE", "VE"]))
    assert a["VE"].tolist() == [False, False, False, True, True]
    assert a["PE"].all()
