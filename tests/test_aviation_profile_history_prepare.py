from collections import Counter

import numpy as np
import pytest

from scripts.aviation_profile_history_prepare import INDEX, column, separate, values


def test_provider_conversions_and_upper_humidity():
    row = dict(pressure_pa=50000, temperature_k=265., specific_humidity=0.001,
               wind_speed_ms=12., wind_direction_deg=90., geopotential_height_m=5000.)
    qc = Counter()
    assert values(row, qc) == pytest.approx((265., .001, -12., 0., 49033.25))
    row["pressure_pa"] = 25000
    assert np.isnan(values(row, qc)[1])
    row["pressure_pa"] = 50000
    row["specific_humidity"] = .15
    assert np.isnan(values(row, qc)[1])
    assert qc["q_pressure_excluded"] == qc["q_gross_error"] == 1


def test_surface_guard_separate_from_input_and_latency():
    x = np.ones((3, 37, 5))
    dt = np.zeros((3, 37), np.int32)
    dt[:, :4] = [-3600, -3599, 9*3600, 9*3600+1]
    raw, truth = separate(x, dt, np.array([98000, 0, 101000]))
    assert np.isfinite(raw[0, :4, 0]).tolist() == [False, True, True, False]
    assert not np.isfinite(truth[1]).any()
    assert np.isfinite(truth[0, :4, 0]).tolist() == [False, True, False, False]
    assert np.isfinite(truth[2, 0]).all()
    assert np.isfinite(raw[1, 4:]).all()


def test_decode_exact_pressure_and_surface_only_from_designated_level():
    def line(p, flag):
        return f"1{flag} {130:5d} {p:6d}B{5600:5d}A{-100:5d}B{500:5d} {100:5d} {90:5d} {100:5d}"

    head = f"#USM00012345 2005 01 02 12 1130 {3:4d} ncdc-gts ncdc-gts {400000:7d} {-750000:8d}"
    block = "\n".join([head, line(99000, 1), line(50000, 0), line(49999, 0)]).encode()
    _, _, x, offsets, ps = column(block, float("inf"), Counter())
    assert ps == 99000 and np.isfinite(x[:, 0]).sum() == 1
    assert offsets[INDEX[50000]] == -1710
    assert x[INDEX[50000], 2] == pytest.approx(-10)
