"""Analytic hourly-history cases for WR-20261215. These are synthetic observations."""
from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.wind_warning import FEATURE_NAMES, features


def inputs():
    monthly = np.broadcast_to(np.array([280, 275, 0, 0, 95000, 101000], np.float32), (12, 2, 6)).copy()
    limits = np.full((12, 2, 3), np.nan)
    limits[..., 2] = 5.
    return dict(raw=np.full_like(monthly, np.nan), mask=np.zeros_like(monthly, dtype=bool),
                latlon=np.array([[0., 0.], [45., 90.]]), monthly=monthly, limits=limits,
                scales=np.array([5., 4., 3., 4., 800., 900.], np.float32),
                issue=datetime(2024, 2, 29, 18, tzinfo=timezone.utc))


def col(name):
    return FEATURE_NAMES.index(name)


def test_nonconsecutive_pairs_and_peak_vector_are_aligned():
    data = inputs()
    data["mask"][[0, 6, 9, 11], 0, 2:4] = True
    data["raw"][[0, 6, 9, 11], 0, 2:4] = [[-9., 12.], [8., 6.], [3., 4.], [-6., 8.]]
    arr = features(**data)
    assert arr.dtype == np.float32 and arr.shape == (24, 2, 79)
    assert len(set(FEATURE_NAMES)) == 79
    assert np.isfinite(arr).all()
    x = dict(zip(FEATURE_NAMES, arr[0, 0], strict=True))
    assert x["coverage_3h"] == pytest.approx(2 / 3)
    assert x["coverage_6h"] == pytest.approx(3 / 6)
    assert x["coverage_12h"] == pytest.approx(4 / 12)
    assert x["exceedance_fraction_3h"] == .5  # equality at the older bin is not an alarm
    assert x["mean_speed_margin_3h"] == .5
    assert x["std_speed_3h"] == .5
    assert x["trend_speed_3h"] == 1.5  # +5 m/s over two hours, scaled to three hours
    assert x["trend_u_3h"] == pytest.approx(-2.7)
    assert x["trend_v_3h"] == pytest.approx(1.2)
    assert x["peak_u_6h"] == pytest.approx(-6/5)  # latest of two tied reports
    assert x["peak_v_6h"] == pytest.approx(8/5)
    assert x["peak_speed_margin_12h"] == 2.
    assert x["last_speed_margin"] == 1. and x["last_exceeded"] == 1.
    assert not arr[:, 1, :col("p95")].any()


def test_no_pair_from_different_hours_and_masked_values_do_not_matter():
    data = inputs()
    data["mask"][-1, 0, 2] = data["mask"][-2, 0, 3] = True
    data["raw"][-1, 0, 2] = data["raw"][-2, 0, 3] = 40.
    before = features(**data)
    assert not before[..., :col("last_exceeded")+1].any()
    data["raw"][~data["mask"]] = np.inf
    np.testing.assert_array_equal(before, features(**data))
    data["mask"][-5, 0, 2:4] = True
    data["raw"][-5, 0, 2:4] = 0.
    x = features(**data)[0, 0]
    assert x[col("last_speed_margin")] == -1.
    assert x[col("pair_age")] == pytest.approx(4/11)
    assert x[col("coverage_3h")] == 0.
    assert x[col("coverage_6h")] == pytest.approx(1/6)
    assert x[col("trend_speed_6h")] == x[col("std_speed_6h")] == 0.


def test_valid_month_threshold_is_separate_from_history_month_and_missing_support():
    data = inputs()
    data["mask"][-1, :, 2:4] = True
    data["raw"][-1, :, 2:4] = [6., 8.]
    data["limits"][2, :, 2] = [10., np.nan]
    data["monthly"][2, 0, 2] = 3.
    x = features(**data)
    # Feb 29 21 UTC vs Mar 1 00 UTC
    np.testing.assert_allclose(x[:2, 0, col("last_speed_margin")], [1., 0.])
    np.testing.assert_allclose(x[:2, 0, col("last_exceeded")], [1., 0.])
    np.testing.assert_allclose(x[:2, 0, col("background_u")], [0., 1.])
    np.testing.assert_allclose(x[:2, 1, col("p95_available")], [1., 0.])
    assert not x[1:, 1, col("last_exceeded")].any()
    assert not x[1:, 1, col("exceedance_fraction_12h")].any()
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[1, :, col("valid_sin")], [0., 1.], atol=1e-6)
    np.testing.assert_allclose(x[[0, -1], 0, col("lead")], [3/72, 1.])


def test_zero_cutoff_is_valid_and_wind_comparison_has_float64_precision():
    data = inputs()
    data["mask"][-1, :, 2:4] = True
    data["raw"][-1, :, 2:4] = [1., 1.]
    data["limits"][:, 0, 2] = 0.
    data["limits"][:, 1, 2] = 1.41421355  # between sqrt(2) rounded to float32 and float64
    result = features(**data)
    assert np.isfinite(result).all()
    for name in ("last_exceeded", "p95_available", "exceedance_fraction_3h"):
        assert (result[..., col(name)] == 1.).all()


def test_month_boundary_cannot_create_pressure_tendency_or_spurious_dryness():
    data = inputs()
    data["issue"] = datetime(2024, 3, 1, tzinfo=timezone.utc)
    data["monthly"][2, :, 4] += 800.
    data["raw"][:, 0, 4] = 95000.
    data["mask"][:, 0, 4] = True
    data["mask"][-4, 0, :2] = True
    data["raw"][-4, 0, :2] = [290., 280.]
    data["mask"][-1, 0, 0] = True
    data["raw"][-1, 0, 0] = 295.
    result = features(**data)[0, 0]
    assert result[col("latest_pressure")] == -1.
    assert result[col("trend_pressure")] == 0.
    assert result[col("trend_temperature")] == 1.
    assert result[col("latest_dewpoint_depression")] == pytest.approx(5/np.hypot(5, 4))
    assert result[col("age_dewpoint_depression")] == pytest.approx(3/11)


@pytest.mark.parametrize("invalid", ["mask", "scales", "nonfinite", "threshold", "hour", "stations", "history"])
def test_bad_context_fails_closed(invalid):
    data = inputs()
    if invalid == "mask":
        data["mask"] = data["mask"].astype(np.uint8)
    elif invalid == "scales":
        data["scales"][3] = 0.
    elif invalid == "nonfinite":
        data["mask"][0, 1, 0] = True
    elif invalid == "threshold":
        data["limits"][0, 0, 2] = -1.
    elif invalid == "hour":
        data["issue"] = data["issue"].replace(minute=5)
    elif invalid == "stations":
        data["latlon"] = data["latlon"][:1]
    else:
        data["raw"] = data["raw"][1:]
    with pytest.raises(ValueError):
        features(**data)
