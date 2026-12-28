"""Analytic checks on constructed soundings for WF-20261220."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from global_weather.wind_factor_profiles import FEATURES, features


ISSUE = datetime(2020, 1, 1, tzinfo=timezone.utc)


def _level(pid, sequence, pressure, *, age=3, lat=0, lon=0, **values):
    observed = ISSUE - timedelta(hours=age)
    return [
        dict(profile_id=pid, observation_id=f"{pid}-{sequence}-{name}", sequence=sequence,
             provider="NOAA_IGRA2", source="radiosonde", valid=True, latitude=lat, longitude=lon,
             variable=name, units="K" if name == "temperature" else "m s-1", value=value,
             pressure_pa=pressure, observed_at=observed.isoformat(), available_at=observed.isoformat())
        for name, value in values.items()
    ]


def _at_origin(rows):
    return dict(zip(FEATURES, features(rows, [[0, 0]], ISSUE)[0], strict=True))


def test_bulk_shear_and_dry_stability_observed_endpoints():
    rows = (_level("A", 0, 100000, u=3, v=4, temperature=300)
            + _level("A", 1, 95000, age=2, u=20, v=5)
            + _level("A", 2, 90000, age=1, u=-2, v=16, temperature=295)
            + _level("A", 3, 64999, age=0, u=100, v=100, temperature=260))
    x = _at_origin(rows)
    assert x["wind_speed_ms"] == 5
    assert x["wind_east_fraction"] == pytest.approx(.6)
    assert x["wind_north_fraction"] == pytest.approx(.8)
    assert x["shear_du_ms"] == -5 and x["shear_dv_ms"] == 12
    assert x["shear_speed_ms"] == 13 and x["shear_age_h"] == 3
    assert x["stability_delta_theta_k"] == pytest.approx(295 * (10 / 9)**(287.05 / 1004) - 300)
    assert x["stability_delta_theta_k"] > 0
    assert x["stability_lower_pa"] == 100000 and x["stability_upper_pa"] == 90000
    assert _at_origin(rows[::-1]) == x


def test_window_late_data_missing_vectors_and_zero_wind():
    rows = (_level("A", 0, 100000, age=12, u=9, v=2)
            + _level("A", 1, 95000, age=-1, u=9, v=2)
            + _level("A", 2, 94000, age=1, u=9, v=2)
            + _level("A", 3, 90000, u=9, temperature=300)
            + _level("A", 4, 90000, v=3)
            + _level("A", 5, 80000, age=0, u=0, v=0, temperature=270))
    rows[5]["available_at"] = ISSUE + timedelta(seconds=1)
    x = _at_origin(rows)
    assert x["wind_mask"] == 1 and x["wind_pressure_pa"] == 80000
    assert x["wind_east_fraction"] == x["wind_north_fraction"] == 0
    assert x["shear_mask"] == 0 and x["stability_mask"] == 1
    assert x["stability_delta_theta_k"] < 0


def test_independent_nearest_masks_no_cross_sounding_pairs():
    rows = (_level("A", 0, 105000, u=1, v=2, temperature=300)
            + _level("A", 1, 95001, u=3, v=4)
            + _level("B", 0, 75000, lon=1, u=5, v=6, temperature=250)
            + _level("B", 1, 65000, lon=1, u=7, v=8))
    x = _at_origin(rows)
    assert x["wind_pressure_pa"] == 105000 and x["wind_distance_km"] == 0
    assert x["shear_mask"] == 1 and x["shear_lower_pa"] == 75000
    assert x["shear_distance_km"] == pytest.approx(111.195, abs=.001)
    assert x["stability_mask"] == 0


def test_spherical_support_and_cold_start():
    rows = (_level("A", 0, 100000, lon=179, u=3, v=4)
            + _level("A", 1, 70000, lon=166, u=6, v=8))
    coords = [[0, -179], [0, 10]]
    out = features(rows, coords, ISSUE)
    assert out.shape == (2, len(FEATURES)) and out.dtype == np.float32
    assert out[0, FEATURES.index("wind_distance_km")] == pytest.approx(222.39, abs=.001)
    assert out[0, FEATURES.index("wind_speed_ms")] == pytest.approx(5)
    assert out[0, FEATURES.index("shear_mask")] == 0
    assert not out[1].any() and not features([], coords, ISSUE).any()


def test_polar_wind_changes_basis_without_losing_speed():
    rows = _level("A", 0, 100000, lat=90, lon=0, u=2, v=3)
    out = features(rows, [[90, 90]], ISSUE)[0]
    np.testing.assert_allclose(out[:3], [3, -2, np.sqrt(13)], rtol=1e-6)


def test_reject_duplicate_or_wrong_units():
    rows = _level("A", 0, 85000, u=1, v=2)
    with pytest.raises(ValueError, match="Repeated"):
        _at_origin(rows + rows)
    rows[1]["units"] = "kt"
    with pytest.raises(ValueError, match="Invalid"):
        _at_origin(rows)


def test_compact_history_rejects_ambiguous_vectors_only():
    rows = (_level("A", 0, 100000, u=3, v=4, temperature=300)
            + _level("A", 1, 75000, u=5, v=6, temperature=265))
    compact = [{k: v for k, v in r.items() if k not in {"valid", "source", "sequence"}}
               for r in rows]
    assert _at_origin(compact) == _at_origin(rows)
    compact.append(dict(compact[0], observation_id="A-2-u", value=30))
    x = _at_origin(compact)
    assert x["wind_pressure_pa"] == 75000 and x["shear_mask"] == 0
    assert x["stability_mask"] == 1
    assert _at_origin(compact[::-1]) == x
