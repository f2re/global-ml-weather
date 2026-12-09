from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from global_weather.contracts import ObservationEvent
from global_weather.coupled import SurfacePressureBoundary
from global_weather.grid import build_grid, latlon
from global_weather.surface_pressure import (
    LEAD_HOURS,
    CellPressureObservation,
    PressureEpisode,
    PressureMatch,
    admit_ghcnh_pressure,
    calibrate_pressure,
    persistence_pressure,
    pressure_area_coverage,
)

ORIGIN = datetime(2025, 1, 1, tzinfo=timezone.utc)


def observation(id_, at, value, *, revision=0, delay=0, cell=0):
    observed = ORIGIN + timedelta(hours=at)
    event = ObservationEvent(id_, "synthetic", observed, observed + timedelta(hours=delay), revision)
    return CellPressureObservation(event, cell, value)


def episode(number, *errors, lead=24, stratum="land"):
    start = ORIGIN + timedelta(days=4 * number)
    issue = start + timedelta(hours=12)
    matches = tuple(PressureMatch(
        issue, lead, stratum, f"{number}/{index}", 100_000 + error, 100_000,
    ) for index, error in enumerate(errors))
    return PressureEpisode(str(number), start, start + timedelta(days=4), matches)


def calibration_row(report, lead=24, stratum="land"):
    return next(row for row in report.rows if (row.lead_hours, row.stratum) == (lead, stratum))


def fit(calibration, check, *, alpha=0.05, minimum_episodes=1):
    return calibrate_pressure(calibration, check, strata=("land", "ocean"), alpha=alpha,
                              confidence=0.95, minimum_episodes=minimum_episodes)


def test_pressure_persistence_uses_causal_latest_revision_and_leaves_unsampled_cells_masked():
    data = [observation("station-a", -4, 90_000),
            observation("station-a", -4, 90_300, revision=1, delay=1),
            observation("station-a", -4, 90_600, revision=2, delay=4),
            observation("left-end", -12, 90_900, cell=1),
            observation("after-cutoff", -1, 91_000, cell=1),
            observation("future", 1, 91_000, cell=1)]
    pressure, support = persistence_pressure(reversed(data), n_cells=2, issue_time=ORIGIN,
                                             input_cutoff=ORIGIN - timedelta(hours=2))
    assert pressure.shape == (25, 2)
    assert np.all(pressure[:, 0] == 90_300) and np.all(support[:, 0])
    assert np.isnan(pressure[:, 1]).all() and not support[:, 1].any()
    with pytest.raises(ValueError, match="Conflicting versions"):
        persistence_pressure([data[0], replace(data[0], pressure_pa=90_001)],
                             n_cells=2, issue_time=ORIGIN, input_cutoff=ORIGIN)


def test_episode_maxima_control_quantile_and_check_never_refits():
    calibration = [episode(0, *([1] * 100), 100), episode(1, 20), episode(2, 30), episode(3, 40)]
    checked = fit(calibration, [episode(4, 5, 43), episode(5, 40)], alpha=0.4)
    row = calibration_row(checked)
    assert row.calibration_episodes == 4
    assert row.margin_pa == 40
    assert row.check_violations == 1
    assert row.check_paired_episodes == row.check_evaluable_episodes == 2
    assert row.status == "risk_not_demonstrated"


def test_small_sample_quantile_and_risk_are_distinct():
    calibration = [episode(n, n) for n in range(19)]
    check = [episode(n, 18) for n in range(30, 60)]
    assert calibration_row(fit(calibration[:-1], check)).margin_pa is None
    row = calibration_row(fit(calibration, check))
    assert row.margin_pa == 18 and row.check_violations == 0
    assert row.risk_upper == pytest.approx(1 - 0.05 ** (1 / 30))
    assert row.status == "risk_not_demonstrated"
    extra = [episode(n, 18) for n in range(60, 89)]
    assert calibration_row(fit(calibration, check + extra)).status == "pass"


def test_reject_reused_reference_episode_and_temporal_overlap():
    a, b = episode(0, 1), episode(1, 2)
    with pytest.raises(ValueError, match="independent"):
        fit([a], [replace(b, episode_id=a.episode_id)])
    reused = replace(b.matches[0], reference_id=a.matches[0].reference_id)
    with pytest.raises(ValueError, match="independent"):
        fit([a], [replace(b, matches=[reused])])
    with pytest.raises(ValueError, match="independent"):
        fit([a], [replace(b, start=b.start - timedelta(hours=1))])
    with pytest.raises(ValueError, match="full issue"):
        fit([replace(a, stop=a.start + timedelta(hours=84))], [b])
    with pytest.raises(ValueError, match="Duplicate pressure match"):
        fit([replace(a, matches=a.matches * 2)], [b])


def test_nonpositive_bound_cannot_drop_an_episode_and_still_pass():
    calibration = [episode(n, 100) for n in range(19)]
    check = [episode(n, 20) for n in range(30, 89)]
    blocked = episode(90, 0)
    blocked = replace(blocked, matches=[replace(blocked.matches[0], forecast_pa=90, reference_lower_pa=100)])
    row = calibration_row(fit(calibration, check + [blocked]))
    assert row.check_paired_episodes == 60 and row.check_evaluable_episodes == 59
    assert row.risk_upper < 0.05 and row.status == "unverified"


def test_candidate_bounds_respect_domain_and_coupled_snapshot():
    fit_set = [episode(n, 40) for n in range(19)]
    check_set = [episode(n, 40) for n in range(30, 89)]
    report = fit(fit_set, check_set)
    pressure, observed = persistence_pressure(
        [observation("a", -1, 90_000), observation("b", -1, 90_000, cell=1),
         observation("c", -1, 90_000, cell=2), observation("d", -1, 30, cell=3)],
        n_cells=4, issue_time=ORIGIN, input_cutoff=ORIGIN,
    )
    domain = np.ones_like(observed)
    domain[:, 1] = False
    bounds, supported = report.lower_bounds(pressure, observed, ["land", "land", "ocean", "land"], domain)
    assert np.argwhere(supported).tolist() == [[LEAD_HOURS.index(24), 0]]
    assert np.isnan(bounds[~supported]).all()
    totals = pressure_area_coverage(supported, np.ones_like(supported), np.array([2, 3, 4, 1]))
    np.testing.assert_array_equal(totals[1], 10)
    assert totals[2][8] == 0.2
    assert np.isnan(pressure_area_coverage(supported, ~np.ones_like(supported), np.ones(4))[2]).all()
    product = SurfacePressureBoundary(ORIGIN, ORIGIN, "test-grid", "test-terrain", "a" * 64, bounds, supported)
    canonical, mask, checksum = product.snapshot(ORIGIN, "test-grid", "test-terrain", (25, 4))
    assert canonical[8, 0] == 89_960 and not canonical[~mask].any()
    assert len(checksum) == 64
    with pytest.raises(ValueError, match="grid and terrain"):
        product.snapshot(ORIGIN, "other-grid", "test-terrain", (25, 4))


def test_ghcnh_admission_requires_actual_readiness_and_verified_height():
    grid = build_grid(0)
    latitude, longitude = latlon(grid.xyz[0])
    elevation = np.full(grid.n_cells, -30.0)
    inputs = dict(grid=grid, elevation_m=elevation, terrain_datum="fixture", max_distance_m=1.0)
    record = {
        "provider": "NOAA_GHCNh", "source": "station", "variable": "surface_pressure",
        "units": "Pa", "valid": True, "observation_id": "fixture", "revision": 0,
        "latitude": latitude, "longitude": longitude, "elevation_m": -30,
        "observed_at": ORIGIN.isoformat(), "available_at": ORIGIN.isoformat(),
        "actual_available_at": None, "height_reference": "nominal_surface_height_requires_station_metadata",
        "value": 100_000,
    }
    assert admit_ghcnh_pressure(record, **inputs) is None
    admitted = dict(record, instrument_height_verified=True, height_reference="model_lower_boundary",
                    pressure_reference_elevation_m=-30, pressure_reference_datum="fixture",
                    actual_available_at=ORIGIN.isoformat())
    assert admit_ghcnh_pressure(admitted, **inputs).cell == 0
    for fields in ({"variable": "mslp"}, {"pressure_reference_datum": "different"},
                   {"value": True}, {"value": 1},
                   {"availability_basis": "assumed_archive_latency_not_historical_receipt"},
                   {"pressure_reference_elevation_m": 0}, {"latitude": latitude + 1},
                   {"available_at": (ORIGIN + timedelta(minutes=1)).isoformat()}):
        assert admit_ghcnh_pressure(dict(admitted, **fields), **inputs) is None


def test_negative_unsigned_residual_contributes_zero_margin():
    sample = episode(0, -5_000)
    sample = replace(sample, matches=[replace(sample.matches[0], forecast_pa=np.uint32(95_000),
                                              reference_lower_pa=np.uint32(100_000))])
    row = calibration_row(fit([sample], [], alpha=0.5))
    assert row.margin_pa == 0
