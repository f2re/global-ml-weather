"""Synthetic analytical checks of station-month anomaly normalization (0014)."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.station_climatology import StationClimatology


def fixture():
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(days=d) for d in [0, 1, 31, 32, 365]]
    x = np.array([280., 272., 3., -4., 98000., 100000.])
    station_difference = np.array([18., 20., -7., 4., -18000., 1000.])
    seasonal = np.array([5., 8., 4., -2., 500., -500.])
    delta = np.array([1., 2., 3., 4., 500., 600.])
    centers = np.stack([x, x + station_difference])
    values = np.stack([centers - delta, centers + delta, centers + seasonal - delta,
                       centers + seasonal + delta, centers * 1e8])
    return values, np.ones_like(values, bool), times, np.array([True] * 4 + [False]), delta


def test_all_six_anomaly_scales_are_train_only_and_reversible(tmp_path):
    values, mask, times, train, delta = fixture()
    fit = StationClimatology.fit(values, mask, times, train)
    np.testing.assert_array_equal(fit.std, delta)
    np.testing.assert_allclose(fit.metadata["raw_stds"], values[train].std(axis=(0, 1)))
    np.testing.assert_array_equal(fit.monthly_counts[:2], 2)
    np.testing.assert_array_equal(fit.monthly_counts[2:], 0)
    assert fit.metadata["train_counts"] == [8] * 6
    assert fit.metadata["train_last_hour_utc"] == times[3].isoformat()
    base = fit.for_window(times[:4])
    z = (values[train] - base) / fit.std
    np.testing.assert_array_equal(abs(z), 1.)
    np.testing.assert_array_equal(base + fit.std * z, values[train])
    values[-1] = np.nan
    mask[-1] = False
    refit = StationClimatology.fit(values, mask, times, train)
    assert refit.metadata == fit.metadata
    path = tmp_path / "climatology.npz"
    refit.save(path)
    restored = StationClimatology.load(path)
    np.testing.assert_array_equal(restored.monthly_counts, fit.monthly_counts)
    np.testing.assert_array_equal(restored.std, fit.std)
    np.testing.assert_array_equal(restored.monthly, fit.monthly)


def test_independent_channel_masks_and_fallback_offsets():
    values, mask, times, train, delta = fixture()
    mask[2:4, 0, 4] = False
    mask[:, 1, 5] = False
    values[~mask] = np.nan
    fit = StationClimatology.fit(values, mask, times, train)
    np.testing.assert_array_equal(fit.std, delta)
    assert fit.monthly_counts[1, 0, 4] == 0
    assert fit.monthly[1, 0, 4] == values[:2, 0, 4].mean()
    assert fit.monthly[1, 1, 5] == values[:4, 0, 5].mean()
    assert fit.metadata["train_counts"] == [8, 8, 8, 8, 6, 4]
    assert fit.metadata["station_fallback_months"] == [20, 20, 20, 20, 21, 10]
    assert fit.metadata["global_fallback_months"] == [0, 0, 0, 0, 0, 12]


def test_between_station_variability_cannot_hide_zero_anomaly_variance():
    values, mask, times, train, _ = fixture()
    values[:4, :, 4] = [102000., 75000.]
    with pytest.raises(ValueError, match="anomaly variance"):
        StationClimatology.fit(values, mask, times, train)


def test_bad_support_and_changed_saved_scales_fail(tmp_path):
    values, mask, times, train, _ = fixture()
    with pytest.raises(ValueError, match="boolean"):
        StationClimatology.fit(values, mask.astype(int), times, train)
    with pytest.raises(ValueError, match="unique"):
        StationClimatology.fit(values, mask, [times[0], *times[:4]], train)
    fit = StationClimatology.fit(values, mask, times, train)
    path = tmp_path / "corrupted.npz"
    np.savez(path, monthly=fit.monthly, std=fit.metadata["raw_stds"],
             monthly_counts=fit.monthly_counts, metadata_json=json.dumps(fit.metadata))
    with pytest.raises(ValueError, match="normalization"):
        StationClimatology.load(path)


def test_joint_training_rejects_old_raw_scale_even_with_matching_provenance(tmp_path):
    from global_weather.joint_observation_training import _station_climatology

    provenance = {"native_rows": [1, 5]}
    dataset = SimpleNamespace(station_climatology_provenance=lambda: provenance)
    path = tmp_path / "old.npz"
    previous = {"schema": "station-monthly-climatology-1", "joint_train_provenance": provenance}
    StationClimatology(np.ones((12, 1, 6)), np.ones(6), previous).save(path)
    assert StationClimatology.load(path).metadata == previous
    with pytest.raises(ValueError, match="anomaly scales"):
        _station_climatology(dataset, path, allow_fit=True)
