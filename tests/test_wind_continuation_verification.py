from collections import defaultdict
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.joint_observation_inference import ReplaySurfaceHistory
from global_weather.observations import utc
from global_weather.profile_layer_verification import _Errors, _Pair
from scripts.score_trained_wind_heights import _add
from scripts.verify_profile_scale_development import _verification_issues


def test_archive_test_issues_fit_split_and_do_not_overlap_validation():
    start, validation, test, end = (f"{date}T00:00:00Z" for date in
                                    ("2023-01-01", "2025-01-01", "2026-01-01", "2026-10-01"))
    fingerprint = {"boundaries_utc": {"train": (start, validation),
                                     "validation": (validation, test), "test": (test, end)}}
    chosen = "2026-05-14T00:00:00Z"
    assert _verification_issues([chosen], "test", fingerprint, []) == (utc(chosen),)
    with pytest.raises(ValueError, match="explicit"):
        _verification_issues(None, "test", fingerprint, [])
    with pytest.raises(ValueError, match="declared verification split"):
        _verification_issues(["2025-08-01T00:00:00Z"], "test", fingerprint, [])
    with pytest.raises(ValueError, match="split/group guard"):
        _verification_issues(["2026-01-02T00:00:00Z"], "test", fingerprint, [])
    with pytest.raises(ValueError, match="overlaps the validation"):
        _verification_issues([chosen], "test", fingerprint, [utc(chosen)])
    with pytest.raises(ValueError, match="must not overlap"):
        _verification_issues([chosen, "2026-05-16T00:00:00Z"], "test", fingerprint, [])


def _pair(variable, predicted, observed, controls=()):
    return _Pair(utc("2026-05-14T00:00:00Z"), utc("2026-05-14T12:00:00Z"), "launch", "igra", variable,
                 10., 20., 90000., variable, predicted, observed, controls)


def test_height_metric_restricts_all_models_to_shared_rows_and_persistence_subset():
    controls = (("climatology", 4.), ("persistence", 8.))
    phi = _pair("geopotential", 3000., 3000.)
    current = _pair("u", 1., 0., controls)
    earlier = _pair("u", 2., 0., controls)
    only_current = _pair("v", 99., 0., controls)
    extended = {"u": (current, 3.), "v": (only_current, 99.), "geopotential": (phi, 3000.)}
    archived = {"u": (earlier, 6.), "geopotential": (phi, 3000.)}
    stats = defaultdict(_Errors)
    assert _add([(current.group, extended)], stats, iter([(earlier.group, archived)])) == 1
    support, key = "common_noaa", ("both", "all", "0–2", "u")
    expected = {"control": 3., "direct": 1., "noaa": 4., "epoch2_control": 6., "epoch2_direct": 2.}
    for variant, rmse in expected.items():
        assert stats[(support, *key, variant)].result()["rmse"] == rmse
    assert stats[("common_persistence", *key, "persistence")].result()["rmse"] == 8.


def test_height_metric_can_preserve_the_original_archived_support():
    phi = _pair("geopotential", 260000., 260000.)
    controls = (("climatology", 4.),)
    v = _pair("v", 2., 0., controls)
    u = _pair("u", 6., 0., controls)
    forecast = {"v": (v, 3.), "u": (u, 7.), "geopotential": (phi, 260000.)}
    support = {"v": (v, 3.), "geopotential": (phi, 260000.)}
    stats = defaultdict(_Errors)
    assert _add([(v.group, forecast)], stats, iter([(v.group, forecast)]), iter([(v.group, support)])) == 1
    assert stats["common_noaa", "both", "all", ">25", "v", "direct"].result()["rmse"] == 2.
    assert stats["common_noaa", "both", "all", ">25", "u", "direct"].result()["count"] == 0


def test_replay_selects_causal_history_in_frozen_station_order(tmp_path):
    (tmp_path / "dataset.json").write_text("{}")
    station_a = {"id": "a", "longitude": 1., "latitude": 2., "instrument_height_m": None}
    station_b = {**station_a, "id": "b"}
    common = dict.fromkeys(("campaign", "operator", "temporal_mismatch", "availability"), "matched")
    frozen = SimpleNamespace(manifest={**common, "stations": [station_b, station_a]})
    shape = (14, 2, 6)
    replay = SimpleNamespace(root=tmp_path, manifest={**common, "hourly_sha256": "digest",
                                                    "stations": [station_a, station_b]},
                             values=np.ones(shape), mask=np.ones(shape, dtype=bool),
                             available=np.zeros(shape, dtype=np.int64))
    replay.values[:, 1] = 2.
    replay.values[12:] = 99.
    replay.available[11, 0, 3] = 12 * 3600
    start = utc("2026-05-14T00:00:00Z")
    history = ReplaySurfaceHistory(replay, frozen, start)
    values, mask = history.history(start + timedelta(hours=11))
    assert values.shape == (12, 2, 6)
    assert (values[:, 0] == 2).all() and (values[:-1, 1] == 1).all()
    assert values[11, 1, 3] == 0 and not mask[11, 1, 3]
    frozen.manifest["stations"][0] = {**station_b, "latitude": 3.}
    with pytest.raises(ValueError, match="station geometry"):
        ReplaySurfaceHistory(replay, frozen, start)
