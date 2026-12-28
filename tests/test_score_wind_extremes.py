from collections import defaultdict
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from global_weather.pipeline.io import sha256
from global_weather.profile_layer_verification import _Errors
from scripts.forecast_wind_extremes import history
from scripts.score_wind_extremes import event_summary, events, last_pair, reliability


def test_calibration_counts_endpoint_once_and_keeps_empty_bins():
    bins = reliability(np.array([0., .1, .93, 1.]), np.array([False, True, False, True]))
    assert bins.shape == (10, 3)
    assert bins[:, 0].sum() == 4
    np.testing.assert_allclose(bins[[0, 1, 9]], [[1, 0, 0], [1, .1, 1], [2, 1.93, 1]])
    with pytest.raises(ValueError):
        reliability(np.array([np.nan]), np.array([True]))


def test_wind_persistence_requires_coincident_observations():
    values = np.zeros((12, 2, 6))
    mask = np.zeros_like(values, dtype=bool)
    mask[5, 0, 2:4] = True
    values[5, 0, 2:4] = [4, -5]
    mask[9, :, 3] = mask[11, :, 2] = True
    values[9, :, 3] = 8
    pair = last_pair(values, mask)
    assert np.isnan(pair[1]).all()
    np.testing.assert_equal(pair[0], [4, -5])


def test_weather_warnings_are_separate_from_point_and_missing_reference():
    table = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    brier = defaultdict(lambda: np.zeros(4))
    x = np.zeros((24, 1, 6))
    x[..., 0] = 275.
    y = x.copy()
    y[0, 0, 0] = 290.
    limits = np.broadcast_to([272., 285., 4.], (24, 1, 3))
    freq = np.full_like(limits, .05)
    prob = np.zeros_like(limits)
    prob[0:2, 0, 1] = .4
    prior = x.copy()
    prior[2, 0, 0] = np.nan
    decisions = {tag: [.3, .3, .3] for tag in ("best", "final")}
    severity = defaultdict(lambda: defaultdict(lambda: defaultdict(_Errors)))
    calibration = defaultdict(lambda: np.zeros((10, 3)))
    events(table, brier, severity, calibration, "day", y, np.ones_like(y, dtype=bool), {"persistence": prior, "base": x},
           limits, freq, dict(prob_best=prob, prob_final=prob), decisions)
    np.testing.assert_allclose(calibration["heat", "prob_best"].sum(0), [23, .8, 1])
    for day in ("all", "day"):
        assert severity[day]["heat"]["base"].result() == dict(count=1, rmse=15., mae=15., bias=-15.)
        assert severity[day]["wind"]["base"].result()["bias"] is None
    stats = event_summary(table, brier)["all"]["all"]["heat"]
    assert stats["base"]["far"] is None and stats["base"]["fn"] == 1
    assert stats["warn_best"]["csi"] == .5
    assert stats["warn_best"]["tp"] == 1 and stats["warn_best"]["fp"] == 1
    assert stats["prob_best"]["count"] == 23
    assert stats["prob_best"]["brier"] == pytest.approx((.36 + .16)/23)


def test_forecast_only_reads_pinned_history_without_targets(tmp_path):
    when = datetime(2026, 5, 14, tzinfo=timezone.utc)
    coords = np.zeros((1, 2))
    x = np.zeros((12, 1, 6))
    path = tmp_path / "inputs.npz"
    np.savez(path, station_latlon=coords, surface=x, surface_mask=x > 0)
    prof = tmp_path / "profile_inputs.json"
    prof.write_text(json.dumps([]))
    receipt = dict(profile_input_sha256=sha256(prof), surface_input_sha256=sha256(path),
                   replay_surface=dict(issue=when.isoformat()))
    assert history(tmp_path, when, receipt, coords)[2] == []
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed station"):
        history(tmp_path, when, receipt, coords)
