from collections import defaultdict
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from global_weather.profile_layer_verification import _Pair
from scripts.prepare_qc_retraining import ISSUES
from scripts.score_qc_retraining import MODELS, common, event_scores, events


def test_common_target_requires_identical_observations_but_updates_persistence():
    issue = ISSUES[0]
    row = _Pair(issue, issue + timedelta(hours=3), "launch", "IGRA", "id", 1., 2., 30000., "u",
                3., 4., (("climatology", 5.), ("persistence", 7.)))

    def stream(r):
        return [(r.group, {r.identity: (r, 1.)})]

    old = replace(row, controls=(("climatology", 5.),))
    _, column = next(common([stream(old), stream(old), stream(row), stream(row)]))
    assert column == [4., *([1., 3.] * 4), 5., 7.]
    for changed in [replace(old, observed=0.), replace(old, controls=(("climatology", 6.),))]:
        with pytest.raises(ValueError, match="Mismatched"):
            list(common([stream(changed), stream(old), stream(row), stream(row)]))


def test_event_requires_measured_vector_and_available_persistence():
    tables = defaultdict(lambda: [0, 0, 0, 0])
    thresholds = {(5, 0, "wind"): 4., (5, 0, "cold"): 260.}
    target = np.array([[250., 245., 3., 4., 90000., 100000.]])
    mask = np.ones_like(target, dtype=bool)
    models = [target.copy() for _ in range(len(MODELS) + 2)]
    models[0][0, 2] = 0.
    models[-1][0, 0] = np.nan
    events(tables, thresholds, 5, 3, target, mask, models)
    mask[0, 2] = False
    events(tables, thresholds, 5, 6, target, mask, models)
    scores = event_scores(tables)
    assert set(scores) == {"wind"}
    assert scores["wind"]["all"][MODELS[0]]["fn"] == 1
    assert scores["wind"]["all"][MODELS[0]]["false_alarm_ratio"] is None
    assert scores["wind"]["all"][MODELS[1]]["tp"] == 1


def test_forecast_history_is_bound_to_one_issue_and_one_payload(tmp_path):
    from global_weather.pipeline.io import sha256, atomic_json
    from scripts.evaluate_qc_retraining import REPLAY_SHA, CausalHistory

    first = ISSUES[0]
    path = tmp_path / first.strftime("%Y%m%dT%H%M%SZ.npz")
    coords = np.zeros((2, 2))
    values = np.ones((12, 2, 6))
    np.savez_compressed(path, surface=values, surface_mask=values > 0, station_latlon=coords)
    atomic_json(path.with_suffix(".json"), dict(issue=first.isoformat(), history_sha256=sha256(path),
                                                dataset_sha256=REPLAY_SHA))
    history = CausalHistory(tmp_path, first, coords)
    np.testing.assert_equal(history.history(first)[0], values)
    with pytest.raises(ValueError, match="Different history"):
        history.history(ISSUES[1])
    with pytest.raises(ValueError, match="station order"):
        CausalHistory(tmp_path, first, coords + 1).history(first)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Different history"):
        history.history(first)


def test_common_mask_excludes_missing_persistence_only_on_second_sample():
    from global_weather.profile_layer_verification import _Errors
    from scripts.score_qc_retraining import accumulate

    stats = defaultdict(lambda: defaultdict(_Errors))
    accumulate(stats, "u", 3, ">25", [0., *([1.] * len(MODELS)), 2., None])
    accumulate(stats, "u", 3, ">25", [1., *([1.] * len(MODELS)), 1., 0.])
    assert stats["monthly", "u", ">25", 3]["month"].count == 2
    assert stats["monthly_persistence", "u", "all", 0]["month"].count == 1
    assert stats["monthly_persistence", "u", ">25", 0]["persistence"].result()["rmse"] == 1.


def test_isobar_vector_error_uses_collocated_components_and_missing_is_not_zero():
    from global_weather.profile_layer_verification import _Errors
    from scripts.diagnose_qc_levels import NAMES, accumulate, cell

    stats = defaultdict(_Errors)
    group = {"u": [0., *([3.] * len(NAMES))], "v": [1., *([5.] * len(NAMES))]}
    accumulate(stats, group, 85000, 24)
    accumulate(stats, group, 85001, 24)
    group["v"][-1] = None
    accumulate(stats, group, 85000, 24)
    res = cell(stats, "wind_vector", 850, 24, "qc_direct_best")
    assert res["count"] == 1 and res["rmse"] == 5. and res["bias"] is None
    assert cell(stats, "wind_vector", 0, 24, "month")["count"] == 2
    assert cell(stats, "wind_vector", 700, 24, "month")["rmse"] is None
    assert cell(stats, "u", 850, 24, "persistence")["count"] == 2
