from collections import defaultdict
from dataclasses import replace
from datetime import timedelta

import pytest

from global_weather.profile_layer_verification import _Errors, _Pair
from scripts.score_wind_campaign_fields import ISSUES, add, common_rows


def test_intersection_keeps_identity_and_all_control_values():
    issue = ISSUES[0]
    row = _Pair(issue, issue + timedelta(hours=24), "flight", "igra", "id",
                0., 0., 50000., "temperature", 251., 250., (("climatology", 248.),))
    a = [(row.group, {"id": (row, 252.), "extra": (replace(row, identity="extra"), 100.)})]
    b = [(row.group, {"id": (replace(row, predicted=249.), 250.)})]
    assert list(common_rows([a, b, a])) == [(row, [250., 252., 251., 250., 249., 252., 251., 248., None])]
    with pytest.raises(ValueError, match="Changed observation"):
        list(common_rows([a, b, [(row.group, {"id": (replace(row, observed=253.), 250.)})]]))


def test_persistence_is_scored_only_on_shared_monthly_subset():
    stats = defaultdict(lambda: defaultdict(_Errors))
    for climate, persistence in [(2., None), (None, 1.), (4., 1.)]:
        add(stats, "u", "m s-1", 24, None, [0., *([3.] * 6), climate, persistence], "NOAA")
    key = ("u", "m s-1", "all", "all")
    assert stats[("monthly", *key)]["NOAA"].result()["rmse"] == pytest.approx(10**0.5)
    subset = stats[("monthly_and_persistence", *key)]
    assert all(metric.count == 1 for metric in subset.values())
    assert subset["NOAA"].result()["rmse"] == 4.
    assert subset["persistence"].result()["rmse"] == 1.


def test_profiles_use_checked_units_and_collocated_density(monkeypatch):
    from scripts import score_wind_campaign_fields as scoring

    def source(*_):
        for issue in ISSUES:
            rows = {}
            for name, value in (("temperature", 279.), ("specific_humidity", 0.003)):
                row = _Pair(issue, issue + timedelta(hours=3), "launch", "igra", name,
                            0., 0., 90000., name, value, value, (("climatology", value),))
                rows[name] = (row, value)
            yield [(row.group, rows)]

    monkeypatch.setattr(scoring, "_sources", lambda _: ())
    monkeypatch.setattr(scoring, "_issue_sources", source)
    stats = defaultdict(lambda: defaultdict(_Errors))
    summary = {"scope": {t.isoformat(): {"common_pairs": 2} for t in ISSUES}}
    scoring.profile_scores(stats, [None] * 3, [summary] * 3)
    for var, unit in [("temperature", "K"), (scoring.DENSITY, "kg m-3")]:
        cell = stats["monthly", var, unit, "all", "all"]
        assert cell["NOAA"].count == 3 and cell["control493"].result()["rmse"] == 0.
