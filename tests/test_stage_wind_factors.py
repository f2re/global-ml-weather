import pytest

from scripts.stage_wind_factors import HOUR, ISSUES, calendar, lower, plans, schedule, utc


def test_history_and_dates():
    assert plans()[0]["task_id"] == "WF-20261220"
    seen = (*calendar(), *ISSUES, utc("2026-03-16T12:00:00Z"))
    assert len(schedule()) >= 20
    for t in schedule():
        assert utc("2026-01-01T00:00:00Z")+54*HOUR <= t < utc("2026-10-01T00:00:00Z")-114*HOUR
        assert all(abs(t-s) >= 84*HOUR for s in seen)
    r = dict(variable="u", pressure_pa=80000, observed_at=t-HOUR, available_at=t+HOUR)
    with pytest.raises(ValueError):
        list(lower([r], t))
