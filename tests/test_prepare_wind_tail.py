from scripts.prepare_wind_tail import calendar, parents, HOUR, ISSUES, utc
from scripts.prepare_qc_retraining import END, VALID_END


def test_tail_calendar_is_guarded():
    assert parents()[0]["task_id"] == "WT-20261220"
    dates = calendar()
    assert 20 <= len(dates) <= 26
    assert all(VALID_END + 54*HOUR <= t < END - 114*HOUR for t in dates)
    assert all(b-a >= 84*HOUR for a, b in zip(dates, dates[1:]))
    assert all(abs(t-s) >= 84*HOUR for t in dates for s in (*ISSUES, utc("2026-03-16T12:00:00Z")))
