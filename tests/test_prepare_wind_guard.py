from datetime import timedelta
from scripts.prepare_wind_guard import remainder, utc


def test_no_overlapping_issued_or_missing_windows():
    first = utc("2025-02-01T00:00:00Z")
    slots = [first + timedelta(hours=h) for h in (0, 83, 84, 90, 168, 252)]
    assert remainder(reversed(slots), [first, slots[-1]]) == [slots[2], slots[4]]


def test_forecast_package_uses_explicit_threshold_at_every_lead():
    import pytest
    from scripts.export_wind_guard import thresholds

    scores = {key: dict(events=dict(old=dict(threshold=.05), new=dict(threshold=.046)))
              for key in ("all", "24", "48", "72")}
    scores["all"]["events"]["new"]["threshold_at_72h"] = .05
    with pytest.raises(ValueError):
        thresholds(scores)
    scores["72"]["events"]["new"]["threshold"] = .05
    assert list(thresholds(scores).values()) == [.046] * 23 + [.05]
