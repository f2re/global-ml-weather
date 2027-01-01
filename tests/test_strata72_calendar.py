import pytest

from scripts.strata72_calendar import PLAN, read_json, schedule


def test_split_known_weather_from_later_dates():
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    assert len(dates) == 9
    assert all(min(gaps[t.isoformat()].values()) > 84 for t in dates[6:])
    assert all(min(gaps[t.isoformat()].values()) <= 84 for t in dates[:6])
    for stamp in (cfg['issues'][0], '2026-10-10T18:00:00Z', '2026-10-24T18:00:00Z'):
        with pytest.raises(ValueError):
            schedule(dict(cfg, issues=cfg['issues'][:7]+[stamp]+cfg['issues'][8:]))
