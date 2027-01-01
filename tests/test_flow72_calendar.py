import pytest

from scripts.flow72_calendar import PLAN, read_json, schedule


def test_held_out_calendar_and_av20_reuse():
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    assert len(dates) == 9 and min(x['prior'] for x in gaps.values()) > 84
    assert all(gaps[t.isoformat()]['av20'] > 84 for t in dates if t.month == 10)
    for replacement in ['2026-03-02T06:00:00Z', '2026-02-24T18:00:00Z', cfg['issues'][2]]:
        changed = cfg['issues'].copy()
        changed[1] = replacement
        with pytest.raises(ValueError, match='cycles'):
            schedule(dict(cfg, issues=changed))
