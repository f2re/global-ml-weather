import pytest

from scripts import exchange72_calendar as cal


def test_balanced_exposed_and_late_periods():
    dates, gaps = cal.schedule(cal.read_json(cal.PLAN))
    assert len(dates) == len(gaps) == 8
    for months in cal.SEASONS.values():
        assert sorted(t.hour for t in dates if t.month in months) == [0, 12]
    assert all(0 < min(gaps[t.isoformat()].values()) <= 84 for t in dates[:6])
    assert all(min(gaps[t.isoformat()].values()) > 84 for t in dates[6:])
    assert all('strata' in g for g in gaps.values())


@pytest.mark.parametrize('index, stamp', [
    (0, '2026-02-09T12:00:00Z'),  # SEASON72
    (0, '2026-02-03T12:00:00Z'),  # AV20
    (1, '2026-02-28T12:00:00Z'),  # DJF now lacks 00 UTC
    (3, '2026-04-13T12:00:00Z'),  # exactly 84 hours from April 10
    (6, '2026-10-25T00:00:00Z'),  # overlaps FLOW72
    (7, '2026-11-08T12:00:00Z'),  # overlaps STRATA72
])
def test_reject_reuse_and_imbalanced_cycles(index, stamp):
    cfg = cal.read_json(cal.PLAN)
    cfg['issues'][index] = stamp
    with pytest.raises(ValueError, match='EXCHANGE72'):
        cal.schedule(cfg)


def test_no_network_without_authorization(tmp_path):
    with pytest.raises(ValueError, match='network'):
        cal.run(tmp_path, 'gfs')
    assert not list(tmp_path.iterdir())


def test_inputs_and_surface_use_identical_times(tmp_path, monkeypatch):
    expected, _ = cal.schedule(cal.read_json(cal.PLAN))
    monkeypatch.setattr(cal, 'build', lambda add, out, dates: dates)

    def analyze(*args, plan, calendar):
        assert plan == cal.PLAN
        return calendar(cal.read_json(plan))[0]

    monkeypatch.setattr(cal, 'analyses', analyze)
    assert cal.run(tmp_path, 'surface') == cal.run(tmp_path, 'inputs') == expected
