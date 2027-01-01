from collections import Counter
from datetime import timedelta, timezone

import pytest

from scripts.dual72_calendar import calendar, times
from scripts.guard72_plan import times as guard
from scripts.guard72_short import times as short
from scripts.layer72_calendar import times as layer
from scripts.layer72_confirm import confirmation
from scripts.rank72_calendar import times as rank
from scripts.season72_history import times as season


def test_frozen_dual_windows_and_prior_episodes():
    dates = times()
    assert len(dates) == 216
    assert calendar(dates, season()) == [t.isoformat() for t in dates]
    assert [(t.year, t.month) for t in dates] == [
        (year, month) for year in range(2005, 2023) for month in range(1, 13)]
    assert all(t.day == (8 if t.month % 2 else 1) for t in dates)
    assert all(t.tzinfo == timezone.utc and not (t.minute or t.second or t.microsecond) for t in dates)
    assert Counter(t.hour for t in dates if t.year < 2021) == {0: 48, 9: 48, 12: 48, 21: 48}
    prior = season()+guard()+short()+rank()+layer()+confirmation()
    assert min(abs(t-u) for t in dates for u in prior) >= timedelta(hours=123)
    assert all(b-a > timedelta(hours=108) for a, b in zip(dates, dates[1:]))


def test_gfs_cycles_are_paired_by_month_and_cover_all_seasons():
    cycles = [t for t in times() if t.year >= 2021]
    assert Counter(t.month//3 % 4 for t in cycles) == {0: 6, 1: 6, 2: 6, 3: 6}
    for month in range(1, 13):
        assert sorted(t.hour for t in cycles if t.month == month) == [0, 12]
    assert [t.isoformat() for t in cycles if t.year == 2022 and t.month % 3 == 1] == [
        '2022-01-08T12:00:00+00:00', '2022-04-01T00:00:00+00:00',
        '2022-07-08T12:00:00+00:00', '2022-10-01T00:00:00+00:00']


def test_reject_changes_and_touching_guard_in_either_direction():
    dates = times()
    shifted = dates[0].astimezone(timezone(timedelta(hours=3)))
    for bad in (dates[:-1], dates[::-1], [dates[1], *dates[1:]], [shifted, *dates[1:]]):
        with pytest.raises(ValueError, match='DUAL72'):
            calendar(bad, season())
    for hours in (-108, 0, 108):
        with pytest.raises(ValueError, match='overlapping'):
            calendar(dates, season()+[dates[8]+timedelta(hours=hours)])
