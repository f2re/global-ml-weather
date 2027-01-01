"""Offline calendar, timing and input checks for the separate +3 h diagnostic."""
from collections import Counter
from datetime import timedelta

import numpy as np
import pytest

from global_weather.strata_extremes import prepare_pairs
from scripts.anomaly_prepare import admitted_arm
from scripts.guard72_history import calendar as original_calendar, paired_labels
from scripts.guard72_short import HOUR, calendar, original_times, run, times
from scripts.net72_decode import classify
from scripts.season72_history import times as earlier


def test_short_schedule_covers_both_hours_and_is_not_a_primary_panel():
    dates = times()
    assert calendar(dates, earlier()) == [t.isoformat() for t in dates]
    assert len(set(dates)) == 72
    assert Counter((t.month, t.hour) for t in dates) == {
        (month, hour): 9 for month in (2, 5, 8, 11) for hour in (9, 21)}
    assert all(t.day == 21 and t.hour == (9, 21)[(t.year + i) % 2]
               for i, t in enumerate(dates))
    assert all(abs(t-u) > 84*HOUR for t in dates for u in original_times()+earlier())
    with pytest.raises(ValueError, match='overlapping'):
        original_calendar(dates, earlier())


def test_short_rejects_shifted_dates_replacements_and_boundary_overlap():
    dates = times()
    for changed in (dates[1:], dates[::-1], [*dates[:-1], original_times()[-1]],
                    [*dates[:-1], dates[-1]+HOUR]):
        with pytest.raises(ValueError, match='overlapping'):
            calendar(changed, earlier())
    for offset in (-84, 84):
        with pytest.raises(ValueError, match='overlapping'):
            calendar(dates, [dates[0]+offset*HOUR])


@pytest.mark.parametrize('hour', [9, 21])
def test_joint_inputs_and_exact_three_hour_boundary(hour):
    t = next(date for date in times() if date.hour == hour)
    values = np.ones((12, 1, 6), np.float32)
    flags = np.ones_like(values, dtype=bool)
    inputs = [dict(observed_at=(t-2*HOUR).isoformat(), available_at=t.isoformat())]
    assert classify(t, inputs[0], True) == 'inputs'
    assert admitted_arm(values, flags, inputs, t, 'both')[2] == inputs
    valid = t + 3*HOUR
    assert valid.hour == (hour+3) % 24
    ps = {'IGRA2/site/1': 100000}
    rows = [dict(provider='IGRA2', station_id='site', provider_message_id='IGRA2/site/1',
                 observed_at=(valid+timedelta(seconds=seconds)).isoformat(), latitude=0., longitude=0.,
                 variable=channel, pressure_pa=50000, units='m s-1', value=5.)
            for seconds in (-1, 0, 1) for channel in ('u', 'v')]
    selected, _, count = paired_labels(rows, ps, t)
    assert count == 2
    assert sorted(prepare_pairs(selected['rows'], t).lead.tolist()) == [0, 1]


@pytest.mark.parametrize('stage, seal', [('archives', 'stale'), ('samples', None)])
def test_short_requires_sealed_archive_for_second_stage(stage, seal):
    with pytest.raises(ValueError, match='--seal'):
        run(*([None]*8), stage, seal)
