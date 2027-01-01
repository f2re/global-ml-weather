"""Synthetic guard tests only. No archive, network or operational forecast."""
import numpy as np
import pytest

from global_weather.strata_extremes import prepare_pairs
from scripts.guard72_history import HOUR, calendar, paired_labels, run, surface_window, times
from scripts.season72_history import times as earlier


def test_new_dates_disjoint_from_net72_and_each_other():
    dates = list(times())
    assert len(calendar(dates, earlier())) == 108
    assert {t.hour for t in dates} == {0, 12, 18}
    for changed, previous in [(dates[:-1], []), ([dates[0], *dates[:-1]], []),
                              (dates, [dates[2]-84*HOUR]), (dates[::-1], [])]:
        with pytest.raises(ValueError, match='overlapping'):
            calendar(changed, previous)


def test_native_window_rejects_late_and_missing_before_encoding():
    x = np.full((14, 1, 7), 3., np.float32)
    mask = np.ones_like(x, dtype=bool)
    ready = np.full_like(x, 12*3600, dtype=np.int32)
    ready[1, 0, 0] += 1
    ready[1, 0, 1] = 0
    mask[1, 0, 2] = False
    x[0] = x[13] = np.nan
    values, valid = surface_window(x, mask, ready, 12)
    assert values.shape == (12, 1, 6)
    assert values[0, 0].tolist() == [0., 0., 0., 3., 3., 3.]
    assert valid.sum() == values.size - 3
    for hour in (10, 14):
        with pytest.raises(ValueError, match='calendar'):
            surface_window(x, mask, ready, hour)
    with pytest.raises(ValueError, match='absent'):
        surface_window(x, mask, np.where(ready > 0, ready+1, 0), 12)


def _pair(issue, number, lead=6):
    msg = f'IGRA2/site/{number}'
    return [dict(provider='IGRA2', station_id='site', provider_message_id=msg,
                 variable=component, value=number, units='m s-1', observation_id=msg+'/'+component,
                 observed_at=(issue+lead*HOUR).isoformat(), latitude=42., longitude=21., pressure_pa=70000)
            for component in ('u', 'v')]


def test_pairs_are_whole_above_measured_ground_and_within_horizon():
    issue = times()[0]
    ps = {f'IGRA2/site/{n}': 70000 for n in range(1, 10)}
    ps.update({'IGRA2/site/4': None, 'IGRA2/site/5': 69999})
    # 0 has no pressure, 6 has two U components, 7 has no V.
    raw = [*_pair(issue, 0), *_pair(issue, 1, 3), *_pair(issue, 2, 72), *_pair(issue, 3, 2),
           *_pair(issue, 4), *_pair(issue, 5), *_pair(issue, 6), _pair(issue, 6)[0],
           _pair(issue, 7)[0], *_pair(issue, 8, 73)]
    b, audit, n = paired_labels(raw, ps, issue)
    assert n == 2
    assert audit == dict(missing=2, conflict=2, below=2, kept=8)
    assert b['target_surface_pa'] == [70000]*4
    assert sorted(prepare_pairs(b['rows'], issue).lead.tolist()) == [0, 23]
    with pytest.raises(ValueError, match='unique measured'):
        paired_labels(raw, {}, issue)


def test_pair_cap_independent_of_values_and_input_order():
    issue = times()[0]
    raw = [r for i in range(1, 60) for r in _pair(issue, i)]
    ps = {r['provider_message_id']: 100000 for r in raw}
    altered = [dict(r, value=100-r['value']) for r in reversed(raw)]
    def sampled_ids(rows):
        b, _, n = paired_labels(rows, ps, issue, limit=7)
        assert n == 59 and len(b['rows']) == 14
        return [r['observation_id'] for r in b['rows']]
    assert sampled_ids(raw) == sampled_ids(altered)


@pytest.mark.parametrize('stage, seal', [('archives', 'stale'), ('both', 'stale'), ('samples', None)])
def test_staged_preparation_requires_explicit_correct_seal_mode(stage, seal):
    with pytest.raises(ValueError, match='--seal'):
        run(*([None]*8), stage, seal)


def test_lower_expansion_keeps_prefix_no_duplicates_or_value_selection():
    issue = times()[0]
    raw = [dict(r, pressure_pa=85000 if i % 2 else 70000) for i in range(1, 81) for r in _pair(issue, i)]
    ps = {r['provider_message_id']: 100000 for r in raw}
    base = paired_labels(raw, ps, issue, 10)[0]['rows']
    rows = paired_labels(raw, ps, issue, 10, extra_lower=20)[0]['rows']
    assert rows[:20] == base and len(rows) == len({r['observation_id'] for r in rows}) == 60
    assert all(r['pressure_pa'] > 70000 for r in rows[20:])
    changed = [dict(r, value=0.) for r in reversed(raw)]
    extra = paired_labels(changed, ps, issue, 10, extra_lower=20)[0]['rows']
    assert [r['observation_id'] for r in extra] == [r['observation_id'] for r in rows]
