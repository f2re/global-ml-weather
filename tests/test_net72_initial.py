"""Synthetic checks for held-out t0 diagnostics. No remote files required."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import net72_initial as initial

T = datetime(2026, 1, 25, 6, tzinfo=timezone.utc)


def level(age, pressure=50000, kind='0', basis='launch_plus_elapsed_seconds', channel='temperature'):
    return dict(observed_at=(T-timedelta(hours=age)).isoformat(), pressure_pa=pressure,
                provider_qc={'LVLTYP2': kind}, valid=True, time_basis=basis, provider='NOAA_IGRA2',
                variable=channel, units=initial.UNITS[channel], latitude=12., longitude=-22., value=250.,
                profile_id='flight', provider_message_id='message', station_id='site', observation_id='target')


def test_age_and_surface_are_causal():
    rows = [level(0), level(9), level(-.001), level(8.999), level(1, basis='nominal_time_fallback'),
            level(2, basis='launch_time_fallback'), level(5, 98000, '1'), level(4, 99000),
            level(6, 25000, channel='specific_humidity')]
    report = Counter()
    selected = initial.recent(rows, T, report)
    assert [r['observed_at'] for r in selected] == [rows[j]['observed_at'] for j in (0, 3, 6)]
    assert all(r['surface_known'] for r in selected)
    assert report == dict(with_surface=3, no_level_time=2, below_observed_surface=1,
                          humidity_above_300hpa=1)
    assert not initial.recent([level(0), level(-1, 40000, '1')], T, Counter())[0]['surface_known']
    assert not initial.recent([level(1, 90000, '1'), level(2, 95000, '1')], T, Counter())


def test_use_only_the_initial_frame_and_keep_actual_times():
    grid = initial.build_grid(0)
    x = np.full((2, grid.n_cells, 37, 6), np.nan)
    x[0, :, :, 0], x[1, :, :, 0] = 251., 301.
    fields = dict.fromkeys(initial.METHODS, x)
    rows = initial.recent([level(h) for h in (0, 1, 3, 6)], T, Counter())
    coords, data, unique = initial.match(grid, T, fields, rows)
    assert [r['observed_at'] for r in unique] == [level(h)['observed_at'] for h in (0, 1, 3, 6)]
    summary = initial.summarize(coords, data, np.zeros(4, int), [T])
    assert summary['total']['temperature']['rmse']['wide'] == pytest.approx(1.)
    assert summary['exact_t0']['temperature']['n'] == 1
    assert [group['temperature']['n'] for group in summary['by_age'].values()] == [2, 1, 1]
    assert summary['exact_hpa']['500']['temperature']['n'] == 4
    assert summary['with_surface']['temperature']['n'] == 0
    with pytest.raises(ValueError, match='interval'):
        initial.match(grid, T, fields, [level(-.01)])


def test_common_mask_is_per_quantity_and_uv_are_paired():
    x = np.zeros((5, 1+len(initial.METHODS), 5))
    x[0, 1, 2] = 4.
    x[4, 1, 2] = 100.
    x[4, 2, 3] = np.nan
    x[3, 1, 0] = np.nan
    x[:, 0, 1] = np.nan
    x[:, 1, 4] = 2*initial.G0
    summary = initial.scores(x)
    assert summary['u']['n'] == summary['v']['n'] == 4
    assert summary['u']['available']['base'] == 5
    assert summary['u']['available']['dense'] == 4
    assert summary['u']['rmse']['base'] == 2.
    assert summary['wind_speed']['mae']['base'] == 1.
    assert summary['temperature']['n'] == 4
    assert summary['height']['n'] == 5
    assert summary['height']['bias']['base'] == pytest.approx(2.)
    assert summary['specific_humidity']['rmse']['new'] is None


def test_empty_support(tmp_path):
    coords, data, _ = initial.match(None, T, {}, [])
    tables = initial.summarize(coords, data, np.empty(0, int), [T])
    assert tables['exact_t0']['temperature']['rmse']['new'] is None
    assert tables['above_25km']['u']['n'] == 0
    initial.write_csv(tmp_path/'analysis.csv', tables)
    assert 'total,all,u,m s-1,0,0,new,0,,,' in (tmp_path/'analysis.csv').read_text()


def test_paired_issue_intervals():
    x = np.zeros((3, 1+len(initial.METHODS), 5))
    x[:, 1+initial.METHODS.index('wide'), 2] = 1.
    first = initial.scores(x)
    assert initial.intervals({'first': first})['u'] is None
    result = initial.intervals({'first': first, 'second': initial.scores(x[:1])})
    assert result['u']['wide_minus_dense'] == [1., 1.]
    assert result['u']['new_minus_wide'] == [-1., -1.]


def test_verified_inventory_and_held_out_sites():
    plan = initial.read_json(initial.PLAN)
    grid = SimpleNamespace(fingerprint='grid')
    dates = list(map(initial.utc, plan['issues']))
    holds = dict(plan=initial.sha256(initial.sv.PLAN), format={'sha256': initial.FORMAT},
                 sources=dict.fromkeys(plan['holdout']), absent={})
    seal = dict(test_read=False, plan=initial.sha256(initial.PLAN), grid='grid',
                cases={initial.stamp(t, 'both'): dict(input_sites=[], files=dict.fromkeys(initial.METHODS))
                       for t in dates})
    args = plan, dates, seal, holds, grid
    initial.validate(*args)
    seal['test_read'] = True
    with pytest.raises(ValueError, match='issuance'):
        initial.validate(*args)
    seal['test_read'] = False
    next(iter(seal['cases'].values()))['input_sites'].append(plan['holdout'][0])
    with pytest.raises(ValueError, match='leakage'):
        initial.validate(*args)
