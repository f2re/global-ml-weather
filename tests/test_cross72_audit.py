import numpy as np
import pytest

from global_weather.pipeline.io import sha256
from scripts.cross72_audit import archive_rows, compare, decisions, stratify, transitions


def test_equal_margins_do_not_hide_exchanged_warnings():
    a, b = np.array([True, False, True, False]), np.array([False, True, False, True])
    event = np.array([True, True, False, False])
    assert transitions(event, a, b) == {
        'hits_gained': 1, 'hits_lost': 1, 'false_gained': 1, 'false_lost': 1}


def test_fallback_restores_probability_and_threshold():
    prior, new = np.array([.2, .6]), np.array([.5, .1])
    cuts = {'stable': .6, 'safe': {'DJF': None, 'SON': .5}}
    for label, p, limit in [('DJF', prior, .6), ('SON', new, .5)]:
        data = decisions(prior, new, label, cuts)
        assert np.array_equal(data['safe'], p)
        assert np.all(data['cut'] == limit)


def test_measured_height_and_seasonal_accounting():
    cuts = {'stable': .5, 'safe': {'JJA': .6}}
    data = decisions(np.array([.6, .5, .4, .5]), np.array([.4, .6, .8, .1]), 'JJA', cuts)
    data.update(event=np.array([True, True, False, True]), season=np.array(['JJA']*4),
                z=np.array([np.nan, 25000., 25001., 31000.]))
    rows = stratify(data, cuts)
    assert rows['all'] == rows['JJA']
    group = rows['all']
    assert (group['pairs'], group['height_known'], group['height_missing'], group['above_25km']) == (4, 3, 1, 2)
    upper = group['upper']['safe']
    assert upper['hits_lost'] == upper['false_gained'] == 1
    assert upper['guard'] == 'fail'
    assert group['scores']['safe']['misses'] == 2
    data['z'][:] = np.nan
    assert stratify(data, cuts)['all']['upper']['safe']['brier'] is None
    data['z'][0] = np.inf
    with pytest.raises(ValueError, match='height'):
        stratify(data, cuts)


def test_guard_and_misses_are_checked_against_csv():
    data = dict(misses=1, false=2, guard='fail')
    rows = {'DJF': {'scores': {'safe': data}}}
    record = {'misses': '1', 'false': '2', 'guard': 'fail'}
    strata = {('high', 'season', 'DJF', 'safe'): record}
    compare(rows, 'high', {}, strata)
    record['guard'] = 'pass'
    with pytest.raises(ValueError, match='guard'):
        compare(rows, 'high', {}, strata)
    record.update(guard='fail', misses='0')
    with pytest.raises(ValueError, match='misses'):
        compare(rows, 'high', {}, strata)


def test_archive_pair_order_precedes_height_assignment(tmp_path):
    (tmp_path/'main').mkdir()
    path = tmp_path/'main/cycle.npz'
    coords = np.array([[30., 5., 50000., 3.], [30., 5., 10000., 4.]])
    np.savez(path, obs=np.array([[4., 7.], [8., 10.]]), z=np.array([123., np.nan]), coords=coords)
    current = dict(u=np.array([4., 8.]), v=np.array([7., 10.]), lat=coords[:, 0],
                   pressure=np.array([500., 100.]), lead=np.array([3, 6]))
    panels = {'main': {'cases': {'cycle': {'n': 2, 'sha256': sha256(path)}}}}
    _, z = archive_rows(tmp_path, panels, 'cycle', current)
    assert z[0] == 123 and np.isnan(z[1])
    current['u'] = current['u'][::-1]
    with pytest.raises(ValueError, match='ordering'):
        archive_rows(tmp_path, panels, 'cycle', current)
