"""Synthetic wind pairs, including unsupported times, terrain, heights and missing stations."""
import csv
from datetime import datetime, timedelta, timezone
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.pipeline.io import read_json, sha256
from scripts import season72_score as sc

DATE = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)


@pytest.fixture
def matched(monkeypatch):
    switches = []
    ec = SimpleNamespace(codes_grib_multi_support_on=lambda: switches.append(True),
                         codes_grib_multi_support_off=lambda: switches.append(False))
    monkeypatch.setitem(sys.modules, 'eccodes', ec)

    def cycle(module, path, digest, issue, coords):
        assert module is ec and path.name == 'manifest.json' and digest == 'x' * 64
        assert issue.utcoffset() == timedelta(0)
        uv = np.zeros((len(coords), 2))
        uv[coords[:, 2] == 40000] = np.nan
        return uv, coords[:, 2] == 100000, (360, 181)

    monkeypatch.setattr(sc.gfs_match, '_cycle', cycle)
    return switches


def _inputs():
    coords = np.array([[67, -170, 1000, 3], [0, 10, 30000, 3.01], [0, 10, 85000, 72],
                       [0, 10, 70000, 2.99], [0, 10, 700, 5], [0, 10, 100000, 9],
                       [0, 10, 50000, 10], [0, 10, 40000, 3], [0, 10, 50000, 6]])
    obs = np.zeros((len(coords), 2))
    obs[0] = [18, 24]
    obs[1] = [0, -31]
    obs[-1] = [np.nan, 1]
    methods = {k: np.zeros_like(obs) for k in ['new', 'noaa', 'base', 'cold', 'stations']}
    methods['new'][:3] = [[18, 24], [0, 31], [3, 4]]
    methods['base'][:3] = [[18, 24], [0, 31], [30, 0]]
    methods['stations'][6, 1] = np.nan
    z = np.array([25001, 25000, np.nan, 2000, 35000, 100, 500, 300, 2000])
    return coords, obs, methods, z


def test_common_mask_all_modes_and_axes(tmp_path, matched):
    source = {DATE: (tmp_path/'manifest.json', 'x'*64)}
    report = sc.score(tmp_path, {DATE: _inputs()}, source)
    assert matched == [True, False]
    assert read_json(tmp_path/'wind.json') == report
    assert report['csv_sha256'] == sha256(tmp_path/'wind.csv')
    total = report['total']
    assert report['by_height_m']['gt25'] == report['upper']
    assert report['by_height_m']['25000']['n'] == 1
    assert report['by_height_m']['unknown']['n'] == 1
    assert sum(r['n'] for r in report['by_height_m'].values()) == total['n']
    assert (total['rows'], total['observed'], total['n'], total['events']) == (9, 8, 3, 2)
    assert report['excluded_observations'] == dict(before_3h=1, outside_gfs_pressure=1,
                                                   below_gfs_surface=1, gfs_missing=1,
                                                   other_forecast_missing=1)
    assert total['new']['hits'] == 2 and total['new']['pod'] == 1.
    assert total['new']['far'] == 0. and total['gfs']['far'] is None
    assert total['new']['rmse_v'] == pytest.approx(np.sqrt((62**2 + 16)/3))
    assert total['new']['rmse_speed'] == pytest.approx(np.sqrt(25/3))
    assert total['vs']['base']['status'] == 'pass'
    assert total['vs']['noaa']['status'] == 'undefined'
    assert report['by_issue'][DATE.isoformat()] == total
    assert report['seasons']['DJF']['total'] == total
    assert report['seasons']['MAM']['total']['new']['pod'] is None
    assert report['upper']['n'] == report['arctic']['n'] == report['unknown_height']['n'] == 1
    assert report['upper']['new']['hits'] == report['upper_by_lead']['3']['n'] == 1
    assert len(report['exact_hpa']) == 37
    assert report['exact_hpa']['10']['n'] == 1
    assert len(report['by_lead']) == 24
    assert [h for h, row in report['by_lead'].items() if row['n']] == ['3', '6', '72']
    assert report['by_lead']['9']['new']['rmse_speed'] is None
    assert report['bootstrap_95'] is None
    with (tmp_path/'wind.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert sum(int(r['n']) for r in rows if r['axis'] == 'by_lead' and r['method'] == 'gfs') == 3
    with pytest.raises(FileExistsError):
        sc.score(tmp_path, {DATE: _inputs()}, source)


def test_pooled_weights_and_unknown_height(tmp_path, matched):
    spring = DATE + timedelta(days=45)
    coords, obs, methods, _ = _inputs()
    single = coords[:1], obs[:1], {k: a[:1] for k, a in methods.items()}
    queries = {spring: single, DATE: (coords, obs, methods)}
    report = sc.score(tmp_path, queries, {k: (tmp_path/'manifest.json', 'x'*64) for k in queries})
    assert report['total']['n'] == 4 and report['total']['new']['rmse_speed'] == 2.5
    assert report['seasons']['MAM']['total']['n'] == 1
    assert report['upper']['n'] == 0 and report['unknown_height']['n'] == 4
    assert report['bootstrap_95']['base']['rmse_new_minus_reference']['speed'][1] == 0
    assert report['bootstrap_95']['noaa']['alerts'] is None


def test_empty_query_retains_gaps(tmp_path, matched):
    empty = np.empty((0, 2))
    query = (np.empty((0, 4)), empty, {k: empty for k in ('new', 'cold', 'base', 'noaa')})
    report = sc.score(tmp_path, {DATE: query}, {DATE: (tmp_path/'manifest.json', 'x'*64)})
    assert report['total']['n'] == 0 and report['total']['new']['far'] is None
    assert not report['scientific_acceptance']


def test_bad_cohort_and_failed_reader(tmp_path, matched, monkeypatch):
    source = {DATE: (tmp_path/'manifest.json', 'x'*64)}
    with pytest.raises(ValueError, match='identical'):
        sc.score(tmp_path, {}, source)
    naive = DATE.replace(tzinfo=None)
    with pytest.raises(ValueError, match='UTC'):
        sc.score(tmp_path, {naive: _inputs()}, {naive: source[DATE]})
    bad = _inputs()
    bad[0][0, 3] = 0
    with pytest.raises(ValueError, match='coordinates'):
        sc.score(tmp_path, {DATE: bad}, source)
    bad = _inputs()
    bad[2]['gfs'] = bad[1]
    with pytest.raises(ValueError, match='keys'):
        sc.score(tmp_path, {DATE: bad}, source)

    def broken(*args):
        raise ValueError('Changed GFS file')

    monkeypatch.setattr(sc.gfs_match, '_cycle', broken)
    with pytest.raises(ValueError, match='Changed GFS'):
        sc.score(tmp_path, {DATE: _inputs()}, source)
    assert matched == [True, False, True, False]
    assert not (tmp_path/'wind.json').exists() and not (tmp_path/'wind.csv').exists()


@pytest.mark.parametrize('scheme', ['flow', 'strata', 'exchange'])
def test_exact_roster_instead_of_cold_start(tmp_path, matched, scheme):
    if scheme == 'flow':
        from scripts.flow72_issue import METHODS
        assert sc.FLOW_METHODS == METHODS
    elif scheme == 'strata':
        from scripts.strata72_issue import METHODS
        assert sc.STRATA_METHODS == METHODS
    else:
        from scripts.exchange72_issue import METHODS
        assert sc.EXCHANGE_METHODS == METHODS
    source = {DATE: (tmp_path/'manifest.json', 'x'*64)}
    x, y, pred, height = _inputs()
    methods = {k: pred.get(k, pred['base']) for k in METHODS}
    for missing in METHODS:
        subset = {k: v for k, v in methods.items() if k != missing}
        with pytest.raises(ValueError, match='Unexpected forecast keys'):
            sc.score(tmp_path, {DATE: (x, y, subset, height)}, source)
    result = sc.score(tmp_path, {DATE: (x, y, methods, height)}, source)
    assert result['total']['persistence'] == result['total']['base']
