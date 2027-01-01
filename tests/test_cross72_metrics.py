"""Synthetic controls for the CROSS72 seasonal decision rule."""
import numpy as np
import pytest

from scripts.cross72_metrics import (
    BASE, LEADS, bootstrap, checked, controls, decision, guard, intervals, rowset, scores, verify_issued,
)
from global_weather.pipeline.io import read_json


CUTS = dict(stable=.5, recal=.4, safe=dict(DJF=None, MAM=.7, JJA=.55, SON=.5))


def test_issuance_link_is_required(tmp_path):
    archive = BASE/'cross72'
    index = read_json(archive/'pairs/index.json')
    verify_issued(archive, index)
    with pytest.raises(ValueError, match='issuance'):
        verify_issued(archive, dict(index, issued='0'*64))
    (tmp_path/'issued.json').write_text('{}')
    with pytest.raises(ValueError, match='differs'):
        verify_issued(tmp_path, index)


def batch():
    x = dict(u=np.array([30., 35., 29., 2.]), v=np.zeros(4), lat=np.array([66.5, 1., 2., -78.]),
             lead=np.array([3., 24., 48., 72.]), pressure=np.array([10., 100., 300., 1000.]),
             stable=np.array([.5, .45, .7, .1]), seasonal=np.array([.7, .8, .45, .1]))
    x.update(flow_u=x['u'], flow_v=x['v'], recal=x['seasonal'], **{'global': x['stable']})
    return x


def test_fallback_replaces_both_map_and_cut():
    winter = scores(checked(batch(), 'DJF', CUTS), CUTS)
    spring = scores(checked(batch(), 'MAM', CUTS), CUTS)
    assert winter['stable']['events'] == winter['stable']['alerts'] == 2
    for key in ('hits', 'misses', 'false', 'threshold', 'brier', 'logloss', 'ece'):
        assert winter['stable'][key] == winter['safe'][key]
    assert spring['safe']['hits'] == 2 and spring['safe']['false'] == 0
    assert spring['seasonal_recal_cut']['false'] == 1
    assert spring['seasonal']['false'] == 0
    assert spring['seasonal']['brier'] == spring['seasonal_recal_cut']['brier']
    assert spring['safe']['threshold'] == .7
    row = next(r for r in rowset('high', 'season', 'MAM', spring) if r['method'] == 'safe')
    assert row['d_misses'] == row['d_false'] == -1


@pytest.mark.parametrize('key,value', [('lat', 92.), ('lead', 4.), ('pressure', 9.), ('stable', np.nan),
                                       ('u', np.inf), ('global', 1.1), ('seasonal', -.3)])
def test_inconsistent_support_rejected(key, value):
    x = batch()
    x[key][0] = value
    with pytest.raises(ValueError):
        checked(x, 'SON', CUTS)


def test_far_improvement_does_not_clear_extra_false_alarms_or_misses():
    base = dict(n=100, events=50, alerts=20, hits=10, misses=40, false=10)
    for row in [dict(alerts=51, hits=40, misses=10, false=11), dict(alerts=9, hits=8, misses=42, false=1)]:
        assert row['false']/row['alerts'] < .5
        assert guard(base, dict(base, **row)) == 'fail'
    assert guard(base, base) == 'pass'
    assert guard(base, dict(base, alerts=0, hits=0, misses=50, false=0)) == 'undefined'


def test_season_reversal_and_missing_lead_block_success():
    pooled = scores(checked(batch(), 'MAM', CUTS), CUTS)
    no_lead = scores(checked(batch(), 'MAM', CUTS), CUTS, np.zeros(4, dtype=bool))
    leads = {h: pooled for h in LEADS}
    leads[3] = no_lead
    ok = decision(pooled, {'MAM': pooled}, leads)
    assert ok['research_pass'] and not ok['strict_pass']
    assert ok['flow_by_lead']['3'] == 'undefined'
    bad = dict(pooled, safe=pooled['stable'], stable=pooled['safe'])
    assert not decision(pooled, {'MAM': pooled, 'DJF': bad}, leads)['research_pass']
    assert not decision(pooled, {'MAM': pooled}, leads, 'global')['research_pass']


def test_resampling_recomputes_pooled_ece_and_skips_single_release_bounds():
    first = checked(batch(), 'MAM', CUTS)
    second = checked(batch(), 'DJF', CUTS)
    second['u'][:] = 0.
    both = {k: np.concatenate([first[k], second[k]]) for k in first}
    total = scores(both, CUTS)
    rows = [scores(x, CUTS) for x in (first, second)]
    draws = bootstrap(rows, np.array([[0, 1], [1, 1]]))
    for key in ('misses', 'false', 'ece', 'far', 'pod', 'brier', 'logloss'):
        assert draws['safe'][key][0] == pytest.approx(total['safe'][key])
    assert np.isnan(draws['safe']['pod'][1])
    assert total['safe']['threshold'] is None
    solo = list(intervals('late', 'SON', rows[:1], rows[0], np.zeros((8, 1), dtype=int)))
    assert all(r['low'] is None and r['high'] is None for r in solo)


def test_changed_reference_alarm_count_is_detected():
    row = scores(checked(batch(), 'MAM', CUTS), CUTS)
    archive = {('exchange', 't', 'stable'): dict(row['stable'], false=3)}
    with pytest.raises(ValueError, match='control'):
        controls(archive, 'exchange', 't', row)
