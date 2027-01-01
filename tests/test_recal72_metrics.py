"""Counterexamples to false progress in the paired RECAL72 comparison."""
import numpy as np
import pytest

from global_weather.high72_probability import metrics
from scripts import recal72_metrics as m


def sample():
    x = dict(u=np.array([30., 0., 0., -40.]), v=np.array([0., 29., 20., 0.]),
             pressure=np.array([10., 80., 1000., 997.]), lead=np.array([6, 9, 12, 72]),
             lat=np.array([66.5, 10., 30., -55.]))
    for name in m.WINDS:
        x[name + '_u'] = x['u'].copy()
        x[name + '_v'] = x['v'].copy()
    for name in m.PROBS:
        x[name] = np.array([.5, 1., .1, 0.])
    return x


CUTS = dict.fromkeys(m.PROBS, .5)


@pytest.mark.parametrize('key,value', [
    ('stable_u', np.nan), ('raw', 1.01), ('pressure', 90000.), ('lat', 91.), ('lead', 11),
])
def test_no_silent_pair_drops(key, value):
    x = sample()
    x[key][0] = value
    with pytest.raises(ValueError):
        m.validate(x)


def test_independent_metrics_and_boundary():
    x = sample()
    x['new_u'][0] += 2.
    row = m.scores(x, CUTS)
    assert row['new']['rmse_u'] == 1.
    assert row['new']['mae_u'] == row['new']['bias_u'] == .5
    assert row['new']['hits'] == 2
    p = row['seasonal']
    assert p['hits'] == p['false'] == p['misses'] == 1
    assert p['pod'] == p['far'] == .5
    ref = metrics(np.array([True, False, False, True]), x['seasonal'])
    for key in ('brier', 'logloss', 'ece'):
        assert p[key] == pytest.approx(ref[key])


def test_missing_lead_and_undefined_gate():
    row = m.scores(sample(), CUTS, np.zeros(4, dtype=bool))
    assert row['new']['rmse_u'] is None
    assert row['seasonal']['brier'] is None
    assert m.gate(row['flow'], row['seasonal'], strict=True) == 'undefined'


def test_fewer_alerts_can_hide_lost_events():
    ref = dict(alerts=100, hits=80, events=100)
    loss = dict(alerts=80, hits=79, events=100)
    edge = dict(alerts=100, hits=85, events=100)
    assert m.gate(ref, loss) == 'fail'
    assert m.gate(ref, edge, strict=True) == 'pass'
    assert m.gate(ref, ref) == 'fail'


def test_resampling_preserves_seasons_and_pairs():
    array = m.draws(['SON', 'DJF', 'MAM', 'JJA'] * 2, late=False)
    assert array.shape == (2000, 8)
    assert np.all(np.sort(array % 4, axis=1) == np.repeat(np.arange(4), 2))
    assert np.array_equal(array, m.draws(['SON', 'DJF', 'MAM', 'JJA'] * 2, late=False))
    with pytest.raises(ValueError):
        m.draws(['SON'] * 8, late=False)


def test_bootstrap_recomputes_pooled_rmse_and_ece():
    x = sample()
    x['new_u'][0] += 2.
    x['seasonal'] = np.full(4, .5)
    rows = [m.scores(x, CUTS, mask) for mask in (np.arange(4) == 0, np.arange(4) != 0)]
    pooled = m.resampled(rows, np.array([[0, 1], [0, 0]]))
    # Unequal issue sizes, calibration residuals cancel only when pooled first.
    assert np.allclose(pooled['new']['rmse_u'], [1., 2.])
    assert np.allclose(pooled['seasonal']['ece'], [0., .5])


def test_seasonal_failure_survives_better_pooled_scores():
    records = m.scores(sample(), CUTS)
    records['stable_wind'].update(rmse_u=10., rmse_v=10.)
    records['seasonal'].update(brier=.01, logloss=.01, ece=.01, alerts=2, hits=2)
    bad = m.scores(sample(), CUTS)
    result = m.decision(records, {'DJF': bad}, {h: records for h in m.LEADS})
    assert result['warnings'] == {'all': 'pass', 'DJF': 'fail'}
    assert not result['research_pass']


def test_paired_baseline_change_is_fatal():
    rows = m.scores(sample(), CUTS)
    old = {'n': 4, 'events': 2, 'stable': rows['stable_wind'], 'base': rows['flow'],
           'noaa': rows['noaa'], 'persistence': rows['persistence'], 'stable_map': rows['stable']}
    m.controls('late', old, rows)
    old['base'] = dict(old['base'], rmse_v=.01)
    with pytest.raises(ValueError, match='physical control'):
        m.controls('late', old, rows)


def test_gfs_only_on_supported_cohorts():
    x = sample()
    with pytest.raises(ValueError):
        m.validate(x, gfs=True)
    x.update(gfs_u=x['u'], gfs_v=x['v'])
    assert m.scores(m.validate(x, gfs=True), CUTS)['gfs']['rmse_u'] == 0.
    with pytest.raises(ValueError):
        m.validate(x)
