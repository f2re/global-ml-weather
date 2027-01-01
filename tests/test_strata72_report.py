from copy import deepcopy

import pytest

from global_weather.pipeline.io import read_json
from scripts.alert_metrics import SEASONS
from scripts.energy_issuance import stamp
from scripts.gs5_score import gate
from scripts.net72_report import SCALAR, WIND
from scripts.strata72_report import (FRESH, METHODS, PLAN, SCALARS, VECTORS, check_sources,
                                     paired, schedule, seasonal, wind_summary)


def test_paired_effect_is_by_whole_issue_and_observation_weight():
    dates = schedule(read_json(PLAN))[0][:2]
    wind, scalar = {}, {}
    for t, n, score in zip(dates, (1, 3), (1., 3.), strict=True):
        metrics = dict.fromkeys((*METHODS, 'gfs'), 2.)
        metrics['new'] = score
        wind[t.isoformat()] = dict(n=n, **{m: {'rmse_'+k: val for k in WIND} for m, val in metrics.items()})
        scalar[stamp(t, 'both')] = dict(total={k: dict(n=n, rmse=metrics) for k in SCALAR})
    result = paired(dates, dict(by_issue=wind), dict(coverage=scalar))
    for name in ('standard', 'joint', 'base', 'persistence', 'noaa', 'gfs'):
        for k in (*WIND, *SCALAR):
            r = result['new_minus_'+name][k]
            assert r['releases'] == 2 and r['n'] == 4 and r['wins'] == 1
            assert r['delta'] == pytest.approx(7**.5 - 2)
            assert r['interval95'] == pytest.approx([-1., 1.])
    assert result['joint_minus_height']['v']['delta'] == 0
    assert result['joint_minus_moving']['v']['delta'] == 0


def test_son_separate_and_rejects_inconsistent_pair_counts():
    dates, gaps = schedule(read_json(PLAN))
    scalar = dict(coverage={stamp(t, 'both'): dict(total=dict(temperature=dict(n=1))) for t in dates})
    wind = dict(by_issue={t.isoformat(): dict(n=1) for t in dates}, seasons={})
    seasons = {}
    for key, n in zip(SEASONS, (2, 2, 2, 3), strict=True):
        wind['seasons'][key] = dict(total=dict(n=n), upper=dict(n=0))
        seasons[key] = dict(total=dict(temperature=dict(n=n)))
    report = seasonal(dates, wind, scalar, seasons)
    assert report['SON']['issues'] == [t.isoformat() for t in dates[6:]]
    assert all(min(gaps[t].values()) > 84 for t in report['SON']['issues'])
    wind['seasons']['SON']['total']['n'] += 1
    with pytest.raises(ValueError, match='seasonal'):
        seasonal(dates, wind, scalar, seasons)


def test_unmatched_targets_or_receipts_stop_report():
    row = dict(raw=8, measured_ps=1, humidity_excluded=0, by_site={}, sites=[], unique=5, admitted=5, launches=1)
    a = dict(gfs=VECTORS, thermo=SCALARS, policy='p', holdout=FRESH, bytes={}, coverage={'t': row},
             files={'wind.json': 'a', 'wind.csv': 'b'})
    b = deepcopy(a)
    b['files'] = dict.fromkeys(['thermo.csv', 'thermo.json', *(f'thermo_{s}.json' for s in SEASONS)])
    timed = dict(a, coverage={'t': dict(row, raw=5, unknown_level_time=3)})
    check_sources(a, b, timed, FRESH)
    with pytest.raises(ValueError, match='inputs'):
        check_sources(a, b, timed, 'other')
    with pytest.raises(ValueError, match='receipts'):
        check_sources(a, dict(b, files={}), timed, FRESH)
    b['coverage']['t']['measured_ps'] = 0
    with pytest.raises(ValueError, match='population'):
        check_sources(a, b, timed, FRESH)


def test_missing_alerts_or_lost_hits_block_gate_even_if_pooled_far_improves():
    t = schedule(read_json(PLAN))[0][0]
    base = dict(rmse_u=2., rmse_v=2., hits=10, alerts=20, pod=1.)
    new = dict(rmse_u=1., rmse_v=1., hits=10, alerts=16, pod=1.)
    block = dict(n=20, events=10, issues=1, base=base, standard=base, new=new, persistence=base,
                 noaa=base, gfs=base, vs=dict(base=gate(base, new)))
    leads = {str(h): deepcopy(block) for h in range(3, 73, 3)}
    upper = deepcopy(block)
    data = dict(csv_sha256='x', total=dict(n=480), upper=upper, by_lead=leads,
                by_height_m=dict(gt25=upper, rest=dict(n=460)),
                by_issue={t.isoformat(): dict(n=480, observed=510)},
                seasons={s: dict(total=dict(block, n=120)) for s in SEASONS})
    source = dict(files={'wind.csv': 'x'}, coverage={stamp(t, 'both'): dict(wind_common=480, wind_observed=510)})
    assert wind_summary(data, source, [t])['decisions']['all_leads']
    for lead, hits in (('3', 0), ('72', 9)):
        row = leads[lead]
        row['new'].update(alerts=hits, hits=hits, pod=hits/10.)
        row['vs']['base'] = gate(row['base'], row['new'])
    upper['persistence']['rmse_v'] = .5
    result = wind_summary(data, source, [t])
    decision = result['decisions']
    assert not decision['all_leads'] and not decision['upper_v_no_regression']
    assert decision['alerts']['undefined'] == [3]
    assert decision['alerts']['fail'] == [72]
    assert result['by_lead']['72']['vs']['base']['reduction'] == 50.
    assert not decision['scientific_acceptance']
