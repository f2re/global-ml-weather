from copy import deepcopy

import pytest

from global_weather.pipeline.io import read_json
from scripts.alert_metrics import SEASONS
from scripts.energy_issuance import stamp
from scripts.gs5_score import gate
from scripts.high72_audit import check_seasons
from scripts.high72_calendar import PLAN, schedule
from scripts.high72_report import HIGH, PANEL_HASHES, seasonal_alerts, verify_panels
from scripts.net72_report import SCALAR, WIND
from scripts.strata72_audit import LEADS, verify_differences
from scripts.strata72_report import paired


def test_five_disjoint_high72_panels(monkeypatch):
    cfg = read_json(PLAN)
    verify_panels(cfg)
    with pytest.raises(ValueError, match='panel registry'):
        verify_panels(dict(cfg, exchange_holdout=PANEL_HASHES['previous']))
    monkeypatch.setitem(PANEL_HASHES, 'fresh', PANEL_HASHES['exchange'])
    with pytest.raises(ValueError, match='panel registry'):
        verify_panels(cfg)


def test_ablation_contrasts_on_paired_dates():
    dates, _ = schedule(read_json(PLAN))
    vector = dict(base=7., full=8., upper=6., wide=5., standard=4., new=3.,
                  persistence=9., noaa=10., gfs=2.)
    wind, scalar = {}, {}
    for i, t in enumerate(dates):
        n = 0 if i == 7 else 1
        wind[t.isoformat()] = dict(n=n, **{m: {'rmse_'+k: v for k in WIND} for m, v in vector.items()})
        scalar[stamp(t, 'both')] = dict(total={k: dict(n=n, rmse=dict.fromkeys(vector, 2.)) for k in SCALAR})

    def scores(period):
        result = paired(period, dict(by_issue=wind), dict(coverage=scalar), spec=HIGH)
        verify_differences(result, wind, scalar, period, spec=HIGH)
        return result

    full = scores(dates)
    assert {k: v['u']['delta'] for k, v in full.items()} == dict(
        full_minus_base=1, upper_minus_base=-1, upper_minus_full=-2, wide_minus_upper=-1,
        standard_minus_wide=-1, new_minus_standard=-1, new_minus_wide=-2, new_minus_base=-4,
        new_minus_persistence=-6, new_minus_noaa=-7, new_minus_gfs=1)
    assert all(r['height']['delta'] == 0 for r in full.values())
    assert full['new_minus_base']['v']['n'] == 7
    late = scores(dates[6:])['new_minus_base']['v']
    assert late['n'] == 1 and late['interval95'] is None
    full['upper_minus_full']['v']['delta'] *= -1
    with pytest.raises(ValueError, match='paired difference'):
        verify_differences(full, wind, scalar, dates, spec=HIGH)


def test_seasonal_warning_checks_every_physical_variant():
    def row(hits, alerts):
        base = dict(hits=14, alerts=20, pod=.7, far=.3, misses=6, false=6)
        new = dict(hits=hits, alerts=alerts, pod=hits/20, far=(alerts-hits)/alerts if alerts else None,
                   misses=20-hits, false=alerts-hits)
        entries = {k: dict(base) for k in (*HIGH.methods, 'gfs')}
        entries['new'] = new
        return dict(n=40, events=20, **entries, vs=dict(base=gate(base, new)))

    data = dict(seasons={s: dict(by_lead={h: row(15, 20) for h in LEADS}) for s in SEASONS})
    son = data['seasons']['SON']['by_lead']
    son['42'] = row(13, 13)
    son['3'] = row(0, 0)
    report = dict(seasonal_alerts=seasonal_alerts(data))
    check_seasons(data, report)
    summary = report['seasonal_alerts']['SON']
    assert summary['lost_hits']['42'] == {'base': 14, 'new': 13}
    assert summary['alerts']['fail'] == [42] and summary['alerts']['undefined'] == [3]
    edited = deepcopy(report)
    edited['seasonal_alerts']['SON']['lost_hits'].clear()
    with pytest.raises(ValueError, match='seasonal warning'):
        check_seasons(data, edited)
    son['6']['wide']['false'] += 1
    with pytest.raises(ValueError, match='wide'):
        check_seasons(data, report)
