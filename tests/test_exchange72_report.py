from copy import deepcopy

import pytest

from global_weather.pipeline.io import read_json
from scripts.alert_metrics import SEASONS
from scripts.energy_issuance import stamp
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_report import EXCHANGE, PANEL_HASHES, seasonal_alerts, verify_panels
from scripts.gs5_score import gate
from scripts.net72_report import SCALAR, WIND
from scripts.strata72_report import paired


def test_separate_panels(monkeypatch):
    cfg = read_json(PLAN)
    verify_panels(cfg)
    monkeypatch.setitem(PANEL_HASHES, 'fresh', PANEL_HASHES['previous'])
    with pytest.raises(ValueError, match='panel registry'):
        verify_panels(cfg)


def test_branch_and_target_contrasts_have_the_right_reference():
    dates, _ = schedule(read_json(PLAN))
    wind, scalar = {}, {}
    # Isolate contributions. One SON issue is missing for all methods.
    vector = dict.fromkeys((*EXCHANGE.methods, 'gfs'), 8.)
    vector.update(flux=7., wind=6., standard=6., new=5.)
    other = dict.fromkeys(vector, 4.)
    other.update(thermal=3., standard=3., new=3.)
    for i, t in enumerate(dates):
        n = 0 if i == 7 else 1
        wind[t.isoformat()] = dict(n=n, **{m: {'rmse_'+k: v for k in WIND} for m, v in vector.items()})
        scalar[stamp(t, 'both')] = dict(total={k: dict(n=n, rmse=other) for k in SCALAR})

    def scores(period):
        return paired(period, dict(by_issue=wind), dict(coverage=scalar), spec=EXCHANGE)

    full = scores(dates)
    assert set(full) == {'flux_minus_base', 'wind_minus_flux', 'thermal_minus_base', 'standard_minus_wind',
                         'standard_minus_thermal', 'new_minus_standard', 'new_minus_base',
                         'new_minus_persistence', 'new_minus_noaa', 'new_minus_gfs'}
    for key in ('flux_minus_base', 'wind_minus_flux', 'new_minus_standard'):
        assert full[key]['u']['delta'] == -1
        assert full[key]['height']['delta'] == 0
    for key in ('thermal_minus_base', 'standard_minus_wind'):
        assert full[key]['v']['delta'] == 0
        assert full[key]['temperature']['delta'] == -1
    assert full['standard_minus_thermal']['speed']['delta'] == -2
    assert full['new_minus_base']['v']['n'] == 7
    assert scores(dates[:6])['new_minus_base']['v']['releases'] == 6
    late = scores(dates[6:])['new_minus_base']['v']
    assert late['n'] == 1 and late['interval95'] is None


def test_seasonal_recall_loss_must_be_visible():
    def row(hits, alerts):
        base = dict(hits=14, alerts=20, pod=.7)
        new = dict(hits=hits, alerts=alerts, pod=hits/20)
        return dict(base=base, new=new, vs=dict(base=gate(base, new)))

    block = dict(by_lead={str(h): row(15, 20) for h in range(3, 73, 3)})
    data = dict(seasons={k: deepcopy(block) for k in SEASONS})
    son = data['seasons']['SON']['by_lead']
    son['42'] = row(13, 13)  # FAR drops to zero, yet one event is lost.
    son['3'] = row(0, 0)
    out = seasonal_alerts(data)
    assert out['DJF']['lost_hits'] == {}
    assert len(out['DJF']['alerts']['pass']) == 24
    assert out['SON']['alerts']['fail'] == [42]
    assert out['SON']['alerts']['undefined'] == [3]
    assert out['SON']['lost_hits']['42'] == {'base': 14, 'new': 13}
    son['42']['vs']['base']['status'] = 'pass'
    with pytest.raises(ValueError, match='seasonal FAR'):
        seasonal_alerts(data)
    del son['72']
    with pytest.raises(ValueError, match='lead coverage'):
        seasonal_alerts(data)
