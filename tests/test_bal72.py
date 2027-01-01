import numpy as np
import pytest
import torch

from scripts.bal72 import PLAN, rank, read_json, variants, budgeted
from scripts.bal72_calendar import calendar


def fixture():
    cfg = read_json(PLAN)
    def row():
        return {'n': 200, 'available': dict.fromkeys(variants(cfg), 200),
                'rmse': dict.fromkeys(variants(cfg), 1.)}
    return cfg, dict(total={c:row() for c in cfg['metrics']}, by_height_m={'gt25': {'v': row()}})


def test_locked_calendar():
    cfg = read_json(PLAN)
    assert len(calendar(cfg)) == 8
    cfg['issues'][0] = '2026-01-11T06:00:00Z'
    with pytest.raises(ValueError):
        calendar(cfg)


def test_select_ties_and_regressions():
    cfg, report = fixture()
    names = list(variants(cfg))
    assert len(names) == 12
    assert rank(report, cfg)[0] == names[0]
    report['total']['u']['rmse'][names[1]] = .8
    assert rank(report, cfg)[0] == names[1]
    report['by_height_m']['gt25']['v']['rmse'][names[1]] = 1.02
    assert rank(report, cfg)[0] == names[0]
    report['by_height_m']['gt25']['v']['n'] = 0
    assert rank(report, cfg)[0] == names[1]
    report['total']['temperature']['available'][names[1]] = 197
    assert rank(report, cfg)[0] == names[0]


def test_missing_primary_metric_fails_closed():
    cfg, report = fixture()
    report['total']['temperature']['n'] = 0
    with pytest.raises(ValueError):
        rank(report, cfg)


def test_budgeted_release_and_overrun():
    w = torch.ones(2, 3)
    zero = torch.zeros(2, 3, 2)
    force = torch.ones_like(zero)
    u = zero
    for _ in range(8):
        budgeted(u, u+force/8, force/8, w)
        u = u+force/8
    assert torch.equal(u, force)
    with pytest.raises(FloatingPointError):
        budgeted(zero, force, zero, w)
    with pytest.raises(FloatingPointError):
        budgeted(zero, force*np.nan, force, w)


def test_empty_thermodynamic_ledger_is_not_a_forecast(tmp_path):
    from scripts.season72_thermo_fetch import run
    from global_weather.pipeline.io import atomic_json, sha256
    directory = tmp_path/'gfs'
    directory.mkdir()
    index = directory/'index.json'
    atomic_json(index, {'20260131T18_both': {}})
    with pytest.raises(ValueError, match='unexpected GFS cycles'):
        run(tmp_path, sha256(index), plan=PLAN, cycles=[])
    assert not (tmp_path/'thermo/index.json').exists()


def test_blocked_even_with_equal_winds_and_missing_leads():
    from scripts.bal72_report import acceptance
    from scripts.gs5_score import gate
    method = dict(alerts=0, hits=0, pod=None, rmse_u=2., rmse_v=3.)
    def row(n):
        return dict(n=n, issues=2, new=method, base=method, noaa=method, gfs=method,
                    vs={'base':gate(method, method)})
    wind = dict(total=row(24), upper=row(0), by_height_m=dict(gt25=row(0), unknown=row(24)),
                by_lead={str(3*i):row(1) for i in range(1,25)},
                seasons={s:dict(total=row(6)) for s in ('DJF', 'MAM', 'JJA', 'SON')})
    result = acceptance(wind)
    assert not result['scientific_acceptance'] and not result['all_seasons']
    assert not result['all_leads'] and len(result['alerts']['undefined']) == 24
    assert not result['sufficient_episodes'] and result['upper_v_no_regression'] is None
    del wind['by_lead']['72']
    with pytest.raises(ValueError, match='Incomplete'):
        acceptance(wind)
