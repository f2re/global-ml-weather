from copy import deepcopy

from scripts.flow72_report import gates
from scripts.gs5_score import gate


def test_gates_require_exact_persistence_and_defined_metrics():
    base = dict(rmse_u=3., rmse_v=2., hits=4, alerts=10, pod=.5)
    new = dict(rmse_u=2., rmse_v=1., hits=4, alerts=8, pod=.5)
    block = dict(n=1, issues=1, base=base, new=new, persistence=base, gfs=base, noaa=base,
                 vs=dict(base=gate(base, new)))
    upper = deepcopy(block)
    data = dict(total=dict(n=24), upper=upper, by_height_m=dict(gt25=upper, rest=dict(n=23)),
                seasons={s: dict(total=dict(block, n=6)) for s in ('DJF', 'MAM', 'JJA', 'SON')},
                by_lead={str(h): block for h in range(3, 73, 3)})
    result = gates(data)
    assert result['all_seasons'] and result['all_leads'] and result['upper_v_no_regression']
    assert not result['scientific_acceptance'] and not result['sufficient_episodes']
    data['seasons']['SON']['total']['persistence'] = dict(base, rmse_u=2.)
    upper['persistence'] = dict(base, rmse_v=.5)
    result = gates(data)
    assert not result['all_seasons'] and not result['upper_v_no_regression']
    upper['n'] = 0
    data['by_height_m']['rest']['n'] = 24
    assert gates(data)['upper_v_no_regression'] is None
