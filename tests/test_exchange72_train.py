from copy import deepcopy

import numpy as np
import pytest
import torch

from global_weather.exchange_core import ExchangeCore
from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.strata_extremes import prepare_pairs
from scripts.anomaly_train import segments, window
from scripts.exchange72_panel import select
from scripts.exchange72_train import extend, model
from test_anomaly_core import example


def fixture():
    torch.manual_seed(461)
    parent, grid, (a, b, _) = example()
    shared = {k: getattr(parent, k) for k in ('std', 'terrain', 'surface_std', 'pressure', 'cells', 'xyz')}
    for k in ('dynamic', 'surface', 'tendency'):
        shared[k] = getattr(parent, k).state_dict()
    b['rows'].append(dict(b['rows'][0], variable='temperature', value=244., units='K'))
    b['scales'] = torch.ones(3)
    return grid, shared, parent, prepare_flow(grid, a, shared['terrain']), b


@pytest.mark.parametrize('branch', ['thermal', 'wind'])
def test_specialist_never_uses_other_targets(branch):
    grid, shared, parent, a, b = fixture()

    def run(target):
        core = model(grid, shared, parent, .04 if branch == 'wind' else 0.)
        groups = segments(grid, utc(a['issue']), target, 4)
        pairs = {s: prepare_pairs(rows, a['issue']) for s, _, rows, _, _ in groups}
        v, _, counts = window(core, grid, (a, target, groups), .2, specialist=branch, strata=(.05, pairs))
        assert (counts.sum() > 0) == (branch == 'wind')
        return v, core.dynamic.weight.grad

    ref, grad = run(b)
    other = deepcopy(b)
    for r in other['rows']:
        if (r['variable'] in ('u', 'v')) != (branch == 'wind'):
            r['value'] += 10.
    other['y'][..., [2, 3] if branch == 'thermal' else [0, 1, 4, 5]] += 20.
    result, changed = run(other)
    assert np.array_equal(ref, result)
    assert torch.equal(grad, changed) and grad.norm() > 0


def test_supplement_is_immutable_and_requires_measured_surface():
    _, shared, _, _, b = fixture()
    b['target_surface_pa'] = [98000.]*3
    r = dict(b['rows'][0], valid=True, observation_id='id')
    v = extend(b, [r], [51000.], shared['std'])
    assert len(v['rows']) == len(v['scales']) == 4 and len(b['rows']) == 3
    with pytest.raises(ValueError):
        extend(v, [r], [51000.], shared['std'])
    with pytest.raises(ValueError):
        extend(b, [r], [49000.], shared['std'])


def test_interlevel_applied_only_to_wind():
    grid, shared, parent, a, _ = fixture()
    core = model(grid, shared, parent, .04)
    assert isinstance(core, ExchangeCore)
    control = model(grid, shared, parent, 0.)
    h, d, before = core.advance(a['state'], a['delta'], a)
    baseline, base = control.step(a['state'], a['delta'], a)
    assert torch.equal(h, baseline)
    assert torch.equal(d[..., [0, 1, 4]], base[..., [0, 1, 4]])
    assert torch.equal(before, base[..., 2:4]) and not torch.equal(before, d[..., 2:4])


def test_replication_never_uses_history_stations():
    sample = dict(first_year=2018, last_year=2026, latitude=38., longitude=78.)
    rows = [dict(sample, id='USM00072403', first_year=2005), dict(sample, id='USM00072572'),
            dict(sample, id='USM00072632')]
    assert select(rows, {'USM00072572'}) == dict(ids=['USM00072632'], cells=1)
