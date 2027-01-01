"""LOSS72 controls and training receipts, no real forecasts or observations."""
from copy import deepcopy

import pytest
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import read_json, sha256
from global_weather.strata_extremes import prepare_pairs
from scripts import loss72_core as loss
from scripts.anomaly_train import segments, window
from test_exchange72_train import fixture


def test_ablation_changes_exactly_one_factor():
    cfg = read_json(loss.STABLE)
    assert loss.policy(cfg, 'plain') == dict(fraction=.04, tail=0., extra=0.)
    assert loss.policy(cfg, 'zero') == dict(fraction=0., tail=.2, extra=.05)
    with pytest.raises(ValueError, match='Unknown'):
        loss.policy(cfg, 'mixed')


@pytest.mark.parametrize('arm', loss.ARMS)
def test_wind_branch_retains_finite_gradients_and_matched_support(arm):
    cfg = read_json(loss.STABLE)
    grid, shared, _, a, b = fixture()
    model = loss.core_for(grid, shared, 'cpu', cfg, arm)
    spec = loss.policy(cfg, arm)
    groups = segments(grid, utc(a['issue']), b, 4)
    pairs = {s: prepare_pairs(rows, a['issue']) for s, _, rows, _, _ in groups}
    metrics, gradients, counts = window(model, grid, (a, b, groups), spec['tail'], True,
                                        specialist='wind', strata=(spec['extra'], pairs), loss_weight=.25)
    assert counts[:, 0].sum() == 1
    assert all(gradients[k] > 0 for k in ('profile_2', 'profile_3', 'station_2', 'station_3'))
    total, profile, station, tail, extra = metrics[:5]
    assert tail > 0 and extra > 0
    assert total == pytest.approx(profile + .5*station + spec['tail']*tail + spec['extra']*extra)
    if arm == 'zero':
        _, after, before = model.advance(a['state'], a['delta'], a)
        assert torch.equal(after[..., 2:4], before)


def test_receipt_seals_masks_schedule_objective_and_selection():
    cfg = read_json(loss.STABLE)
    ref = loss.reference(cfg)
    lock = dict(identity=dict(ref['identity'], loss_plan=sha256(loss.PLAN), reference=loss.REFERENCE),
                dates=ref['dates'], extra=ref['extra'], history={}, selected={},
                gradients=dict.fromkeys(loss.ARMS), test_targets_read=False)
    for arm in loss.ARMS:
        spec = loss.policy(cfg, arm)
        rows = deepcopy(ref['history']['new'])
        for row in rows:
            row.update(policy=spec, fraction=spec['fraction'])
            if arm == 'plain':
                for split in ('train', 'validation'):
                    m = row[split]
                    m['objective'] = m['profile'] + .5*m['station']
        lock['history'][arm] = rows
        lock['selected'][arm] = loss.choose(rows, 2)
    assert set(loss.selected_epochs(lock, cfg)) == set(loss.ARMS)
    for key in ('order', 'weights', 'fraction', 'policy'):
        corrupted = deepcopy(lock)
        corrupted['history']['plain'][0][key] = None
        with pytest.raises(ValueError):
            loss.selected_epochs(corrupted, cfg)
    for key in ('events', 'objective', 'by_lead'):
        corrupted = deepcopy(lock)
        corrupted['history']['plain'][0]['train'][key] = -1
        with pytest.raises(ValueError):
            loss.selected_epochs(corrupted, cfg)
    lock['selected']['zero'] = None
    with pytest.raises(ValueError, match='validation'):
        loss.selected_epochs(lock, cfg)
