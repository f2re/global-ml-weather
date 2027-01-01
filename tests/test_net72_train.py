"""Admission, unchanged budget and sealed epoch selection for NET72."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from global_weather.grid import build_grid
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import anomaly_train as loop, net72_train as net


def archive():
    def row(t, split='train'):
        return dict(issue=t.isoformat(), split=split, file=t.strftime('%Y%m%dT%H.pt'))

    windows = [row(t) for t in net.times()]
    start = utc('2023-01-04T06:00:00Z')
    windows.extend(row(start + timedelta(days=4*i)) for i in range(168))
    windows.extend(row(datetime.strptime(v, '%Y%m%dT%H').replace(tzinfo=timezone.utc), 'validation')
                   for v in net.VALIDATION)
    return dict(windows=windows, shared=net.SHARED)


def test_seasonal_dates_and_matched_updates():
    plan = read_json(net.PLAN)
    data = archive()
    net.validate_archive(data, plan)
    for changed in (dict(epochs=8), dict(lr=.0005), dict(variants={'expanded': [True, .4]})):
        with pytest.raises(ValueError):
            net.validate_archive(data, {**plan, **changed})
    with pytest.raises(ValueError):
        net.validate_archive(dict(data, shared='other'), plan)
    for patch in (dict(split='test'), dict(issue='2026-01-11T00:00:00Z'),
                  dict(file='../other.pt'), data['windows'][1]):
        changed = archive()
        changed['windows'][0].update(patch)
        with pytest.raises(ValueError):
            net.validate_archive(changed, plan)
    data['windows'][-1].update(issue='2025-12-26T00:00:00Z', file='20251226T00.pt')
    with pytest.raises(ValueError, match='validation'):
        net.validate_archive(data, plan)


def test_target_segments_half_open_and_exhaustive():
    t = utc('2024-02-01T00:00:00Z')
    rows = [dict(latitude=0., longitude=0., value=1., observed_at=(t+dt).isoformat())
            for dt in (timedelta(hours=12), timedelta(hours=12, microseconds=1), timedelta(hours=72))]
    targets = dict(rows=rows, scales=torch.ones(3))
    grid = build_grid(0)
    groups = loop.segments(grid, t, targets, 4)
    assert [g[2] for g in groups] == [rows[:1], rows[1:2], [], [], [], rows[2:]]
    with pytest.raises(ValueError):
        loop.segments(grid, t, targets, 5)
    rows[0]['observed_at'] = t.isoformat()
    with pytest.raises(ValueError, match='Lost targets'):
        loop.segments(grid, t, targets, 4)


def test_selection_earliest_minimum_and_immutable_evidence(tmp_path, monkeypatch):
    """Exercise AdamW, checkpoints and the reader without a real archive or GPU."""
    class Tiny(nn.Module):
        def __init__(self, grid, shared, controlled):
            super().__init__()
            self.dynamic = nn.Linear(1, 1)
            self.tendency = nn.Sequential(nn.Identity(), nn.Linear(1, 1))

    scores = iter([3., 1., 1., 2.])

    def simulate(model, grid, item, coefficient, probe=False):
        assert model.training == torch.is_grad_enabled() == (item == 'update')
        if model.training:
            sum(x.sum() for x in model.parameters()).backward()
        score = 0. if model.training else next(scores)
        return np.array([score, 0., 0., 0., 1., 1.]), {'probe': 1.} if probe else {}

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(loop, 'build_grid', lambda depth: None)
    monkeypatch.setattr(loop, 'load_cache', lambda *args, **kwargs: ({}, dict(train=['update'], validation=['select'])))
    monkeypatch.setattr(loop, 'subprocess', SimpleNamespace(check_output=lambda *a, **kw: 'test'))
    monkeypatch.setattr(loop, 'window', simulate)
    monkeypatch.setattr(loop, 'AnomalyCore', Tiny)
    monkeypatch.setattr(net, 'AnomalyCore', Tiny)
    folder = tmp_path/'fit'
    loop.train(tmp_path, 'sealed', folder, historical=True, seasonal_plan=net.PLAN)
    path = folder/'selected.json'
    lock = read_json(path)
    assert lock['selected']['expanded']['epoch'] == 2

    def restore():
        return net.selected(folder, sha256(path), torch.device('cpu'), None, {}, 'sealed')

    assert not restore().training
    with pytest.raises(FileExistsError):
        loop.train(tmp_path, 'sealed', folder, historical=True, seasonal_plan=net.PLAN)
    original = lock['selected']['expanded']
    lock['selected']['expanded'] = read_json(folder/'expanded/history.json')[2]
    atomic_json(path, lock)
    with pytest.raises(ValueError, match='minimum'):
        restore()
    lock['selected']['expanded'] = original
    atomic_json(path, lock)
    (folder/'expanded/epoch-004.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed'):
        restore()


def test_net72_eligibility_does_not_change_with_the_forecast():
    from scripts.anomaly_train import scoring_support
    phi0 = torch.tensor([[[[120., 0., 0., 0., 200.], [220., 0., 0., 0., 500.]]]])
    x = phi0.repeat(2, 1, 1, 1)
    x[..., 4] = 0.
    terrain = torch.tensor([30.])
    a = {'background': phi0}
    fixed = scoring_support(x, terrain, a, {'target_surface_pa': [90000]})
    assert not fixed[:, :, 0, :].any() and fixed[:, :, 1, :].all()
    assert not scoring_support(x, terrain, a, {}).any()
    x[..., 4] = 2000.
    assert torch.equal(scoring_support(x, terrain, a, {'target_surface_pa': [90000]}), fixed)


def test_network_rejects_leaks_and_duplicate_observation_ids():
    from scripts.net72_inputs import unique
    r = dict(station_id='AAA', valid=True, observation_id='seq1')
    unique([r], set())
    with pytest.raises(ValueError):
        unique([r, r], set())
    with pytest.raises(ValueError):
        unique([r], {'AAA'})
