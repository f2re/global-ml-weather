from copy import deepcopy
from datetime import timedelta

import numpy as np
import pytest
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import digest
from scripts import stable72_fit_risk as risk
from scripts.high72_train import model
from scripts.season72_history import times
from test_exchange72_train import fixture
from test_high72_probability import sample


def calendar():
    modern = [utc(f'{year}-01-06T06:00Z') + timedelta(days=i*4)
              for year in (2023, 2024) for i in range(84)]
    dates = [t.isoformat() for t in times() + modern]
    windows = [dict(issue=t, split='train') for t in dates]
    windows += [dict(issue=(utc('2025-01-06T00:00Z') + timedelta(days=20*i)).isoformat(),
                     split='validation') for i in range(16)]
    lock = dict(dates=dates, history={'aux': [dict(order=list(range(72, 240)))]})
    return dict(windows=windows), lock


def test_exact_auxiliary_complement_and_no_test_dates():
    meta, lock = calendar()
    windows = risk.partitions(meta, lock)
    assert [utc(w['issue']) for w in windows['train']] == times()
    assert len(windows['validation']) == 16
    bad = deepcopy(lock)
    bad['history']['aux'][0]['order'][0] = 71
    with pytest.raises(ValueError, match='overlap'):
        risk.partitions(meta, bad)
    meta['windows'][-1]['issue'] = '2026-02-01T00:00Z'
    with pytest.raises(ValueError):
        risk.partitions(meta, lock)


@pytest.mark.parametrize('year,arms', [(2021, ('new', 'base')), (2023, ('aux', 'new')),
                                       (2025, ('aux', 'new')), (2026, ('new', 'base'))])
def test_reject_wrong_pair_before_forecasting(year, arms):
    with pytest.raises(ValueError, match='risk cycle'):
        risk.rollout(None, dict(issue=f'{year}-04-01T00:00Z'), None, dict.fromkeys(arms))


def test_independent_rollout_then_common_support_and_labels(monkeypatch):
    grid, shared, parent, a, b = fixture()
    a['issue'] = '2021-02-03T00:00:00Z'
    for r in b['rows']:
        r['observed_at'] = '2021-02-03T03:00:00Z'
    b['target_surface_pa'] = [98000.] * len(b['rows'])
    nets = {name: model(grid, shared, parent, fraction, 100).eval()
            for name, fraction in [('aux', .04), ('new', .02)]}
    analysis, fields, hashes = risk.rollout(grid, a, torch.device('cpu'), nets)
    assert hashes.keys() == nets.keys() and all(len(h) == 64 for h in hashes.values())
    first, trace = risk.match(grid, analysis, fields, nets, b, 3)
    assert trace['pairs'] == trace['events'] == 1
    assert first.keys() == nets.keys()
    permuted = dict(b, rows=b["rows"][::-1])
    vectors, _ = risk.match(grid, analysis, fields, nets, permuted, 3, vector_targets=True)
    target = {r["variable"]: r["value"] for r in b["rows"]}
    np.testing.assert_array_equal(vectors["aux"]["truth"], [[target["u"], target["v"]]])
    assert vectors["aux"]["background"].shape == (1, 2)
    assert "truth" not in vectors["new"]
    for key in first["aux"]:
        np.testing.assert_array_equal(vectors["aux"][key], first["aux"][key])
    changed = deepcopy(b)
    for row in changed['rows'][:2]:
        row['value'] = 1.
    second, after = risk.match(grid, analysis, fields, nets, changed, 3)
    assert after['events'] == 0 and trace['support_sha256'] == after['support_sha256']
    for arm in first:
        assert not first[arm]['base'].any()
        for k in first[arm].keys() - {'event'}:
            np.testing.assert_array_equal(first[arm][k], second[arm][k])
    # A missing V in just one trajectory invalidates the pair for both heads.
    masks = iter(([True, True, True], [True, False, True]))
    monkeypatch.setattr(risk, 'predict_profiles_batched',
                        lambda *_: (torch.zeros(3), torch.tensor(next(masks))))
    with pytest.raises(ValueError, match='No common wind support'):
        risk.match(grid, analysis, fields, nets, b, 3)


def test_same_validation_control_and_distinct_training_receipts():
    validation = sample(2025)
    data = sample(2022)
    primary = risk.classifier(data, validation, 'aux')
    diagnostic = risk.classifier(dict(data, u=.8 * data['u']), validation, 'new')
    assert primary['training']['core_held_out'] and not diagnostic['training']['core_held_out']
    assert primary['risk_model'] != diagnostic['risk_model']
    for result in (primary, diagnostic):
        assert result['risk_model'] == digest(result['model'])
        assert result['metrics']['train']['events'] == int(data['event'].sum())
        assert result['metrics']['validation']['n'] == len(validation['event'])
        for row in result['model']['validation']['by_lead'].values():
            assert row['hits'] >= row['base_hits']


def test_pressure_level_crosses_terrain_and_uses_only_eligible_thermal_forecast():
    from global_weather.joint_forecast_physics import G0

    field = torch.zeros((3, 1, 1, 6))
    field[:, 0, 0, 4] = G0*torch.tensor([100., 98., 101.])
    terrain = torch.tensor([100.])
    for key in ('aux', 'base'):
        fields = {key: field, 'new': field.flip(0).add(100.)}
        assert risk.above_terrain(fields, terrain).flatten().tolist() == [True, False, True]
    field[0, 0, 0, 4] = torch.nan
    assert not risk.above_terrain({'aux': field}, terrain)[0].any()
