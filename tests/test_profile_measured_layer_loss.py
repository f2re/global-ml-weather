from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
from types import SimpleNamespace

import pytest
import torch

from global_weather.analysis import observation_operator
from global_weather.profile_physics import PhysicalPolicy, RD, parse_policy, physical_objective
from global_weather.vertical import PRESSURE_HPA


ISSUE = datetime(2023, 6, 1, tzinfo=timezone.utc)
SIX_HOUR_FRAME = SimpleNamespace(valid_time=ISSUE)
AXIS_PA = torch.tensor(PRESSURE_HPA) * 100.0


class FixedNorms:
    humidity_transform = 'identity'

    @staticmethod
    def at(variable, pressure):
        if variable == 0:
            return 270., 2. if pressure == 100_000 else 4., True
        return 0., 100. if variable == 4 else 1., True


def measured(variable, identity, *, pressure=97_500., value=0., **metadata):
    return dict({
        'observation_id': identity, 'profile_id': 'launch-a', 'provider': 'analytic-fixture',
        'observed_at': ISSUE + timedelta(hours=1), 'latitude': 60., 'longitude': 20.,
        'variable': variable, 'pressure_pa': pressure, 'value': value,
    }, **metadata)


def evaluate(monkeypatch, rows, predictions, policy):
    model = SimpleNamespace(normalization=FixedNorms(), grid=None, pressure_pa=AXIS_PA)
    monkeypatch.setattr(observation_operator, '_prediction',
                        lambda frames, grid, row, axis, neighbours: (predictions[row['observation_id']], (0,)))
    return physical_objective(model, [SIX_HOUR_FRAME], rows, policy)


def test_wind_gradient_retains_all_exact_pairs_in_one_pressure_bin(monkeypatch):
    rows = [measured(v, f'{v}-{p}', pressure=p) for p in (97_500., 97_600.) for v in ('u', 'v')]
    predictions = {row['observation_id']: torch.tensor(float(index + 1), requires_grad=True)
                   for index, row in enumerate(rows)}
    loss, counts, _ = evaluate(monkeypatch, rows, predictions, PhysicalPolicy(coupled_wind_loss=True))
    assert counts == [0, 0, 2, 2, 0]
    loss.backward()
    assert all(value.grad is not None and value.grad > 0 for value in predictions.values())


@pytest.mark.parametrize('other_level_metadata', [
    {'pressure': 97_600.},
    {'observed_at': ISSUE + timedelta(hours=1, seconds=50)},
    {'latitude': 60.1},
])
def test_inexact_wind_components_keep_scalar_losses(monkeypatch, other_level_metadata):
    rows = [measured('u', 'u'), measured('v', 'v', **other_level_metadata)]
    predictions = {'u': torch.tensor(4.), 'v': torch.tensor(6.)}
    scalar_loss, _, _ = evaluate(monkeypatch, rows, predictions, PhysicalPolicy())
    vector_loss, counts, _ = evaluate(monkeypatch, rows, predictions, PhysicalPolicy(coupled_wind_loss=True))
    assert counts == [0, 0, 1, 1, 0]
    torch.testing.assert_close(vector_loss, scalar_loss)


def test_ambiguous_wind_component_duplicates_keep_all_scalar_gradients(monkeypatch):
    rows = [measured(v, k) for v, k in (('u', 'u-first'), ('u', 'u-second'), ('v', 'v'))]
    predictions = {key: torch.tensor(float(i + 4), requires_grad=True)
                   for i, key in enumerate(('u-first', 'u-second', 'v'))}
    scalar_loss, _, _ = evaluate(monkeypatch, rows, predictions, PhysicalPolicy())
    vector_loss, counts, _ = evaluate(monkeypatch, rows, predictions, PhysicalPolicy(coupled_wind_loss=True))
    assert counts == [0, 0, 2, 1, 0]
    torch.testing.assert_close(vector_loss, scalar_loss)
    vector_loss.backward()
    assert all(value.grad is not None and value.grad > 0 for value in predictions.values())


def test_measured_layer_hypsometry_uses_fixed_sigma_and_cancels_column_shift(monkeypatch):
    p0, p1 = 100_000., 90_000.
    span = math.log(p0 / p1)
    observed_phi = RD * 270. * span
    rows = [measured('geopotential', 'bottom', pressure=p0),
            measured('geopotential', 'top', pressure=p1, value=observed_phi)]
    temperature_error = 3.
    lower = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    upper = torch.tensor(observed_phi + RD * temperature_error * span, dtype=torch.float64, requires_grad=True)
    predictions = {'bottom': lower, 'top': upper}
    baseline = PhysicalPolicy(bias_weight=.15)
    policy = replace(baseline, hydrostatic_thickness_weight=.4)

    pointwise_loss, _, _ = evaluate(monkeypatch, rows, predictions, baseline)
    measured_loss, counts, report = evaluate(monkeypatch, rows, predictions, policy)

    assert counts == [0, 0, 0, 0, 2]
    assert report['hydrostatic_thickness_pairs'] == 1
    assert report['hydrostatic_thickness_rmse_k'] == pytest.approx(temperature_error)
    assert report['hydrostatic_thickness_loss'] == pytest.approx(.5)
    assert report['loss_without_thickness'] == pytest.approx(float(pointwise_loss.detach()))
    assert float((measured_loss - pointwise_loss).detach()) == pytest.approx(.2)
    bottom_grad, top_grad = torch.autograd.grad(measured_loss - pointwise_loss, (lower, upper))
    assert bottom_grad.item() == pytest.approx(-.4 / (3. * RD * span))
    assert top_grad.item() == pytest.approx(.4 / (3. * RD * span))

    shifted = {key: value + 6000. for key, value in predictions.items()}
    _, _, shifted_report = evaluate(monkeypatch, rows, shifted, policy)
    assert shifted_report['hydrostatic_thickness_loss'] == pytest.approx(report['hydrostatic_thickness_loss'])
    assert shifted_report['loss_without_thickness'] > report['loss_without_thickness']


@pytest.mark.parametrize('endpoint', [
    {'pressure': 99_000.},
    {'pressure': 70_000.},
    {'pressure': 90_000., 'observed_at': ISSUE + timedelta(hours=1, seconds=1)},
    {'pressure': 90_000., 'longitude': 20.001},
    {'pressure': 90_000., 'profile_id': 'launch-b'},
    {'pressure': 90_000., 'provider': 'different-provider'},
])
def test_layer_loss_omits_invalid_or_unsupported_pairs(monkeypatch, endpoint):
    rows = [measured('geopotential', 'bottom', pressure=100_000.),
            measured('geopotential', 'top', **endpoint)]
    predictions = {'bottom': torch.tensor(0.), 'top': torch.tensor(1000.)}
    loss, _, report = evaluate(monkeypatch, rows, predictions, PhysicalPolicy(hydrostatic_thickness_weight=.2))
    assert report['hydrostatic_thickness_pairs'] == 0
    assert report['hydrostatic_thickness_rmse_k'] is None
    assert report['hydrostatic_thickness_loss'] == 0
    assert loss.item() == report['loss_without_thickness']


def test_zero_layer_weight_preserves_original_policy_payload():
    policy = PhysicalPolicy()
    assert 'hydrostatic_thickness_weight' not in policy.payload()
    assert parse_policy(policy.payload()) == policy
    assert parse_policy({'hydrostatic_thickness_weight': .2}).payload()['hydrostatic_thickness_weight'] == .2
    for invalid in (-.01, 1.01, True, float('nan')):
        with pytest.raises(ValueError, match='hydrostatic_thickness_weight'):
            parse_policy({'hydrostatic_thickness_weight': invalid})


def test_pressure_coverage_marks_only_pairs_accepted_by_operator(monkeypatch):
    rows = [measured('u', 'accepted', pressure=97_500.), measured('v', 'outside', pressure=20_000.)]
    monkeypatch.setattr(observation_operator, '_prediction',
                        lambda frames, grid, row, axis, neighbours:
                        (torch.tensor(2.), (0,)) if row['observation_id'] == 'accepted' else None)
    model = SimpleNamespace(normalization=FixedNorms(), grid=None, pressure_pa=AXIS_PA)
    _, _, report = physical_objective(model, [SIX_HOUR_FRAME], rows, PhysicalPolicy())
    assert report['accepted_by_level'][PRESSURE_HPA.index(975)] == [0, 0, 1, 0, 0]
    assert report['accepted_by_level'][PRESSURE_HPA.index(200)] == [0, 0, 0, 0, 0]


def test_batched_profile_loss_matches_scalar_and_gradient():
    from global_weather.grid import build_grid
    from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES

    grid = build_grid(0)
    model = SimpleNamespace(normalization=FixedNorms(), grid=grid, pressure_pa=AXIS_PA)
    generator = torch.Generator().manual_seed(20261209)
    fields = torch.randn((2, grid.n_cells, 37, 6), dtype=torch.float64, generator=generator,
                         requires_grad=True)
    frames = [
        SimpleNamespace(valid_time=ISSUE + timedelta(hours=3 * index), profiles=values,
                        profile_mask=torch.ones(values.shape[:2], dtype=torch.bool),
                        profile_variable_mask=torch.ones(values.shape, dtype=torch.bool),
                        wind_basis='local_enu_vector')
        for index, values in enumerate(fields)
    ]
    rows = [
        measured(variable, variable, pressure=91_700., units=PROFILE_UNITS[PROFILE_VARIABLES.index(variable)])
        for variable in ('temperature', 'u', 'v', 'geopotential')
    ]
    policy = PhysicalPolicy(coupled_wind_loss=True)
    scalar, scalar_counts, scalar_report = physical_objective(model, frames, rows, policy)
    batch, batch_counts, batch_report = physical_objective(
        model, frames, rows, replace(policy, batched_profile_operator=True),
    )
    reference, = torch.autograd.grad(scalar, fields, retain_graph=True)
    actual, = torch.autograd.grad(batch, fields)
    assert batch_counts == scalar_counts
    assert batch_report['accepted_by_level'] == scalar_report['accepted_by_level']
    torch.testing.assert_close(batch, scalar)
    torch.testing.assert_close(actual, reference)
