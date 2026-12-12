"""Synthetic program checks; these do not certify weather forecast skill."""
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from global_weather.grid import build_pyramid
from global_weather.joint_observation_model import JointObservationModel


class Norm:
    humidity_transform = 'identity'

    def arrays(self):
        mean = np.tile([270., .003, 0., 0., 30000.], (37, 1))
        std = np.tile([10., .003, 10., 10., 10000.], (37, 1))
        return mean, std, np.ones((37, 5), bool)

    def at(self, variable, pressure):
        return 0., 1., True

    def normalize(self, variable, value, pressure):
        return np.asarray(float(value)/100.)


def model():
    return JointObservationModel(build_pyramid(0)[0], Norm(), [[0., 0.], [45., 20.]],
                                 np.ones(6), np.ones((12, 2, 6)), hidden=16)


def test_joint_surface_and_profile_decoder_gradients_and_nan_mask():
    net = model()
    x = torch.randn(12, 2, 6)
    mask = torch.ones_like(x, dtype=torch.bool)
    x[0, 0, 2] = float('nan'); mask[0, 0, 2] = False
    frames = net([], datetime(2021, 2, 5, tzinfo=timezone.utc),
                 surface_inputs=x, surface_mask=mask, horizon_hours=3)
    assert frames[-1].profiles.shape == (12, 37, 6)
    assert not frames[-1].profile_variable_mask[..., 5].any()
    assert torch.isnan(frames[-1].profiles[..., 5]).all()
    assert torch.isfinite(frames[-1].profiles[..., :5]).all()
    surface = frames[-1].native_physical
    assert (surface[..., 0] > 0).all()
    assert (surface[..., 1] > 0).all()
    assert (surface[..., 1] <= surface[..., 0]).all()
    assert (surface[..., 4:] > 0).all()
    reconstructed = net.surface_monthly[frames[-1].valid_time.month-1] + frames[-1].native_normalized*net.surface_scales
    assert torch.allclose(reconstructed, surface)
    loss = frames[-1].native_normalized.square().mean() + (frames[-1].profiles[..., :5]/net.std).square().mean()
    loss.backward()
    for branch in (net.surface_encoder, net.surface_ingest, net.surface_head, net.head, net.dynamic, net.tendency):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())
        assert sum(float(p.grad.abs().sum()) for p in branch.parameters()) > 0
    assert net._surface_history is None


def test_surface_projection_corrects_unphysical_dewpoint_and_pressures_smoothly():
    raw = torch.tensor([[250., 270., 3., -4., -100., -10.],
                        [250., -1000., 3., -4., -100., -10.]], requires_grad=True)
    physical = model()._physical_surface(raw)
    assert (physical[:, 0] > 0).all()
    assert (physical[:, 1] > 0).all()
    assert (physical[:, 1] <= physical[:, 0]).all()
    assert (physical[:, 4] > 0).all() and (physical[:, 5] > 0).all()
    physical.sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_joint_history_rejects_admitted_nan():
    net = model()
    x = torch.zeros(12, 2, 6); x[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='Finite admitted'):
        net([], '2021-02-05T00:00:00+00:00', surface_inputs=x,
            surface_mask=torch.ones_like(x, dtype=torch.bool), horizon_hours=3)


def test_joint_fixed_station_climate_buffers_cannot_be_replaced():
    from global_weather.joint_observation_training import _state
    net = model(); state = {key: value.clone() for key, value in net.state_dict().items()}
    state['surface_monthly'][0, 0, 0] += 1
    with pytest.raises(ValueError, match='surface_monthly'):
        _state(net, state)


def test_joint_sparse_fixed_buffer_roundtrip_and_change_rejection():
    from global_weather.joint_observation_training import _state
    net = model()
    state = {key: value.clone() for key, value in net.state_dict().items()}
    _state(net, state)
    graph = state['graph.adjacency'].coalesce()
    values = graph.values().clone()
    values[0] += 1
    state['graph.adjacency'] = torch.sparse_coo_tensor(graph.indices(), values, graph.shape)
    with pytest.raises(ValueError, match='graph.adjacency'):
        _state(net, state)


def test_joint_profile_and_terrain_input_branches_are_active():
    grid = build_pyramid(0)[0]
    static = {'terrain_elevation_m': np.full(grid.n_cells, -50.),
              'terrain_land_fraction': np.ones(grid.n_cells),
              'terrain_slope': np.zeros(grid.n_cells)}
    net = JointObservationModel(grid, Norm(), [[0., 0.]], np.ones(6),
                                 np.ones((12, 1, 6)), hidden=16, static=static)
    record = {'variable': 'temperature', 'value': 270., 'pressure_pa': 85000.,
              'latitude': 0., 'longitude': 0., 'observed_at': '2021-02-04T23:00:00Z',
              'available_at': '2021-02-04T23:00:00Z'}
    frames = net([record], '2021-02-05T00:00:00Z', surface_inputs=torch.ones(12, 1, 6),
                 surface_mask=torch.ones(12, 1, 6, dtype=torch.bool), horizon_hours=3)
    (frames[-1].native_normalized.square().mean()+frames[-1].profiles[..., 0].mean()).backward()
    for branch in (net.token, net.variable, net.ingest, net.terrain_encoder):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())
        assert sum(float(p.grad.abs().sum()) for p in branch.parameters()) > 0
    assert (net.terrain_elevation_m == -50.).all()



def test_hydrostatic_profile_anchor_is_independent_of_the_issuance_terrain():
    from global_weather.joint_forecast_physics import G0, apply_forecast_physics
    from global_weather.profile_physics import EPSILON, RD
    from global_weather.vertical import PRESSURE_HPA

    grid = build_pyramid(0)[0]
    elevation = np.full(grid.n_cells, 2000., dtype=np.float32)
    static = {'terrain_elevation_m': elevation,
              'terrain_land_fraction': np.ones(grid.n_cells),
              'terrain_slope': np.zeros(grid.n_cells)}
    pressures = np.array(PRESSURE_HPA) * 100
    temperature, humidity = 280., .001
    virtual_temperature = temperature * (1 + (1 / EPSILON - 1) * humidity)
    # Analytic isothermal column through the terrain at surface pressure 800 hPa.
    phi = G0 * elevation[0] + RD * virtual_temperature * np.log(80000 / pressures)

    class AnalyticNorm(Norm):
        def arrays(self):
            mean, std, support = super().arrays()
            mean[:, 0] = temperature
            mean[:, 1] = humidity
            mean[:, 4] = phi
            return mean, std, support

    net = JointObservationModel(grid, AnalyticNorm(), [[0., 0.]], np.ones(6),
                                np.ones((12, 1, 6)), hidden=8, static=static)
    with torch.no_grad():
        net.head.weight.zero_()
        issue = datetime(2021, 2, 5, tzinfo=timezone.utc)
        history = torch.zeros(12, 1, 6)
        frame, = net([], issue, surface_inputs=history,
                     surface_mask=torch.zeros_like(history, dtype=torch.bool), horizon_hours=0)

    raw = frame.profiles.numpy()
    raw_mask = frame.profile_variable_mask.numpy()
    np.testing.assert_allclose(raw[:, :, 4], np.broadcast_to(phi, raw[:, :, 4].shape),
                               rtol=0, atol=.2)
    _, issued, _ = apply_forecast_physics(raw, raw_mask, grid, elevation)
    below = [PRESSURE_HPA.index(level) for level in (1000, 850)]
    above = PRESSURE_HPA.index(700)
    assert raw_mask[:, below, :5].all()
    assert not issued[:, below].any()
    assert issued[:, above, :5].all()


def test_direct_wind_keeps_state_across_training_segments_and_updates_gradients():
    from global_weather.joint_direct_wind_model import JointDirectWindModel

    grid = build_pyramid(0)[0]
    static = {key: np.zeros(grid.n_cells) for key in (
        'terrain_elevation_m', 'terrain_land_fraction', 'terrain_slope',
    )}
    torch.manual_seed(5)
    net = JointDirectWindModel(grid, Norm(), [[0., 0.]], np.ones(6), np.ones((12, 1, 6)),
                               hidden=8, static=static)
    issue = '2021-02-05T00:00:00+00:00'
    x = torch.ones(12, 1, 6)
    mask = torch.ones_like(x, dtype=torch.bool)
    args = dict(surface_inputs=x, surface_mask=mask)
    full = net([], issue, horizon_hours=9, **args)
    first = net([], issue, horizon_hours=3, **args)
    state = net._final_state.detach().requires_grad_()
    assert state.shape == (grid.n_cells, 37, net.hidden + 2)
    rest = net([], issue, start_lead=3, horizon_hours=9, initial_state=state)
    for a, b in zip(full, first[:-1] + rest, strict=True):
        torch.testing.assert_close(a.profiles, b.profiles, equal_nan=True)
    with torch.no_grad():
        torch.testing.assert_close(rest[0].profiles[..., 2:4], state[..., -2:])
    loss = rest[-1].profiles[..., 2:4].square().mean() + rest[-1].native_normalized.square().mean()
    loss.backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert state.grad[..., -2:].abs().sum() > 0
    for grad in (net.head.weight.grad, net.dynamic.weight.grad, net.tendency[1].weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_joint_direct_wind_configuration_is_opt_in_and_scale_bounded():
    from global_weather.joint_observation_training import _config, _joint_source_hashes

    base = _config({'mesh_level': 4})
    enabled = _config({'mesh_level': 4, 'direct_wind_momentum': True})
    assert 'direct_wind_momentum' not in base and enabled['direct_wind_momentum']
    assert 'joint_direct_wind_model.py' in _joint_source_hashes(enabled)
    assert 'joint_direct_wind_model.py' not in _joint_source_hashes(base)
    with pytest.raises(ValueError, match='boolean'):
        _config({'direct_wind_momentum': 1})
    with pytest.raises(ValueError, match='Mesh-4'):
        _config({'mesh_level': 5, 'direct_wind_momentum': True})


def test_direct_wind_regenerates_nonpersistent_stencil_on_load():
    from global_weather.joint_direct_wind_model import JointDirectWindModel
    from global_weather.joint_observation_training import _frozen_source_matches, _joint_source_hashes, _state

    grid = build_pyramid(0)[0]
    static = {key: np.zeros(grid.n_cells) for key in (
        'terrain_elevation_m', 'terrain_land_fraction', 'terrain_slope',
    )}
    model = JointDirectWindModel(grid, Norm(), [[0., 0.]], np.ones(6), np.ones((12, 1, 6)),
                                 hidden=8, static=static)
    state = model.state_dict()
    assert 'isobaric_gradient.neighbours' not in state
    assert 'isobaric_gradient.neighbours' in dict(model.named_buffers())
    stencil = model.isobaric_gradient.neighbours.clone()
    _state(model, state)
    assert torch.equal(model.isobaric_gradient.neighbours, stencil)
    with pytest.raises(ValueError, match='fixed buffer'):
        _state(model, {**state, 'coriolis_f': state['coriolis_f'] + 1})

    config = {'direct_wind_momentum': True}
    source = _joint_source_hashes(config)
    source['joint_observation_training.py'] = 'e9a73249677613b34d145d47eeb5c5652090ef40b0d4791d8f497351a2fedcc6'
    identity = {'commit': '076fe28f3594e50e2b087cc4dd70a9604202a496', 'joint_source_sha256': source}
    assert _frozen_source_matches(identity, config)
    source['joint_direct_wind_model.py'] = '0' * 64
    assert not _frozen_source_matches(identity, config)
