"""Synthetic checks of the terrain intervention, independent of observations."""

import numpy as np
import pytest
import torch

from global_weather.grid import build_pyramid
from global_weather.joint_direct_wind_model import JointDirectWindModel
from global_weather.joint_forecast_physics import G0
from global_weather.station_localization import localize_stations
from global_weather.terrain_localization import localize_terrain, terrain_weights


def test_weights_follow_mountain_floor_and_retain_negative_elevations():
    p = torch.tensor([100000., 80000., 40000., 100.])
    phi = G0 * torch.tensor([[-20., 2000., 7500., 48000.]]).repeat(2, 1)
    actual = terrain_weights(phi, p, torch.tensor([-50., 2000.]))
    torch.testing.assert_close(actual, torch.tensor([[1., .8 ** 4, .4 ** 4, .001 ** 4],
                                                     [1., 1., .5 ** 4, .00125 ** 4]]),
                               atol=0, rtol=1e-6)


@pytest.mark.parametrize("phi", [[1., 1.], [2., 1.], [1., np.nan], [-2., -1.]])
def test_unsupported_columns_fail_closed(phi):
    with pytest.raises(ValueError):
        terrain_weights(torch.tensor([phi]), torch.tensor([1e5, 1e4]), torch.zeros(1))


class _Norm:
    humidity_transform = "identity"

    def arrays(self):
        mean = np.tile([270., .003, 0., 0., 100000.], (37, 1))
        std = np.tile([10., .003, 10., 10., 10000.], (37, 1))
        return mean, std, np.ones((37, 5), bool)


def _model(land):
    grid = build_pyramid(0)[0]
    static = dict(terrain_elevation_m=np.zeros(grid.n_cells),
                  terrain_slope=np.zeros(grid.n_cells),
                  terrain_land_fraction=np.full(grid.n_cells, land))
    return JointDirectWindModel(grid, _Norm(), [[0., 0.], [0., 0.]], np.ones(6),
                                np.ones((12, 2, 6)), hidden=8, static=static).eval()


def _state(model, stations):
    x = torch.ones(12, 2, 6)
    valid = torch.zeros_like(x, dtype=torch.bool)
    if stations:
        valid[0] = True
        valid[-1, 0, 3] = True
    model([], "2026-01-01T00:00:00Z", surface_inputs=x, surface_mask=valid, horizon_hours=0)
    return model._final_state


@pytest.mark.parametrize("stations", [False, True])
def test_null_terrain_preserves_bias_and_joint_station_analysis(stations):
    model = _model(0.)
    with localize_stations(model):
        original = _state(model, stations)
        with localize_terrain(model):
            torch.testing.assert_close(_state(model, stations), original, rtol=0, atol=0)


def test_upper_contrast_tapers_before_station_ingestion_and_restores_on_error():
    model = _model(1.)
    original = _state(model, False)
    keys = list(model.state_dict())
    with pytest.raises(ValueError, match="unmodified"):
        with localize_terrain(model):
            result = _state(model, False)
            torch.testing.assert_close(result[:, 0], original[:, 0], atol=0, rtol=0)
            assert not torch.allclose(result[:, -1], original[:, -1])
            result.sum().backward()
            assert all(torch.isfinite(p.grad).all() for p in model.terrain_encoder.parameters())
            assert model.terrain_encoder[0].weight.grad.abs().sum() > 0
            with localize_terrain(model):
                pytest.fail("Nested intervention must be rejected")
    assert "_initial_state" not in vars(model) and list(model.state_dict()) == keys
    torch.testing.assert_close(_state(model, False), original, atol=0, rtol=0)


@torch.no_grad()
def test_joint_column_reaches_physical_stencil_and_restores_parent(monkeypatch):
    from global_weather.column_balance import joint_column
    from global_weather.joint_observation_model import JointObservationModel

    model = _model(1.)
    # Give the raw head a realistic stratification and a controlled mismatch.
    model.mean[:, 4] = 1000. + 77000. * torch.log(100000. / model.pressure_pa)
    model.mean[-1, 4] += 3000.
    x = torch.zeros(12, 2, 6)

    def issue():
        return model([], "2026-01-01T00:00:00Z", surface_inputs=x,
                     surface_mask=x.bool(), horizon_hours=6)

    parent = JointObservationModel._decode
    baseline = issue()
    seen = []
    acceleration = model.isobaric_gradient.acceleration

    def capture(phi, valid):
        seen.append(phi.clone())
        return acceleration(phi, valid)

    monkeypatch.setattr(model.isobaric_gradient, "acceleration", capture)
    with joint_column(model):
        frames = issue()
    assert JointObservationModel._decode is parent
    assert len(seen) == 2
    for i, phi in enumerate(seen):
        # The wind step calls super()._decode whereas issuance calls self._decode.
        torch.testing.assert_close(phi, frames[i].profiles[..., 4], rtol=0, atol=0)
        assert not torch.allclose(phi, baseline[i].profiles[..., 4])
        assert not torch.allclose(frames[i].profiles[..., 0], baseline[i].profiles[..., 0])
    restored = issue()
    for old, new in zip(baseline, restored, strict=True):
        torch.testing.assert_close(old.profiles[..., :5], new.profiles[..., :5], rtol=0, atol=0)


@torch.inference_mode()
def test_wave_update_issued_with_hydrostatic_closure():
    from global_weather.column_balance import joint_column
    from global_weather.hydrostatic_adjustment import wave_adjustment, quadrature, RD, EPSILON
    model = _model(1.)
    model.mean[:, 4] = 1000. + 77000. * torch.log(100000. / model.pressure_pa)
    x = torch.zeros(12, 2, 6)
    with localize_terrain(model), localize_stations(model), joint_column(model), wave_adjustment(model):
        frames = model([], "2026-01-01T00:00:00Z", surface_inputs=x, surface_mask=x.bool(), horizon_hours=6)
    h, _ = quadrature(model.pressure_pa.double())
    for frame in frames:
        f = frame.profiles.double()
        tv = f[..., 0]*(1 + (1/EPSILON - 1)*f[..., 1])
        torch.testing.assert_close(f[..., 4]-f[:, :1, 4], RD*(tv @ h.T), rtol=0, atol=.08)
        assert torch.isfinite(f[..., :5]).all()
