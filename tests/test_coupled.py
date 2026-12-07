from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from global_weather.coupled import CoupledAnalysisForecastModel, LatentToPressureBridge
from global_weather.grid import build_grid
from global_weather.joint_observation_model import JointObservationModel
from global_weather.observations import utc
from global_weather.profile_physics import EPSILON, RD
from global_weather.vertical import PRESSURE_HPA


def test_bridge_starts_as_noop_and_has_required_shape():
    bridge = LatentToPressureBridge(8, 4, heads=4, max_residual=.25)
    latent = torch.randn(3, 8, 8)
    background = torch.randn(3, 37, 4)
    result = bridge(latent, background)
    assert result.shape == background.shape
    assert torch.equal(result, background)
    result.sum().backward()
    assert bridge.delta[-2].weight.grad is not None


def test_bridge_rejects_nonfinite_state():
    bridge = LatentToPressureBridge(8, 4, heads=4)
    latent = torch.randn(2, 8, 8)
    latent[0, 0, 0] = float("nan")
    background = torch.randn(2, 37, 4)
    try:
        bridge(latent, background)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite analysis state must be rejected")


class AnalyticNorm:
    humidity_transform = "identity"

    def __init__(self, provenance="synthetic-column"):
        self.payload = {"schema": "synthetic-coupled-fixture", "source": provenance}

    def arrays(self):
        pressures = np.array(PRESSURE_HPA) * 100
        temperature, humidity = 280.0, 0.001
        virtual_temperature = temperature * (1 + (1 / EPSILON - 1) * humidity)
        geopotential = 9.80665 * 2000 + RD * virtual_temperature * np.log(80000 / pressures)
        means = np.tile([temperature, humidity, 0, 0, 0], (37, 1))
        means[:, 4] = geopotential
        return means, np.tile([10, 0.003, 10, 10, 10000], (37, 1)), np.ones((37, 5), dtype=bool)


class AnalysisFixture(nn.Module):
    hidden = 8

    def __init__(self, grid):
        super().__init__()
        self.grid_fingerprint = grid.fingerprint
        self.register_buffer("xyz", torch.as_tensor(grid.xyz, dtype=torch.float32))

    def get_extra_state(self):
        return {"schema": "synthetic-causal-inputs"}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Synthetic analysis checkpoint identity differs.")

    def analysis_state(self, observations, elevation, land, background):
        return SimpleNamespace(
            latent=torch.zeros((len(self.xyz), 4, self.hidden)),
            valid_time=observations,
            evidence=(),
            schema=self.get_extra_state(),
        )


def coupled(*, norm_source="synthetic-column", scale=1.0, climate=None, terrain=True,
            train_end="2023-01-01T00:00:00Z"):
    grid = build_grid(0)
    static = None
    if terrain:
        elevation = np.full(grid.n_cells, 2000.0, np.float32)
        elevation[-1] = -600.0
        static = {
            "terrain_elevation_m": elevation,
            "terrain_land_fraction": np.ones(grid.n_cells, np.float32),
            "terrain_slope": np.zeros(grid.n_cells, np.float32),
        }
    model = JointObservationModel(
        grid, AnalyticNorm(norm_source), [[0, 0]], np.full(6, scale),
        np.tile([280, 270, 0, 0, 80000, 100000], (12, 1, 1)),
        hidden=8, climatology=climate, static=static,
    )
    model.static_fingerprint = "a" * 64 if terrain else None
    model.station_climatology_provenance = {"data_kind": "synthetic-fixture", "train_end": train_end}
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    return CoupledAnalysisForecastModel(AnalysisFixture(grid), model)


@pytest.mark.parametrize("difference", ["profile_provenance", "station_scales", "station_split", "climatology"])
def test_coupled_checkpoint_identity_rejects_input_drift(difference):
    climate = SimpleNamespace(fingerprint="b" * 64)
    args = {"climate": climate}
    if difference == "profile_provenance":
        args["norm_source"] = "another-synthetic-source"
    elif difference == "station_scales":
        args["scale"] = 2
    elif difference == "station_split":
        args["train_end"] = "2022-07-01T00:00:00Z"
    else:
        args["climate"] = SimpleNamespace(fingerprint="c" * 64)

    source = coupled(climate=climate)
    destination = coupled(**args)
    weights_before = destination.bridge.gate.weight.detach().clone()
    with pytest.raises(ValueError, match="checkpoint identity differs"):
        destination.load_state_dict(source.state_dict(), strict=False)
    assert torch.equal(destination.bridge.gate.weight, weights_before)


def test_coupled_checkpoint_rejects_legacy_state_and_changed_fixed_buffers_when_nested():
    source = nn.ModuleDict({"coupled": coupled()})
    destination = nn.ModuleDict({"coupled": coupled()})
    checkpoint = source.state_dict()
    destination.load_state_dict(checkpoint)
    expected = destination["coupled"].forecast_model.surface_monthly.clone()
    key = "coupled.forecast_model.surface_monthly"
    checkpoint[key] = checkpoint[key] + 1
    with pytest.raises(ValueError, match="surface_monthly"):
        destination.load_state_dict(checkpoint)
    assert torch.equal(destination["coupled"].forecast_model.surface_monthly, expected)

    checkpoint = source.state_dict()
    key = "coupled.forecast_model.coriolis_f"
    checkpoint[key] = checkpoint[key] + 1
    with pytest.raises(ValueError, match="coriolis_f"):
        destination.load_state_dict(checkpoint)

    checkpoint = source.state_dict()
    key = "coupled.analysis_model.xyz"
    previous_xyz = destination["coupled"].analysis_model.xyz.clone()
    checkpoint[key] = checkpoint[key] + 1
    with pytest.raises(ValueError, match=r"analysis_model\.xyz"):
        destination.load_state_dict(checkpoint, strict=False)
    assert torch.equal(destination["coupled"].analysis_model.xyz, previous_xyz)

    checkpoint = source.state_dict()
    extra = checkpoint["coupled._extra_state"]
    checkpoint["coupled._extra_state"] = {
        key: value for key, value in extra.items() if key != "checkpoint_schema"
    }
    with pytest.raises(ValueError, match="Legacy coupled checkpoint"):
        destination.load_state_dict(checkpoint)


def test_coupled_issuance_streams_leads_and_leaves_training_profiles_unmasked():
    net = coupled()
    issue = utc("2024-06-01T00:00:00Z")
    analysed = net.analysis_state(issue, None, None)
    raw = net.forecast_from_analysis(analysed, horizon_hours=6)
    assert raw[-1].profiles.requires_grad
    raw[-1].profiles[..., 0].mean().backward()
    assert net.forecast_model.head.weight.grad is not None
    assert raw[0].profile_variable_mask[..., 0].all()
    assert not raw[0].profile_variable_mask[..., 5].any()

    levels = [PRESSURE_HPA.index(value) for value in [1000, 850, 700]]
    emitted = net.issue_forecast_from_analysis(analysed, horizon_hours=6)
    assert torch.is_grad_enabled()
    first_frame, first_diagnostics = next(emitted)
    assert torch.is_grad_enabled()
    issued = [(first_frame, first_diagnostics), *emitted]
    assert [frame.lead_hours for frame, _ in issued] == [0, 3, 6]
    for frame, diagnostics in issued:
        assert not frame.profiles.requires_grad
        assert frame.profile_variable_mask[0, levels, 0].tolist() == [False, False, True]
        assert frame.profile_variable_mask[-1, levels, 0].tolist() == [True, True, True]
        assert not frame.profile_variable_mask[0, :levels[1] + 1, 5].any()
        assert frame.profile_variable_mask[..., levels[2], 5].all()
        assert torch.isnan(frame.profiles[0, levels[:2], 0]).all()
        assert diagnostics["target_mask_modified"] is False
        assert diagnostics["static_fingerprint"] == "a" * 64
        assert diagnostics["scientific_acceptance"] is False
    assert raw[0].profile_variable_mask[..., 0].all()


def test_coupled_issuance_requires_verified_forecast_terrain():
    net = coupled(terrain=False)
    analysed = net.analysis_state(utc("2024-06-01T00:00:00Z"), None, None)
    with pytest.raises(ValueError, match="verified forecast terrain"):
        list(net.issue_forecast_from_analysis(analysed, horizon_hours=0))


def test_coupled_issues_from_real_multimodal_cold_start_on_synthetic_inputs():
    from global_weather.multimodal.fixture import fixture
    from global_weather.multimodal.model import MultimodalWeatherModel

    forecast = coupled().forecast_model
    grids = [forecast.grid]
    sensors, observations = fixture(grids)
    analysis = MultimodalWeatherModel(
        grids, observations.vocabulary, observation_schema=observations.schema_fingerprint,
        hidden=8, latent_slots=4, sensors=sensors, sensor_signature=observations.sensor_signature,
        base_channels=8, radius_km=500.0, neighbors=8, allow_unscaled_synthetic=True,
    )
    net = CoupledAnalysisForecastModel(analysis, forecast).eval()
    with torch.inference_mode():
        analysed = net.analysis_state(observations, torch.zeros(12), torch.zeros(12))
        issued = list(net.issue_forecast_from_analysis(analysed, horizon_hours=72))
    assert analysed.evidence
    assert [frame.lead_hours for frame, _ in issued] == list(range(0, 73, 3))
    assert all(frame.valid_time == observations.issue_time + timedelta(hours=frame.lead_hours)
               for frame, _ in issued)
