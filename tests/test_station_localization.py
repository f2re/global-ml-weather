import pytest
import torch

from global_weather.station_localization import LocalizedStationCell, localize_stations


def test_localized_cell_matches_diagnostic_formula_for_two_columns():
    cell = torch.nn.GRUCell(3, 3).double()
    weights = torch.tensor([1., 0.5, 0.0001, 0.], dtype=torch.float64)
    wrapper = LocalizedStationCell(cell, weights)
    w = weights.repeat(2)[:, None]
    h = torch.arange(24, dtype=w.dtype).reshape(8, 3)/24
    x = torch.ones_like(h, requires_grad=True)
    signal = w * x
    old = cell(signal, h)
    null = cell(torch.zeros_like(signal), h)
    expected = torch.where(w == 0, h, old - (1-w)*(null-h))
    result = wrapper(signal, h)
    assert torch.equal(expected, result)
    assert torch.equal(result[::4], old[::4])
    assert torch.equal(result[3::4], h[3::4])
    result.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[:3].abs().sum() > 0
    assert torch.equal(x.grad[3::4], torch.zeros_like(x.grad[3::4]))


def test_session_restores_frozen_model_on_error():
    model = torch.nn.Module()
    model.surface_ingest = original = torch.nn.GRUCell(2, 2)
    model.register_buffer("surface_vertical_weight", torch.tensor([1., .01]))
    model.eval()
    keys = list(model.state_dict())
    with pytest.raises(ValueError, match="Incomplete"):
        with localize_stations(model):
            assert not model.surface_ingest.training
            model.surface_ingest(torch.ones(3, 2), torch.ones(3, 2))
    assert model.surface_ingest is original and list(model.state_dict()) == keys


@pytest.mark.parametrize("weights", [[], [float("nan")], [1.01], [-.1]])
def test_invalid_weights_fail_closed(weights):
    with pytest.raises(ValueError):
        LocalizedStationCell(torch.nn.GRUCell(2, 2), torch.tensor(weights))
