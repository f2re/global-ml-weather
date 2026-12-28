"""Synthetic causal and physical contracts for station forecast corrections."""
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from global_weather.station_extreme_heads import EVENTS, StationHeads, features


def inputs():
    monthly = np.broadcast_to(np.array([280, 275, 0, 0, 95000, 101000], np.float32), (12, 2, 6)).copy()
    return dict(raw=np.full_like(monthly, np.nan), mask=np.zeros_like(monthly, dtype=bool),
                base=np.tile(monthly[0:1], (24, 1, 1)), latlon=np.array([[0., 0.], [45., 90.]]),
                monthly=monthly, scales=np.array([5., 4., 3., 4., 800., 900.], np.float32),
                issue=datetime(2024, 3, 1, tzinfo=timezone.utc))


def test_masked_history_uses_actual_lag_and_time_specific_month():
    data = inputs()
    data["monthly"][1, :, 0] = 270.
    data["mask"][[2, 8], 0, 0] = True
    data["raw"][[2, 8], 0, 0] = [275., 285.]
    data["raw"][11, 0, 1] = 275.
    data["mask"][11, 0, 1] = True
    result = features(**data)
    assert result.shape == (24, 2, 91) and result.dtype == np.float32
    assert np.isfinite(result).all()
    # Latest z, age, valid, slope per 3 h, slope valid, fraction, lag -3 h and -9 h.
    np.testing.assert_allclose(result[0, 0, [0, 6, 12, 18, 24, 30, 36, 60]], [3, 3/11, 1, 1, 1, 2/12, 3, 1])
    assert result[0, 0, 13] == 1 and result[0, 0, 25] == 0
    assert not result[:, 1, :75].any()
    # Changing any masked value, including the most recent bin, cannot affect the forecast.
    data["raw"][~data["mask"]] = np.inf
    np.testing.assert_array_equal(result, features(**data))


def test_speed_needs_joint_measurement_and_ignores_later_unpaired_wind():
    data = inputs()
    data["mask"][-1, 0, 2] = data["mask"][-2, 0, 3] = True
    data["raw"][-1, 0, 2] = data["raw"][-2, 0, 3] = 20.
    assert not features(**data)[..., 72:75].any()
    data["mask"][[1, 8], 0, 2:4] = True
    data["raw"][[1, 8], 0, 2:4] = [[6., 8.], [3., 4.]]
    np.testing.assert_allclose(features(**data)[0, 0, 72:75], [1., 2., 1.])


def test_calendar_accounts_for_local_hour_and_new_month_at_valid_time():
    data = inputs()
    data["issue"] = datetime(2024, 2, 29, 18, tzinfo=timezone.utc)
    data["monthly"][1, :, 0] = 270.
    result = features(**data)
    np.testing.assert_allclose(result[:2, 0, 79], [2., 0.])
    np.testing.assert_allclose(result[1, :, 87:89], [[0., 1.], [1., 0.]], atol=1e-6)
    np.testing.assert_allclose(result[[0, -1], 0, 86], [3/72, 1.])
    # Different forecast times and stations are independent inputs.
    data["base"][-1, 1, 0] += 5.
    amended = features(**data)
    np.testing.assert_array_equal(result[:-1], amended[:-1])
    np.testing.assert_array_equal(result[:, 0], amended[:, 0])
    assert amended[-1, 1, 79] == 1.


@pytest.mark.parametrize("invalid", ["mask", "nonfinite", "scale", "longitude", "time", "horizon", "history"])
def test_invalid_station_context_fails_closed(invalid):
    data = inputs()
    if invalid == "mask":
        data["mask"] = data["mask"].astype(np.int32)
    elif invalid == "nonfinite":
        data["mask"][0, 0, 0] = True
    elif invalid == "scale":
        data["scales"][0] = 0.
    elif invalid == "longitude":
        data["latlon"][0, 1] = 190.
    elif invalid == "time":
        data["issue"] = data["issue"].replace(minute=30)
    elif invalid == "horizon":
        data["base"] = data["base"][:-1]
    else:
        data["raw"] = data["raw"][:-1]
    with pytest.raises(ValueError):
        features(**data)


def test_station_outputs_keep_pressure_unchanged_and_respect_saturation():
    data = inputs()
    base = torch.from_numpy(data["base"])
    scales = torch.from_numpy(data["scales"])
    x = torch.from_numpy(features(**data))
    model = StationHeads(x.shape[-1])
    with torch.no_grad():
        model.correction.weight.zero_()
        model.correction.bias.copy_(torch.tensor([-1., 2., 1., -1.]))
        output, logits = model(x, base, scales)
    torch.testing.assert_close(output[..., 4:], base[..., 4:], atol=0, rtol=0)
    torch.testing.assert_close(output[0, 0, :4], torch.tensor([275., 275., 3., -4.]))
    assert EVENTS == ("cold", "heat", "wind") and logits.shape == (24, 2, 3)
    assert torch.all((logits.sigmoid() > .03) & (logits.sigmoid() < .07))
    with pytest.raises(ValueError):
        model(x, base[0], scales)


def test_joint_loss_reaches_both_heads_and_features_on_first_step():
    data = inputs()
    base = torch.from_numpy(data["base"]).reshape(-1, 6)
    scales = torch.from_numpy(data["scales"])
    x = torch.from_numpy(features(**data)).reshape(len(base), -1).requires_grad_()
    model = StationHeads(x.shape[-1])
    physical, logits = model(x, base, scales)
    event_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    (physical[:, :4].mean() + event_loss).backward()
    for tensor in (x, *model.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
    assert (model.events.weight.grad.abs().sum(dim=1) > 0).all()
    assert (model.correction.weight.grad.abs().sum(dim=1) > 0).all()
