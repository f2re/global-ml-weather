import numpy as np
import pytest

from scripts.aviation_panel_diagnostics import components


def test_missing_forecast_removes_pair_for_every_model_and_empty_channel():
    y = np.zeros((1, 3, 2))
    mask = np.ones_like(y, bool)
    mask[..., 1] = False
    mask[0, 2, 0] = False
    first = np.full_like(y, 2.)
    second = np.full_like(y, 4.)
    second[0, 1, 0] = np.nan
    result = components(y, mask, dict(a=first, b=second), np.array([2., 1.]))
    assert result == {"0": dict(n=1, mse=dict(a=1., b=4.))}
    assert mask.sum() == 2
    with pytest.raises(ValueError):
        components(y, mask, dict(a=first[:, :1]), 1.)
