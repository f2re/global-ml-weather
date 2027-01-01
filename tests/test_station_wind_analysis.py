import numpy as np
import pytest

from global_weather.grid import build_grid
from global_weather.station_wind_analysis import update


def test_surface_wind_requires_common_hour_and_measured_pressure():
    grid = build_grid(2)
    pressure = np.array([100000, 95000, 70000])
    above = np.ones((grid.n_cells, 3), bool)
    delta = np.zeros((*above.shape, 5))
    raw = np.zeros((12, 1, 6))
    mask = np.zeros_like(raw, dtype=bool)
    raw[-1,0,2:5] = [10., 0., 95000.]
    mask[-1,0,2:4] = True
    def analyse():
        return update(grid, [[0.,0.]], pressure, above, delta, raw, mask,
                      np.zeros_like(raw), np.ones_like(mask))
    assert not analyse()[0].any()
    mask[-1,0,4] = True
    result, stats = analyse()
    assert stats['stations'] == 1
    assert result[:,1,2].max() == pytest.approx(4)
    assert not result[:,[0,2]].any()
    assert not result[..., [0,1,4]].any()
    assert not delta.any()
    above[:,1] = False
    assert not analyse()[0].any()
