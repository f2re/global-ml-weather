import numpy as np
import pytest

from scripts.prepare_wind_reliability import AXIS, blend, seasonal_basis, utc


def test_no_upper_edit_below_and_no_zonal_edits():
    we = np.zeros((1, 2, len(AXIS), 2), np.float32)
    k = we + 8.
    new = blend(we, k, np.full((1, 2), -4.), .5, .25)
    assert (new[..., 0] == 0).all()
    assert (new[..., AXIS >= 10000, 1] == 0).all()
    assert (new[..., AXIS <= 5000, 1] == 3).all()
    assert (new[..., AXIS == 7000, 1] == pytest.approx(1.8))
    with pytest.raises(ValueError):
        blend(we, k, np.ones((1, 2)), .6, .5)


def test_seasonal_mean_uses_matching_point_and_grid_latitudes():
    t = utc("2023-10-11T12:00:00Z")
    z = np.array([-1., .4, 1.])
    a = seasonal_basis(z, t)
    assert a.shape == (3, 20)
    np.testing.assert_allclose(a[1], seasonal_basis(z[1], t)[0])
