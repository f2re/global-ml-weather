import numpy as np
import pytest

from scripts.check_real_fields import compare


def test_comparison_on_reference_intersections():
    y = np.array([1., 2., 3., np.nan, 5.])
    pred = np.array([2., 2., 0., 1., np.nan])
    monthly = np.array([1., 4., np.nan, 5., 6.])
    prior = np.array([np.nan, np.nan, 3., 4., 5.])
    s = compare(y,pred,monthly,prior)
    assert s["targets"] == 4 and s["valid"] == 3
    assert s["full"]["rmse"] == pytest.approx((10/3)**.5)
    assert s["climate"]["n"] == 2 and s["climate"]["rmse"] == pytest.approx(.5**.5)
    assert s["persistence"] == dict(n=1,rmse=3.,reference_rmse=0.,bias=-3.)
