import numpy as np

from global_weather.profile_physics import EPSILON, RD
from scripts.stability_columns import layers


def test_symmetric_split_closes_and_is_antisymmetric():
    x = np.array([[[280., .007], [265., .004], [240., .001]]])
    y = x + np.array([[[2., .001], [0., .001], [-1., 0.]]])
    p = np.array([90000., 70000., 40000.])
    t, q = layers(x, y, p)
    v = np.array([a[..., 0]*(1 + (1/EPSILON-1)*a[..., 1]) for a in (x, y)])
    delta = v[1] - v[0]
    total = RD*.5*(delta[:, 1:]+delta[:, :-1])*np.log(p[:-1]/p[1:])
    np.testing.assert_allclose(t + q, total)
    np.testing.assert_allclose(layers(y, x, p), -np.stack((t, q)))
    np.testing.assert_array_equal(layers(x, x, p), np.zeros((2, 1, 2)))
