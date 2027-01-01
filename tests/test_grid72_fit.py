import numpy as np
import pytest

from scripts.grid72_fit import choose, grid_features, guard, objective


@pytest.mark.parametrize('width', [1, 12])
@pytest.mark.parametrize('penalty', [0., 4.])
def test_gradient(width, penalty):
    rng = np.random.default_rng(461)
    x = rng.normal(size=(8*width, 7))
    w = rng.random((8, width))
    w /= w.sum(1, keepdims=True)
    sign = np.tile([1., -1.], 4)
    b = rng.normal(size=7)
    args = x, w, sign, penalty
    _, grad = objective(b, *args)
    delta = np.eye(len(b))*1.e-6
    numeric = [(objective(b+d, *args)[0]-objective(b-d, *args)[0])/2.e-6 for d in delta]
    np.testing.assert_allclose(grad, numeric, atol=1.e-8)


def test_interpolation_requires_unit_mass():
    with pytest.raises(ValueError, match='weights'):
        grid_features(dict(grid_weight=np.ones((2, 12)), month=[1, 2]))


def test_selection_prefers_joint_improvement_and_excludes_point_models():
    ref = dict(hits=10, far=.2, brier=.05, logloss=.15)
    scores = dict(stable_map=ref, point_bce=dict(ref, brier=.01, far=.1),
                  grid_bce=dict(ref, brier=.04, far=.16, hits=9),
                  grid_mixed=dict(ref, brier=.045, far=.19))
    assert choose(scores) == 'grid_mixed'
    assert not guard(scores['grid_bce'], ref)
    assert not guard(dict(ref, far=None), ref)
    scores['grid_mixed']['far'] = .21
    assert choose(scores) == 'grid_bce'
