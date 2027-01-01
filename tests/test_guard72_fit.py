"""Numerical, split and provenance checks on synthetic GUARD72 arrays."""
import numpy as np
import pytest

from scripts.grid72_fit import objective as bce
from scripts.guard72_features import partition
from scripts.guard72_fit import objective
from scripts.guard72_loss import LeadLoss
from scripts.guard72_plan import times


def test_partitions_disjoint_and_cover_every_year():
    train, reserve = map(times, ('train', 'reserve'))
    assert len(train) == 72 and len(reserve) == 36
    assert sorted(train + reserve) == times()
    for year in range(2005, 2023):
        assert sum(t.year == year for t in reserve) == 2
    assert {t.hour for t in reserve} == {0, 12, 18}
    meta = dict(windows=[dict(issue=t.isoformat()) for t in times()], test_read=False)
    assert len(partition(meta, [], 'train')) == 72
    with pytest.raises(ValueError):
        partition(meta, meta['windows'][:1], 'reserve')
    meta['windows'].pop()
    with pytest.raises(ValueError):
        partition(meta, [], 'train')


@pytest.mark.parametrize('weight', [0., 1.])
def test_grid_gradient_and_equivalence(weight):
    rng = np.random.default_rng(461)
    design = rng.normal(size=(12, 3))
    w = np.array([[.25, .75, 0.], [.5, .5, 0.], [.1, .2, .7], [1., 0., 0.]])
    y = np.array([True, False, True, False])
    loss = LeadLoss(y, [3, 3, 6, 6], y, far_weight=weight, recall_weight=weight)
    ix = np.flatnonzero(w)
    args = design[ix], ix//3, w.ravel()[ix], loss
    beta = np.array([.7, -.4, -.1])
    value, grad = objective(beta, *args)
    eps = 1.e-6
    approx = [(objective(beta+d, *args)[0]-objective(beta-d, *args)[0])/(2*eps)
              for d in eps*np.eye(len(beta))]
    np.testing.assert_allclose(grad, approx, atol=1.e-8)
    if weight == 0:
        old, jac = bce(beta, design, w, np.where(y, 1., -1.), 0.)
        assert value == pytest.approx(old)
        np.testing.assert_allclose(grad, jac, atol=1.e-12)
