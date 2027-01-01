import numpy as np
import pytest

from scripts.layer72_fit import ARMS, EXTRA, LAYERS, layers, scores, train


def test_pressure_boundaries_and_guards():
    assert layers([100, 10000, 10001, 30000, 30001, 70000, 70001, 100000]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    for invalid in ([99.], [100001.], [np.nan], np.ma.masked_all(1)):
        with pytest.raises(ValueError):
            layers(invalid)


def test_separate_heads_and_sparse_group():
    x = {k: np.ones(16) for k in EXTRA}
    x.update(u=np.tile([31., 32., 20., 5.], 4), v=np.zeros(16), hours=np.full(16, 6.),
             year=np.full(16, 2006), month=np.full(16, 7), lat=np.zeros(16), issue=np.arange(16),
             pa=np.repeat([10000., 30000., 70000., 80000.], 4),
             base=np.zeros(16, bool), event=np.tile([True, False, False, False], 4))
    x['u'][-4] = 29.
    models, audit = train(x)
    assert audit['all']['pairs'] == 3 and audit[LAYERS[-1]]['pairs'] == 0
    assert tuple(models) == ARMS
    result = scores(models, x)
    np.testing.assert_allclose(result['layer_bce'][-4:], result['layer_near'][-4:])
    assert not np.allclose(result['layer_bce'][:4], result['layer_near'][:4])
    x['event'][:] = False
    for arm, p in scores(models, x).items():
        np.testing.assert_array_equal(result[arm], p)
    with pytest.raises(ValueError, match='both classes'):
        train(x)
