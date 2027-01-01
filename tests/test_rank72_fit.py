"""Numerical, calendar, missing data and leakage guards on synthetic cases."""
import numpy as np
import pytest

from global_weather.grid import build_grid
from scripts.anomaly_train import HOUR
from scripts.rank72_calendar import calendar, times
from scripts.rank72_data import predictors
from scripts.rank72_fit import EXTRA, RankLoss, design, estimate, objective
from scripts.season72_history import times as previous


def test_windows():
    dates = times()
    assert len(calendar(dates, previous())) == 72
    assert {t.hour for t in dates} == {0, 9, 12, 21}
    with pytest.raises(ValueError):
        calendar(dates, [dates[0]+84*HOUR])
    with pytest.raises(ValueError):
        calendar(dates[::-1], previous())


@pytest.mark.parametrize('rank', [True, False])
def test_gradient(rank):
    y = np.array([0, 1, 1, 0], dtype=bool)
    X = np.random.default_rng(4).normal(size=(4, 4))
    pairs = RankLoss(y, [3, 3, 6, 6], [10000.]*4, [22., 38., 27., 35.], [0, 1, 0, 1])
    args = (X, y, pairs if rank else None)
    beta = X[0]
    eps = 1.e-6
    approx = [(objective(beta+d, *args)[0]-objective(beta-d, *args)[0])/(2*eps)
              for d in eps*np.eye(4)]
    np.testing.assert_allclose(objective(beta, *args)[1], approx, atol=1.e-8)


def test_features_exclude_targets_and_reject_future_training():
    x = {k: np.ones(4) for k in (*EXTRA, 'u', 'v', 'lat', 'month')}
    x.update(hours=np.full(4, 3.), pa=np.full(4, 30000.), event=np.array([True, False]*2))
    X = design(x, 'physical_rank')
    assert X.shape == (4, 25+4*len(EXTRA))
    np.testing.assert_array_equal(X, design(dict(x, event=~x['event']), 'physical_bce'))
    with pytest.raises(ValueError, match='permitted'):
        predictors(build_grid(0), None, None, None, x)
    with pytest.raises(ValueError, match='historical'):
        estimate(dict(x, year=np.full(4, 2025)), None, 'physical_rank')
    with pytest.raises(ValueError, match='physical'):
        design(dict(x, n2=np.full(4, np.nan)), 'physical_rank')
