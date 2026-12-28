import numpy as np
import pytest

from scripts.diagnose_tail_ranking import frontier


def test_validation_bounds_include_equal_recall_but_never_split_ties():
    truth = np.array([True, True, False, False])
    prior = np.array([.6, .5, .6, 0.])
    r = frontier(np.array([.8, .4, .4, .4]), truth, prior, .5)
    assert r["max_hits_at_goal"] == 1 and r["min_far"] == .5 and not r["possible"]
    r = frontier(truth.astype(float), truth, prior, .5)
    assert r["possible"] and r["min_far"] == 0. and r["max_hits_at_goal"] == 2
    with pytest.raises(ValueError):
        frontier(prior, truth, prior, .9)
