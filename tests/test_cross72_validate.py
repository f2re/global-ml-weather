import numpy as np
import pytest

from scripts.cross72_validate import assess, choose


def test_pareto_cut_does_not_split_ties_or_borrow_errors():
    y = np.array([True, False, True, False])
    alarm = np.array([True, False, False, False])
    assert choose(y, np.array([.6, .6, .4, .3]), alarm) is None
    assert choose(y, np.array([.6, .2, .6, .4]), alarm) == .5
    with pytest.raises(ValueError):
        choose(y, np.array([.6, np.nan, .6, .4]), alarm)


def test_no_training_on_held_out_issue():
    y = np.array([True, False, True, False])
    s = np.array([.8, .1, .8, .2])
    p = np.array([.9, .7, .3, .1])
    result = assess(y, s, p, .5, np.array([0, 0, 1, 1]))
    assert result['cut'] is None
    assert result['safe'] == result['stable']
    assert [row['threshold'] for row in result['folds']] == pytest.approx([.2, .8])
    assert result['leave_one_out']['misses'] == result['leave_one_out']['false'] == 1
