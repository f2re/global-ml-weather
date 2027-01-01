import numpy as np
import pytest

from scripts.dual72_fit import FEATURES, combine
from scripts.dual72_history import dates


def test_disjoint_train_validation_test_and_no_lookahead():
    a, b, c = map(dates, ['train', 'validation', 'test'])
    assert [len(a), len(b), len(c)] == [96, 48, 72]
    assert a[-1].year < b[0].year <= b[-1].year < c[0].year
    data = {key: np.ones(3) for key in FEATURES}
    old = dict(data, year=np.array([2005, 2012, 2017]), issue=np.array([1, 42, 43]),
               base=np.zeros(3, bool), event=np.array([False, True, True]))
    panel = dict(old, issue=np.arange(3), year=np.full(3, 2008), pa=np.array([60000., 70000., 80000.]),
                 extra=np.array([False, False, True]))
    joined, extra = combine(old, panel)
    assert extra.tolist() == [False]*4+[True]
    assert joined['issue'].tolist() == [1, 42, 43, 44, 45]
    assert joined['year'].tolist() == [2005, 2012, 2008, 2008, 2008]
    for bad in (dict(panel, year=old['year']), dict(panel, extra=panel['event'])):
        with pytest.raises(ValueError, match='origin'):
            combine(old, bad)
