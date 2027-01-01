import numpy as np
import pytest

from scripts.dual72_issue import issue, low_cut


def test_no_test_forecast_without_calibration(tmp_path):
    with pytest.raises(ValueError, match='sealed'):
        issue(tmp_path, *([None]*6), split='test')
    (tmp_path/'issued.json').touch()
    with pytest.raises(FileExistsError):
        issue(tmp_path, *([None]*6), split='test', policy='p')


def test_low_threshold_whole_ties_and_strict_validation_only():
    x = dict(base=np.zeros(1003, bool), event=np.zeros(1003, bool), pa=np.full(1003, 90000.),
             year=np.full(1003, 2016))
    x['base'][0] = True
    x['pa'][1] = 70000.
    x['event'][2] = True
    score = np.zeros(1003)
    score[:6] = [1., 1., .9, .8, .7, .7]
    assert low_cut(x, score) == dict(boundary=.7, candidates=1001, events=1, budget=1, hits=1, false=1)
    score[3] = .7
    assert low_cut(x, score)['false'] == 0
    x['year'][-1] = 2017
    with pytest.raises(ValueError):
        low_cut(x, score)
