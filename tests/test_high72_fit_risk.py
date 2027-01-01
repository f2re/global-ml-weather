from copy import deepcopy

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.strata_extremes import prepare_pairs
from scripts.high72_fit_risk import features, one
from scripts.high72_train import model
from test_exchange72_train import fixture


def test_probability_sampling_requires_joint_vector_and_cannot_use_measured_features():
    _, _, _, a, b = fixture()
    issue = utc(a['issue'])
    rows = b['rows']
    pairs = prepare_pairs(rows, issue)
    wind = np.array([15., 10., np.nan])
    control = np.array([30., 0., np.nan])
    ok = np.array([True, True, False])
    f = features(issue, 4, rows, pairs, wind, control, ok)
    assert f['event'].tolist() == [True] and f['base'].tolist() == [True]
    assert f['hours'].tolist() == [3.] and f['issue'].tolist() == [4]
    assert f['u'].tolist() == [15.] and f['v'].tolist() == [10.]
    ok[1] = False
    assert len(features(issue, 4, rows, pairs, wind, control, ok)['u']) == 0


def test_training_forecast_features_are_independent_of_labels():
    grid, shared, parent, a, b = fixture()
    nets = dict(base=model(grid, shared, parent, 0., None), new=model(grid, shared, parent, .04, 100))
    x = one(grid, a, b, torch.device('cpu'), nets, 0)
    other = deepcopy(b)
    for row in other['rows']:
        row['value'] = 5.
    y = one(grid, a, other, torch.device('cpu'), nets, 0)
    assert x['event'].tolist() == [True] and y['event'].tolist() == [False]
    assert all(np.array_equal(x[k], y[k]) for k in x if k != 'event')
