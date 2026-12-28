import numpy as np
import pytest
import torch

from global_weather.wind_ranking import pair_loss, sample, strata, validation_rules, preference


def test_strata_other_year_no_future_no_invalid():
    years = np.repeat([2023, 2024]*2, 5)
    scores = np.tile([1., 1.2, .8, 1.1, 1.15], 4) + .04*(years==2024)
    obs = np.tile([True, True, True, False, False], 4)
    lead = np.repeat([3, 6], 10)
    valid = np.tile([True]*4+[False], 4)
    g, r = strata(scores, obs, valid, lead, years, [3, 6])
    assert r["3/2023"]["cut_logit"]==1.04
    assert r["3/2024"]["cut_logit"]==1.
    pairs = sample(g, np.random.default_rng(7), 3)
    a, b = pairs[:, 0], pairs[:, 1]
    assert obs[a].all() and not obs[b].any() and valid[pairs].all()
    assert np.array_equal(lead[a], lead[b]) and np.array_equal(years[a], years[b])
    assert not (a % 5 == 0).all()
    strict = sample(g, np.random.default_rng(7), 3, only_hits=True)
    assert np.isin(strict[:, 0]%5,[0,1]).all()
    assert obs[strict[:, 0]].all() and np.array_equal(strict[:, 1], b)
    with pytest.raises(ValueError):
        strata(scores, obs, valid, lead, years+1, [3, 6])
    with pytest.raises(ValueError):
        strata(scores, obs, valid & obs, lead, years, [3, 6])


def test_inverted_pair_has_corrective_gradient():
    score = torch.tensor([[-2., 2.], [2., -2.]], requires_grad=True)
    loss = pair_loss(score)
    loss.backward()
    assert score.grad[0, 0] < score.grad[0, 1] < 0
    assert torch.equal(score.grad[0], -score.grad[1])


def test_validation_no_lead_substitution():
    p = np.tile([.1, .7, .7, .8], 24)
    truth = np.tile([False, True, False, True], 24)
    rules, metrics = validation_rules(p, truth, np.ones_like(p), np.repeat(np.arange(3, 73, 3), 4), .1)
    assert metrics["passed"]==24 and rules["72"]["wg_cut"]==.05
    assert rules["3"]["hits"]==2 and rules["3"]["alerts"]==3
    assert preference(dict(metrics, epoch=1))>preference(dict(metrics, epoch=2))
