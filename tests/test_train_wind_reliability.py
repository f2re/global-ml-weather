import numpy as np
import pytest

from scripts.train_wind_reliability import choose_cutoff, predictors, utc


def test_no_split_of_tied_alerts_and_real_recall_constraint():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    old = np.array([.1, .2, .01, .02, .2, .2, .2, .2])
    p = np.array([.2, .2, .1, .02, .1, .02, .01, .01])
    result = choose_cutoff(p, truth, old)
    assert result["threshold"] == .1
    assert result["far"] == .25
    assert result["recall"] == .75
    assert (p >= result["threshold"]).sum() == 4
    p[5] = .01
    assert choose_cutoff(p, truth, old)["threshold"] == .02
    with pytest.raises(ValueError, match="No threshold"):
        choose_cutoff(p, truth, np.ones_like(p))


def test_year_and_month_boundary_uses_other_train_year(monkeypatch):
    monkeypatch.setattr("scripts.train_wind_reliability.features",
                        lambda *args: np.zeros((24, 1, 2), dtype=np.float32))
    prior = np.zeros((2, 12, 24, 1, 2))
    prior[0] = .01
    prior[1] = .02
    from types import SimpleNamespace
    climate = SimpleNamespace(std=None, monthly=None)
    for time, expected in (("2023-12-31T12:00:00Z", [.2, .2, .2, .1]),
                           ("2025-01-01T12:00:00Z", [.15]*4)):
        result = predictors(None, None, None, climate, None, prior, utc(time))
        np.testing.assert_allclose(result[:4, 0, -1], expected)
