import numpy as np
import pytest

from scripts.score_wind_tail import auxiliary, thresholds


def test_validation_fallback_uses_paired_threshold_and_endpoint():
    rules = {str(h): dict(wg_cut=.05 if h == 72 else .045, raw_cut=.125, replace=(h == 3))
             for h in range(3, 73, 3)}
    pick, wg, raw, new = thresholds(rules)
    assert pick.sum() == 1
    assert new[0] == raw[0] and new[1] == wg[1] and new[-1] == .05
    rules["72"]["wg_cut"] = .045
    with pytest.raises(ValueError):
        thresholds(rules)


def test_tail_event_severity_includes_zeros_but_reports_bias_on_actual_extremes():
    data = np.array([[0, .2, 0, .05], [1, .1, 0, .05]])
    row = dict(cold=data, heat=data, wind=data, excess=np.array([[0, .2, 0, 0], [4, 1, 0, 0]]))
    scores = auxiliary([row])
    assert scores["excess"]["observed_positive"] == 4.
    assert scores["excess"]["predicted_positive"] == 1.
    assert scores["excess"]["mse"] == pytest.approx(4.52)
    assert scores["cold"]["train_rate_brier"] == pytest.approx((.05**2+.95**2)/2)
    assert sum(r["n"] for r in scores["wind"]["reliability"]) == 2


def test_optional_wg_uses_the_same_profile_intersection(monkeypatch):
    from scripts import score_wind_reliability as scoring
    from global_weather.observations import utc
    t = utc("2026-01-05T00:00:00Z")
    obs = utc("2026-01-05T01:00:00Z")
    cols = [{k: dict(value=1., observed_at=obs) for k in ("u", "v")} for _ in range(2)]
    m = np.ones(2, bool)
    km = np.array([False, True])
    a = dict(wmask=m, kmask=km, we=np.ones((2, 2)), control=np.ones((2, 2)))
    monkeypatch.setattr(scoring, "sample", lambda uv, mask, *args: (uv, mask))
    monkeypatch.setattr(scoring, "references", lambda *args: (a["we"], a["we"]))
    args = a, dict(uv=a["we"]), t, None, cols
    row, count = scoring.wind_case(*args, guard_v=np.array([8., 3.]))
    assert count["shared"] == 1 and row["wg_v"].tolist() == [3.]
    assert "wg_v" not in scoring.wind_case(*args)[0]
    with pytest.raises(ValueError):
        scoring.wind_case(*args, guard_v=np.array([3.]))
