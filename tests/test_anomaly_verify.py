"""Guard the held-out archive labels and common vector support."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import anomaly_verify as check


def _pair(t, offset, speed, idx):
    base = dict(profile_id=str(idx), provider="synthetic", observed_at=(t + offset).isoformat(),
                latitude=30., longitude=20., pressure_pa=20000.)
    return [dict(base, variable="u", value=speed), dict(base, variable="v", value=0.)]


def test_joint_mask_preserves_strong_leads_and_upper_flag(monkeypatch):
    issue = datetime(2026, 1, 20, 6, tzinfo=timezone.utc)
    rows = (_pair(issue, check.HOUR, 40., 1) + _pair(issue, 3*check.HOUR, 30., 2)
            + _pair(issue, 3.01*check.HOUR, 20., 3))
    fields = dict(noaa=np.zeros(1), tested=np.ones(1))
    monkeypatch.setattr(check, "frames_for_scoring", lambda x, mask, issue: x)

    def predictions(x, grid, pressure, targets):
        assert len(targets) == 6
        # Only NOAA lacks V in the first pair. No arm may keep that U or V.
        return torch.tensor([40., 0., 18., 24., 32., 0.]), torch.tensor([True, bool(x.item())] + [True]*4)

    monkeypatch.setattr(check, "predict_profiles_batched", predictions)
    batch = check._vectors(SimpleNamespace(grid=None), fields, np.ones(1, bool), rows,
                           issue, {"gt25":rows[2:4]})
    assert batch[1].tolist() == [3, 6]
    upper = check._events([batch], upper=True)
    assert upper["n"] == upper["observed"] == 1
    assert upper["tested"]["pod"] == 1 and upper["tested"]["far"] == 0
    assert check._events([batch], lead=6)["tested"]["far"] == 1
    assert check._events([batch], lead=6)["tested"]["pod"] is None
    pooled = check._events([batch, batch])
    assert pooled["n"] == 4 and pooled["observed"] == 2
    assert pooled["tested"]["far"] == .5
    empty = check._events([batch], lead=72)
    assert empty["n"] == 0 and empty["tested"]["pod"] is empty["tested"]["far"] is None
    json.dumps([empty, pooled], allow_nan=False)


def test_no_alerts_can_mean_all_events_missed():
    batch = (dict(observed=np.array([[0., -31.]]), tested=np.zeros((1, 2))),
             np.array([3]), np.array(["unknown"]))
    test = check._events([batch])["tested"]
    assert test["far"] is None and test["pod"] == 0 and test["misses"] == 1


@pytest.mark.parametrize("names", [(), ("new", "new"), ("noaa",), ("n",), ("../model",), "model"])
def test_candidate_names_fail_before_target_queries(tmp_path, names):
    with pytest.raises(ValueError, match="distinct candidate"):
        check.evaluate(None, None, None, None, tmp_path, tmp_path, candidates=names)


def test_control_digest_rejects_changed_archive(tmp_path):
    (tmp_path / "interface").mkdir()
    (tmp_path / "interface/summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed input"):
        check._control(tmp_path)
