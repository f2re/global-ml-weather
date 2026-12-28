import numpy as np
import pytest

from scripts.aviation_assimilation import ARMS, HOUR, ISSUE, by_time, paired, wind_growth, withdraw
from scripts.aviation_assimilation import FACTORIAL, GROUPS, WP, validate_receipt


def test_verify_only_rejects_mixed_experiments():
    item = dict(arms=dict.fromkeys(FACTORIAL), target_windows_read=False, wp_manifest_sha256=WP,
                checkpoint_sha256="a"*64, issue=ISSUE.isoformat())
    validate_receipt(item, "a"*64, FACTORIAL)
    for change in (dict(arms=dict.fromkeys(ARMS)), dict(target_windows_read=True),
                   dict(checkpoint_sha256="b"*64), dict(issue=(ISSUE+HOUR).isoformat())):
        with pytest.raises(ValueError):
            validate_receipt(dict(item, **change), "a"*64, FACTORIAL)


def test_factorial_keeps_profiles_and_never_enables_an_absent_value():
    raw = np.arange(72.).reshape(12, 1, 6)
    mask = raw % 5 != 0
    rows = [dict(observed_at=ISSUE-HOUR, available_at=ISSUE)]
    for arm, columns in GROUPS.items():
        values, kept, obs = withdraw(arm, raw, mask, rows)
        assert obs == rows
        for j in range(6):
            assert np.array_equal(kept[..., j], mask[..., j] & (j in columns))
        assert np.array_equal(values, np.where(kept, raw, 0))
    for arm in ("thermal", "wind", "pressure"):
        assert np.array_equal(mask, withdraw(arm, raw, mask, rows)[1]
                              ^ withdraw("no_"+arm, raw, mask, rows)[1])
    pred = {k: raw for k in FACTORIAL}
    assert paired(raw, pred, raw, raw)["n"] == raw.size
    del pred["pressure"]
    with pytest.raises(ValueError):
        paired(raw, pred, raw, raw)


def test_only_requested_streams_are_retained_after_causality_check():
    raw = np.ones((12, 1, 6), dtype=np.float32)
    mask = np.ones_like(raw, bool)
    mask[-1] = False
    rows = [dict(observed_at=ISSUE-HOUR, available_at=ISSUE)]
    for arm in ARMS:
        values, keep, obs = withdraw(arm, raw, mask, rows)
        assert keep.sum() == (66 if arm in ("stations", "both") else 0)
        assert len(obs) == int(arm in ("soundings", "both"))
        assert np.array_equal(values, keep.astype(np.float32))
    assert mask.sum() == 66
    rows[0]["available_at"] += HOUR
    with pytest.raises(ValueError, match="Future"):
        withdraw("cold", raw, mask, rows)


def test_intersection_and_reference_masks_are_not_imputed():
    obs = np.array([2., 4., 8., np.nan])
    arms = {arm: np.array([1., 6., 7., 99.]) for arm in ARMS}
    arms["cold"][2] = np.nan
    normal = np.array([2., np.nan, 8., 12.])
    prior = np.array([np.nan, 3., 9., 10.])
    metrics = paired(obs, arms, normal, prior)
    assert metrics["targets"] == 3 and metrics["n"] == 2
    for key in ARMS:
        assert metrics["full"]["rmse"][key] == pytest.approx(np.sqrt(2.5))
        assert metrics["climate"]["rmse"][key] == 1.
        assert metrics["persistence"]["rmse"][key] == 2.
    assert metrics["climate"]["rmse"]["climate"] == 0.
    assert metrics["persistence"]["rmse"]["persistence"] == 1.
    del arms["stations"]
    with pytest.raises(ValueError, match="Incompatible"):
        paired(obs, arms, normal, prior)


def test_locality_and_three_hour_bins_exclude_analysis():
    obs = np.arange(4.)
    arms = {arm: obs.copy() for arm in ARMS}
    local = np.array([True, False, True, True])
    hours = np.array([1., 3., 3.1, 72.])
    m = by_time(obs, arms, obs, obs, hours, local, "K")
    assert m["local"]["n"] == 3 and m["other"]["n"] == 1
    assert m["by_lead"]["3"]["n"] == 2
    assert m["by_lead"]["6"]["n"] == m["by_lead"]["72"]["n"] == 1
    assert m["by_lead"]["69"] == {"targets": 0, "n": 0}
    hours[0] = 0
    with pytest.raises(ValueError, match="verification time"):
        by_time(obs, arms, obs, obs, hours, local, "K")


def test_global_maximum_outside_common_cells_remains_visible():
    fields = {k: np.zeros((2, 2, 1, 6)) for k in ARMS}
    fields["both"][1, 1, 0, 2] = 450.
    fields["stations"][1, 1, 0, 3] = np.nan
    fields["both"][1, 0, 0, 2:4] = (120., 160.)
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    result = wind_growth(fields, common)["both"]
    assert result["peak_ms"] == [0., 450.]
    assert result["common_peak_ms"] == [0., 200.]
    assert result["common_above_150"] == [0, 1]
