"""Station-only recovery must not change issuance support or the original branch."""
import numpy as np
import pytest

from global_weather.surface_recovery import recover_surface
from global_weather.station_climatology import StationClimatology


ISSUE = "2026-01-31T21:00:00Z"


def inputs():
    frame = np.array([[285., 275., 1., -1., 92000., 101000.]], dtype=np.float32)
    monthly = np.repeat(frame[None], 12, axis=0)
    climate = StationClimatology(monthly, np.ones(6),
                                 monthly_counts=np.ones_like(monthly, dtype=np.int64))
    history = np.full_like(monthly, np.nan)
    return np.repeat(frame[None], 25, axis=0), history, np.isfinite(history), climate


def test_exact_baseline_and_cold_outputs_do_not_alias_the_input():
    x, raw, mask, climate = inputs()
    x[2, 0, 1] = np.nan
    original = x.tobytes()
    for mode in ("baseline", "analysis"):
        result = recover_surface(x, raw, mask, climate, ISSUE, mode=mode)
        assert result.tobytes() == original
        assert not np.shares_memory(result, x)
    raw[-1, 0, 2], mask[-1, 0, 2] = 8., True
    assert recover_surface(x, raw, mask, climate, ISSUE).tobytes() == original


def test_scalar_age_month_boundary_and_pressure_are_independent():
    x, raw, mask, climate = inputs()
    initial = x.copy()
    raw[-3, 0, 0] = 295.
    raw[-2, 0, 2] = 11.
    raw[-1, 0, 2] = -6.
    raw[-2, 0, 4] = 93000.
    mask[:] = np.isfinite(raw)
    raw[-1, 0, 4] = 1.e6  # An unadmitted value is never consulted.
    climate.monthly[1, 0, 0] += 3.
    climate.monthly[1, 0, 4] -= 100.
    y = recover_surface(x, raw, mask, climate, ISSUE, mode="analysis")
    np.testing.assert_array_equal(x, initial)
    np.testing.assert_array_equal(y[0], x[0])
    np.testing.assert_array_equal(y[..., [1, 3, 5]], x[..., [1, 3, 5]])
    assert y[1, 0, 0] == pytest.approx(285. + 13.*np.exp(-5/12))
    assert y[1, 0, 2] == pytest.approx(1. - 7.*np.exp(-3/9))
    assert y[1, 0, 4] == pytest.approx(92000. + 900.*np.exp(-4/36), abs=.01)
    assert y[-1, 0, 4] == pytest.approx(92000. + 900.*np.exp(-73/36), abs=.01)


def test_no_synthetic_anomaly_for_missing_source_or_target_month():
    x, raw, mask, climate = inputs()
    raw[-1] = x[0]+5.
    mask[-1] = True
    climate.monthly_counts[0, 0, 2] = 0
    climate.monthly_counts[1, 0, 3] = 0
    x[1, 0, 4] = np.nan
    y = recover_surface(x, raw, mask, climate, ISSUE, mode="analysis")
    np.testing.assert_array_equal(y[..., 2:4], x[..., 2:4])
    np.testing.assert_array_equal(np.isnan(y), np.isnan(x))
    assert y[1, 0, 0] > x[1, 0, 0]


@pytest.mark.parametrize("channel, value", [(0, 259.), (1, 295.)])
def test_condensation_constraint_preserves_the_untouched_channel(channel, value):
    x, raw, mask, climate = inputs()
    raw[-1, 0, channel], mask[-1, 0, channel] = value, True
    y = recover_surface(x, raw, mask, climate, ISSUE, mode="analysis")
    np.testing.assert_array_equal(y[..., 1-channel], x[..., 1-channel])
    assert y[1, 0, 1] == y[1, 0, 0]
    assert np.all(y[..., 1] <= y[..., 0])


def test_wrong_time_window_mask_and_invalid_admitted_inputs_fail_closed():
    x, raw, mask, climate = inputs()
    for values, valid, issue in ((raw, mask, "2026-01-31T21:30:00Z"),
                                 (raw, mask.astype(np.int8), ISSUE),
                                 (raw[:-1], mask[:-1], ISSUE)):
        with pytest.raises(ValueError):
            recover_surface(x, values, valid, climate, issue, mode="analysis")
    mask[-1, 0, 4] = True
    with pytest.raises(ValueError):
        recover_surface(x, raw, mask, climate, ISSUE, mode="analysis")
    raw[-1, 0, 4] = 980.
    with pytest.raises(ValueError, match="Pa"):
        recover_surface(x, raw, mask, climate, ISSUE, mode="analysis")
