"""Optional station readout from a separate, unchanged joint-model forecast.

This postprocessor never writes back to the analysis or profile trajectory.
The station axis and the 12 admitted hourly bins must already be authenticated
by the caller. The final bin ends at issue, not at the first forecast lead.
"""
from datetime import timedelta

import numpy as np

from .observations import utc
from .station_climatology import StationClimatology
from .station_pressure_qc import MSLP, POLICY, PS


# Fixed research hypothesis, in hours. No fitting on the evaluated issue.
# Native order is T, Td, eastward wind, northward wind, station P, MSLP.
DECAY_HOURS = (12., 24., 9., 9., 36., 36.)


def _validate_forecast(x):
    if (np.isinf(x).any() or (x[..., :2] <= 0).any()
            or (x[..., 4:] <= 0).any() or (x[..., 1] > x[..., 0]).any()):
        raise ValueError("Invalid station forecast in physical units")


def recover_surface(baseline, history, history_mask, climate: StationClimatology,
                    issue, *, mode="baseline"):
    """Return [0:72:3, station, variable] in K, m/s and Pa, preserving NaNs.

    baseline is the original station branch for the *same* observation arm.
    analysis blends its forecast anomaly with the last supported station
    anomaly, with weight exp(-(lead + age)/tau). Month changes are handled in
    UTC. Missing inputs leave forecasts untouched. Lead zero is never revised.
    Pressure channels are independent and cannot establish a global P1 field.
    """
    issue = utc(issue)
    x = np.asarray(baseline)
    raw, mask = np.asarray(history), np.asarray(history_mask)
    shape = (climate.n_stations, len(DECAY_HOURS))
    if (mode not in ("baseline", "analysis") or issue.minute or issue.second
            or issue.microsecond or x.shape != (25, *shape) or x.dtype.kind != "f"
            or raw.shape != (12, *shape) or raw.dtype.kind not in "fiu"
            or mask.shape != raw.shape or mask.dtype != bool
            or not np.isfinite(raw[mask]).all()):
        raise ValueError("Expected an hourly issue, 12 masked history bins and 25 forecast frames")
    _validate_forecast(x)
    result = x.copy()
    if mode == "baseline" or not mask.any():
        return result

    counts = np.asarray(climate.monthly_counts)
    if counts.shape != (12, *shape) or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("Missing monthly station support counts")
    for j, name in enumerate((PS, MSLP), start=4):
        low, high = POLICY["range_pa"][name]
        observed = raw[..., j][mask[..., j]]
        if ((observed < low) | (observed > high)).any():
            raise ValueError("Expected admitted station pressures in Pa")
    if (raw[..., :2][mask[..., :2]] <= 0).any():
        raise ValueError("Expected admitted station temperatures in K")

    # Each channel may have its own time, support and observation age.
    age = np.full(shape, 12)
    anomaly = np.zeros(shape, dtype=np.float64)
    for hours in range(12):
        month = (issue - timedelta(hours=hours)).month - 1
        keep = (age == 12) & mask[11-hours] & (counts[month] > 0)
        anomaly[keep] = raw[11-hours][keep].astype(np.float64) - climate.monthly[month][keep]
        age[keep] = hours

    for i in range(1, 25):
        lead = 3*i
        month = (issue + timedelta(hours=lead)).month - 1
        use = (age < 12) & (counts[month] > 0) & np.isfinite(x[i])
        weight = np.exp(-(lead + age) / DECAY_HOURS)
        reference = climate.monthly[month] + anomaly
        result[i][use] = x[i][use] + weight[use] * (reference[use] - x[i][use])
        # Apply Td <= T without changing an uncorrected channel or filling a gap.
        t, td = result[i, :, 0], result[i, :, 1]
        conflict = td > t
        adjust_td = conflict & use[:, 1]
        adjust_t = conflict & ~use[:, 1]
        td[adjust_td] = t[adjust_td]
        t[adjust_t] = td[adjust_t]

    _validate_forecast(result)
    if not np.array_equal(np.isfinite(result), np.isfinite(x)):
        raise FloatingPointError("Station correction changed forecast support")
    return result
