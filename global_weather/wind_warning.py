"""Causal station features for strict exceedance of the monthly wind-speed p95."""
from __future__ import annotations

from calendar import isleap
from datetime import datetime, timedelta
import math

import numpy as np

from .observations import utc


WINDOWS = (3, 6, 12)
LEADS = tuple(range(3, 73, 3))
FEATURE_NAMES = (
    *(f"{name}_{hours}h" for hours in WINDOWS for name in (
        "coverage", "mean_speed_margin", "mean_u", "mean_v", "trend_speed", "trend_u", "trend_v",
        "std_speed", "std_u", "std_v", "peak_speed_margin", "peak_u", "peak_v", "exceedance_fraction")),
    "last_speed_margin", "last_u", "last_v", "pair_age", "last_exceeded",
    *(f"{stat}_{name}" for stat in ("latest", "trend", "coverage", "age")
      for name in ("temperature", "dewpoint_depression", "pressure", "mslp")),
    "p95", "p95_available", "background_u", "background_v", "background_dewpoint_depression",
    "x", "y", "z", "issue_sin", "issue_cos", "valid_sin", "valid_cos",
    "season_sin", "season_cos", "lead", "log_lead",
)


def _statistics(values, valid):
    """Masked means, population spread and OLS change per three hours."""
    count = valid.sum(axis=0)
    norm = np.maximum(count, 1)
    mean = np.where(valid, values, 0.).sum(axis=0) / norm
    residual = np.where(valid, values - mean, 0.)
    spread = np.sqrt((residual ** 2).sum(axis=0) / norm)
    hours = np.arange(len(values))[:, None, None]
    offsets = (hours - (hours * valid).sum(axis=0) / norm) * valid
    trend = np.divide(3 * (offsets * residual).sum(axis=0), (offsets ** 2).sum(axis=0),
                      out=np.zeros_like(mean), where=count > 1)
    return mean, spread, trend, count


def _latest(values, valid):
    age = valid[::-1].argmax(axis=0)
    latest = np.take_along_axis(values, (len(values) - 1 - age)[None], axis=0)[0]
    return np.where(valid.any(axis=0), latest, 0.), age / (len(values) - 1)


def _wind(wind, paired, threshold, wind_scale):
    """Compare observations to the forecast month's threshold, including across month boundaries."""
    known = np.isfinite(threshold)
    # Keep valid calm stations (p95=0). A missing threshold has its own flag
    # and cannot create an exceedance or provide a substitute event label.
    cutoff = np.where(known, threshold, 0.)
    scale = np.maximum(cutoff, wind_scale)
    centre = np.column_stack((cutoff, np.zeros((len(cutoff), 2))))
    blocks = []
    for length in WINDOWS:
        vectors, valid = wind[-length:], paired[-length:]
        mean, spread, trend, count = _statistics(vectors, valid[..., None])
        # Use both components of the same fastest report. Choose the most recent tie.
        speed = np.where(valid, vectors[..., 0], -np.inf)
        index = length - 1 - speed[::-1].argmax(axis=0)
        peak = vectors[index, np.arange(len(index))]
        fraction = (speed > cutoff).sum(axis=0) / np.maximum(count[:, 0], 1)
        blocks.extend((count / length, np.where(count > 0, mean - centre, 0.) / scale[:, None],
                       trend / scale[:, None], spread / scale[:, None],
                       np.where(count > 0, peak - centre, 0.) / scale[:, None], fraction * known))
    latest, age = _latest(wind, paired[..., None])
    has_pair = paired.any(axis=0)
    blocks.extend((np.where(has_pair[:, None], latest - centre, 0.) / scale[:, None], age,
                   has_pair & known & (latest[:, 0] > cutoff)))
    return np.column_stack(blocks)


def _weather(values):
    return np.stack((values[..., 0], values[..., 0] - values[..., 1], values[..., 4], values[..., 5]), axis=-1)


def features(raw: np.ndarray, mask: np.ndarray, latlon: np.ndarray, monthly: np.ndarray,
             scales: np.ndarray, limits: np.ndarray, issue: datetime) -> np.ndarray:
    """Return [24, stations, 79] for +3 to +72 h without accessing forecast targets.

    The caller masks all unavailable reports in the 12 bins ending at issue.
    Monthly means, anomaly scales and quantile thresholds must be train-only.
    Coverage distinguishes calm observations, singleton windows and empty windows.
    The target mask must independently require a finite valid-month wind threshold.
    """
    issue = utc(issue)
    if issue.minute or issue.second or issue.microsecond:
        raise ValueError("Wind warnings need hourly UTC bins.")
    raw, mask, latlon, monthly, scales, limits = map(np.asarray, (raw, mask, latlon, monthly, scales, limits))
    if (raw.ndim != 3 or raw.shape != (12, raw.shape[1], 6) or not raw.shape[1]
            or mask.shape != raw.shape or mask.dtype != bool or monthly.shape != raw.shape
            or limits.shape != (*raw.shape[:2], 3) or scales.shape != (6,) or latlon.shape != (raw.shape[1], 2)):
        raise ValueError("Incompatible wind history, mask, station axis or reference.")
    p95 = limits[..., 2]
    if (not all(np.isfinite(a).all() for a in (raw[mask], monthly, scales, latlon))
            or (scales <= 0).any() or (np.abs(latlon) > [90, 180]).any()
            or np.isinf(p95).any() or (p95 < 0).any()):
        raise ValueError("Invalid wind inputs, coordinates, scales or p95.")

    # Match the float64 hypot and strict comparison used in the event labels.
    clean = np.where(mask, raw, 0.).astype(np.float64)
    paired = mask[..., 2] & mask[..., 3]
    u, v = clean[..., 2], clean[..., 3]
    wind = np.stack((np.hypot(u, v), u, v), axis=-1)
    wind_scale = math.hypot(*scales[2:4])
    weather_scales = np.array([scales[0], math.hypot(*scales[:2]), *scales[4:]])
    valid = np.stack((mask[..., 0], mask[..., 0] & mask[..., 1], mask[..., 4], mask[..., 5]), axis=-1)
    history = _weather(clean)
    months = [(issue - timedelta(hours=h)).month - 1 for h in range(11, -1, -1)]
    latest, age = _latest((history - _weather(monthly[months])) / weather_scales, valid)
    # Physical differences avoid interpreting a monthly normal change as a pressure tendency.
    _, _, trend, count = _statistics(history, valid)
    weather = np.column_stack((latest, trend / weather_scales, count / 12, age))

    latitude, longitude = np.deg2rad(latlon.astype(np.float64)).T
    phase = longitude + math.tau * issue.hour / 24
    geometry = np.column_stack((np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                                np.sin(latitude), np.sin(phase), np.cos(phase)))
    times = [issue + timedelta(hours=lead) for lead in LEADS]
    months = np.array([t.month - 1 for t in times])
    out = np.empty((len(LEADS), len(latlon), len(FEATURE_NAMES)), dtype=np.float32)
    for month in np.unique(months):
        threshold = p95[month]
        climate = monthly[month]
        background = np.column_stack((np.nan_to_num(threshold) / wind_scale, np.isfinite(threshold),
                                      climate[:, 2:4] / scales[2:4],
                                      (climate[:, 0] - climate[:, 1]) / weather_scales[1]))
        out[months == month, :, :-6] = np.column_stack(
            (_wind(wind, paired, threshold, wind_scale), weather, background, geometry))

    lead = np.asarray(LEADS)[:, None]
    local_valid = phase + lead * math.tau / 24
    season = np.array([(t.timetuple().tm_yday - 1 + t.hour / 24) / (365 + isleap(t.year))
                       for t in times])[:, None] * math.tau
    out[..., -6:] = np.stack(np.broadcast_arrays(np.sin(local_valid), np.cos(local_valid),
                                                 np.sin(season), np.cos(season),
                                                 lead / 72, np.log1p(lead) / np.log1p(72)), axis=-1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite wind-warning features.")
    return out
