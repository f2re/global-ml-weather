"""WF-20261220. Lower-troposphere context from admitted IGRA soundings."""

from datetime import timedelta
from math import isfinite

import numpy as np
from scipy.spatial.distance import cdist

from .analysis.batched_profile_operator import _enu_basis
from .grid import EARTH_RADIUS_M, unit_xyz
from .observations import utc


_WIND = (
    "wind_u_ms", "wind_v_ms", "wind_speed_ms", "wind_east_fraction", "wind_north_fraction",
    "wind_pressure_pa", "wind_age_h", "wind_distance_km", "wind_mask",
)
_SHEAR = (
    "shear_du_ms", "shear_dv_ms", "shear_speed_ms", "shear_lower_speed_ms", "shear_upper_speed_ms",
    "shear_lower_pa", "shear_upper_pa", "shear_age_h", "shear_distance_km", "shear_mask",
)
_STABILITY = (
    "stability_delta_theta_k", "stability_lower_pa", "stability_upper_pa",
    "stability_age_h", "stability_distance_km", "stability_mask",
)
FEATURES = _WIND + _SHEAR + _STABILITY
_UNITS = {"temperature": "K", "u": "m s-1", "v": "m s-1"}
_STAGED_FIELDS = frozenset({
    "variable", "units", "value", "latitude", "longitude", "pressure_pa", "profile_id",
    "observed_at", "available_at", "provider", "observation_id",
})
_RADIUS_KM = 1200.0
_MIN_SPAN_PA = 10000.0


def _profiles(rows, issue):
    """ProfileDataset has already checked provenance, immutable revisions and QC."""
    start = issue - timedelta(hours=12)
    profiles = {}
    ids = set()
    for row in rows:
        name = row["variable"]
        if name not in _UNITS or not 65000 <= row["pressure_pa"] <= 105000:
            continue
        # The sealed stage_wind_factors.lower export omits source, valid and
        # sequence after admission. Do not grant this exception to partial rows.
        staged = "sequence" not in row and row.keys() == _STAGED_FIELDS
        if not staged and row.get("valid") is not True:
            continue
        observed = utc(row["observed_at"])
        if not start < observed <= issue or not observed <= utc(row["available_at"]) <= issue:
            continue
        value = row["value"]
        lat, lon = row["latitude"], row["longitude"]
        if (row["provider"] != "NOAA_IGRA2" or (not staged and row["source"] != "radiosonde")
                or row["units"] != _UNITS[name] or not isfinite(value)
                or not (-90 <= lat <= 90 and -180 <= lon <= 180)
                or (name == "temperature" and value <= 0)):
            raise ValueError("Invalid IGRA scalar")
        age = (issue - observed).total_seconds() / 3600
        key = (row["pressure_pa"], age, lat, lon, -1 if staged else row["sequence"])
        level = profiles.setdefault(row["profile_id"], {}).setdefault(key, {})
        if row["observation_id"] in ids or (name in level and not staged):
            raise ValueError("Repeated IGRA scalar")
        ids.add(row["observation_id"])
        # Distinct measurements may collide after removal of sequence. Never
        # choose an arbitrary component or average incompatible vectors.
        level[name] = None if name in level else value
    return profiles


def _supports(profiles):
    # Level tuples carry p, age, lat, lon and either paired U/V or dry theta.
    wind, shear, stability = [], [], []
    for pid in sorted(profiles):
        vectors, thermal = [], []
        for key, data in sorted(profiles[pid].items()):
            if data.get("u") is not None and data.get("v") is not None:
                vectors.append((*key[:4], data["u"], data["v"]))
            if data.get("temperature") is not None:
                theta = data["temperature"] * (100000 / key[0]) ** (287.05 / 1004)
                thermal.append((*key[:4], theta))
        for levels, store in ((vectors, shear), (thermal, stability)):
            if levels:
                # Equal pressures resolve by freshest level then position and sequence.
                low = max(levels, key=lambda level: level[0])
                high = levels[0]
                if store is shear:
                    wind.append((low,))
                if low[0] - high[0] >= _MIN_SPAN_PA:
                    store.append((low, high))
    return wind, shear, stability


def _nearest(supports, stations):
    """Minimise the farther endpoint distance, then oldest age, then profile ID."""
    if not supports:
        return
    supports.sort(key=lambda pair: max(level[1] for level in pair))
    levels = np.asarray(supports, dtype=float)
    points = unit_xyz(levels[:, :, 2], levels[:, :, 3])
    for start in range(0, len(stations), 512):
        site = stations[start:start + 512]
        chord = cdist(site, points[:, 0])
        if points.shape[1] == 2:
            np.maximum(chord, cdist(site, points[:, 1]), out=chord)
        nearest = chord.argmin(axis=1)
        d = chord[np.arange(len(site)), nearest]
        distance = 2 * EARTH_RADIUS_M / 1000 * np.arcsin(np.minimum(1, d / 2))
        keep = np.flatnonzero(distance <= _RADIUS_KM)
        if keep.size:
            yield start + keep, levels[nearest[keep]], distance[keep]


def _wind_at(level, station, basis):
    """Parallel transport along the short great-circle arc into station east/north."""
    lat, lon = level[:, 2:4].T
    point = unit_xyz(lat, lon)
    en = _enu_basis(np.deg2rad(lat), np.deg2rad(lon))
    vector = np.einsum("ni,nij->nj", level[:, 4:6], en)
    # The radius bound keeps 1 + dot(point, station) far from zero.
    scale = (vector * station).sum(axis=1) / (1 + (point * station).sum(axis=1))
    moved = vector - scale[:, None] * (point + station)
    return np.einsum("nij,nj->in", basis, moved)


def features(rows, latlon, issue):
    """Return float32 station context on (issue - 12 h, issue], in FEATURES order.

    Each block has its own nearest sounding within 1200 km and availability mask.
    Pressure endpoints are actual levels, independent for wind and temperature.
    Differences are upper minus lower. Positive dry Δθ indicates static stability
    under dry adiabatic displacement. Neither difference is divided by height.
    Calm wind has zero direction components. A missing block is entirely zero.
    """
    coords = np.asarray(latlon, dtype=float)
    if (coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all()
            or (np.abs(coords) > [90, 180]).any()):
        raise ValueError("Expected station latitude and longitude in degrees")
    stations = unit_xyz(*coords.T)
    basis = _enu_basis(*np.deg2rad(coords).T)
    out = np.zeros((len(coords), len(FEATURES)), dtype=np.float32)
    blocks = _supports(_profiles(rows, utc(issue)))
    offset = 0
    for names, supports in zip((_WIND, _SHEAR, _STABILITY), blocks):
        for idx, levels, distance in _nearest(supports, stations):
            low, high = levels[:, 0], levels[:, -1]
            if names == _STABILITY:
                values = (high[:, 4] - low[:, 4], low[:, 0], high[:, 0])
            else:
                u, v = _wind_at(low, stations[idx], basis[idx])
                speed = np.hypot(u, v)
                if names == _WIND:
                    denom = np.where(speed > 0, speed, 1)
                    values = (u, v, speed, u / denom, v / denom, low[:, 0])
                else:
                    a, b = _wind_at(high, stations[idx], basis[idx])
                    values = (a - u, b - v, np.hypot(a - u, b - v), speed, np.hypot(a, b),
                              low[:, 0], high[:, 0])
            age = levels[:, :, 1].max(axis=1)
            out[idx, offset:offset + len(names)] = np.column_stack(
                (*values, age, distance, np.ones_like(age))
            )
        offset += len(names)
    return out
