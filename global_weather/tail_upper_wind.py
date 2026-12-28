"""WT-20261220. Apply causal persistence to WE, limiting isolated V increments."""

import numpy as np

from .local_wind_guard import correct as local_persistence
from .profile_graphcast_normalization import _reference


def _limit(delta: np.ndarray, pressure: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Bound each change by 3σ plus support from an adjacent isobar, in m/s.

    Only a change in the same direction can support a large increment. Use
    the original increments simultaneously, without passing a correction
    up or down the column. A missing neighbour contributes zero support.
    """
    nearby = np.abs(np.diff(np.log(pressure))) <= 0.6
    same_sign = (np.sign(delta[..., :-1]) == np.sign(delta[..., 1:])) & nearby
    magnitude = np.abs(delta)
    support = np.zeros_like(delta)
    support[..., :-1] = np.where(same_sign, magnitude[..., 1:], 0.)
    support[..., 1:] = np.maximum(support[..., 1:], np.where(same_sign, magnitude[..., :-1], 0.))
    return np.copysign(np.minimum(magnitude, support + 3 * sigma), delta)


def correct(background, pressure, grid, issue, pairs, *, mask=None) -> tuple[np.ndarray, int]:
    """Return WE V with bounded local persistence and count changed cell-level pairs.

    WE V is in m/s at 0..72 h by 3 h on the 37 GraphCast levels in Pa.
    The pinned reference loader verifies the SHA256 of both NetCDF files,
    period, units and pressure axis on every import. The scale is the global
    V state standard deviation. It is not an estimate of measurement error.

    The WG operator checks the 12 h causal window and projects paired ENU
    measurements with a 36 h decay. Only the model increment is limited.
    Invalid cells are preserved and cannot support a neighbouring increment.
    """
    ref = _reference()
    levels = np.asarray(pressure, dtype=float)
    if not np.array_equal(levels, ref["pressure_pa"]):
        raise ValueError("Expected the pinned GraphCast pressure axis in Pa")
    v = np.asarray(background)
    if v.shape != (25, grid.n_cells, len(levels)) or v.dtype.kind != "f":
        raise ValueError("Expected a floating WE V field at all leads and levels")
    valid = np.ones_like(v, dtype=bool) if mask is None else np.asarray(mask)
    if valid.shape != v.shape or valid.dtype.kind != "b" or not np.isfinite(v[valid]).all():
        raise ValueError("Invalid wind mask or nonfinite supported WE V")
    upper = levels < 10000
    sigma = np.asarray(ref["std"])[upper, ref["variables"].index("v")]
    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Invalid GraphCast V scale")
    use = valid[..., upper]
    base = np.where(use, v[..., upper], 0.).astype(np.float64)
    local, _ = local_persistence(base, levels[upper], grid, issue, pairs)
    delta = np.where(use, local - base, 0.)
    bounded = _limit(delta, levels[upper], sigma)
    result = v.copy()
    result[..., upper] = np.where(use, base + bounded, v[..., upper])
    if not np.isfinite(result[valid]).all():
        raise ValueError("Nonfinite corrected V")
    changed = use & (result[..., upper] != base)
    return result, int(changed.any(axis=0).sum())
