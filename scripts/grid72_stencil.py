"""GRID72 interpolation weights for probabilities evaluated on issued winds."""
from __future__ import annotations

import numpy as np

from global_weather.analysis.observation_operator import _horizontal, _vertical
from global_weather.grid import latlon
from scripts.issue_real_fields import LEADS, PRESSURE


def _links(points, width, lookup):
    """Resolve each distinct coordinate with the same scalar operators as HIGH72."""
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    indices = np.empty((len(unique), width), dtype=np.int64)
    weights = np.zeros((len(unique), width), dtype=np.float64)
    for i, point in enumerate(unique):
        link = lookup(*map(float, point))
        if link is None:
            raise ValueError("No pressure support for GRID72 location")
        cells, w = link
        # Exact grid centres and isobars have one donor. Repeat the index
        # so checking both pressure endpoints still tests just that level.
        indices[i] = cells[0]
        indices[i, :len(cells)] = cells
        weights[i, :len(w)] = w
    return indices[inverse.ravel()], weights[inverse.ravel()]


def stencil(grid, uv, coords):
    """Return six (N, 12) float64 matrices in time, cell, pressure order.

    Query columns are latitude, longitude (degrees), pressure (Pa), lead (h).
    Evaluate the classifier on the unrotated local winds at the donor points
    before taking the weighted sum of the probabilities. Supply issue month
    separately. Missing support at either required time rejects the batch.
    """
    uv, coords = np.asarray(uv), np.asarray(coords)
    if uv.shape != (len(LEADS), grid.n_cells, len(PRESSURE), 2) or uv.dtype.kind not in "fiu":
        raise ValueError("Expected full GRID72 wind trajectory")
    if (coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype.kind not in "fiu"
            or not np.isfinite(coords).all() or np.any((coords[:, 3] < 3) | (coords[:, 3] > 72))):
        raise ValueError("Invalid GRID72 coordinates or lead outside [3, 72]")

    size = 16384
    latitude = latlon(grid.xyz)[:, 0]
    result = {k: np.empty((len(coords), 12), dtype=np.float64)
              for k in ("u", "v", "pa", "lat", "hours", "weight")}
    for start in range(0, len(coords), size):
        rows = slice(start, start+size)
        query = coords[rows].astype(np.float64, copy=False)
        cells, area = _links(query[:, :2], 3, lambda lat, lon: _horizontal(grid, lat, lon))
        levels, vertical = _links(query[:, 2:3], 2, lambda pa: _vertical(PRESSURE, pa))
        lead = query[:, 3]
        right = np.searchsorted(LEADS, lead)
        left = np.where(LEADS[right] == lead, right, right-1)
        alpha = (lead - LEADS[left]) / 3.
        times = np.column_stack((left, right))
        temporal = np.column_stack((1.-alpha, alpha))

        # Both pressure endpoints must support the full vector in the same
        # cell. Each time bracket has its own renormalized horizontal weights.
        vectors = uv[times[:, :, None, None], cells[:, None, :, None], levels[:, None, None, :]]
        valid = np.isfinite(vectors).all(axis=(-1, -2))
        horizontal = area[:, None, :] * valid
        mass = horizontal.sum(axis=2, keepdims=True)
        if np.any(mass <= 0):
            raise ValueError("No complete wind support at a required GRID72 time")
        weight = ((horizontal / mass)[..., None] * vertical[:, None, None, :]
                  * temporal[:, :, None, None])
        result["weight"][rows] = weight.reshape(-1, 12)
        # Zero-weight features must still pass finite input and domain checks.
        active = result["weight"][rows] > 0
        missing, slot = np.nonzero(~active)
        first = active.argmax(axis=1)[missing]
        for name, field in (("u", vectors[..., 0]), ("v", vectors[..., 1]),
                            ("pa", PRESSURE[levels][:, None, None, :]),
                            ("lat", latitude[cells][:, None, :, None]),
                            ("hours", LEADS[times][:, :, None, None])):
            target = result[name][rows]
            target.reshape(weight.shape)[:] = field
            target[missing, slot] = target[missing, first]
    return result
