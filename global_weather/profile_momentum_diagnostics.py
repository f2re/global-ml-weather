"""Horizontal terms of pressure-coordinate momentum on the spherical mesh.

In local east/north coordinates the evaluated sum is ∂t V + ∇_V V +
f k×V + ∇_p Φ, in m s^-2. The pressure level is fixed across all inputs.
The vertical advection ω∂p V, friction and other momentum forcing are
outside this diagnostic. Its magnitude has no closure implication.

The horizontal vector form follows the momentum and pressure-gradient signs
of the ECMWF IFS hydrostatic primitive equations (CY41R1, Part III, §2.1):
https://www.ecmwf.int/sites/default/files/elibrary/2015/74327-ifs-documentation-cy41r1-part-iii-dynamics-and-numerical-procedures_1.pdf#page=6
"""
from __future__ import annotations

import math

import numpy as np

from .grid import EARTH_RADIUS_M, SphereGrid
from .joint_forecast_physics import DEFAULT_EDGE_CHUNK, _transport
from .profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY


def _tangent_basis(xyz):
    angle = np.arctan2(xyz[:, 1], xyz[:, 0])
    east = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    return np.stack((east, np.cross(xyz, east)), axis=1)


def _horizontal_gradients(grid, xyz, basis, wind, geopotential, valid, edge_chunk):
    """Fit each gradient from differences to the centre, weighted by 1/d²."""
    vectors = np.einsum("nv,nvd->nd", wind, basis)
    gram = np.zeros((grid.n_cells, 2, 2))
    response = np.zeros((grid.n_cells, 2, 3))
    support = valid.copy()
    for start in range(0, grid.edges.shape[1], edge_chunk):
        origin, neighbour = grid.edges[:, start:start + edge_chunk]
        xyz_origin, xyz_neighbour = xyz[origin], xyz[neighbour]
        cos_angle = np.einsum("ed,ed->e", xyz_origin, xyz_neighbour)
        tangent = xyz_neighbour - cos_angle[:, None] * xyz_origin
        sin_angle = np.linalg.norm(tangent, axis=-1)
        if np.any((sin_angle < 1e-12) | (cos_angle < -1 + 1e-12)):
            raise ValueError("Momentum stencil has a zero-length or antipodal edge.")
        direction = np.einsum("evd,ed->ev", basis[origin], tangent / sin_angle[:, None])
        distance = EARTH_RADIUS_M * np.arctan2(sin_angle, cos_angle)

        wind_neighbour = _transport(vectors[neighbour], xyz_neighbour, xyz_origin)
        wind_difference = np.einsum("evd,ed->ev", basis[origin], wind_neighbour - vectors[origin])
        differences = np.column_stack((wind_difference, geopotential[neighbour] - geopotential[origin]))
        np.logical_and.at(support, origin, valid[neighbour])
        np.add.at(gram, origin, direction[:, :, None] * direction[:, None, :])
        np.add.at(response, origin, direction[:, :, None] * (differences / distance[:, None])[:, None, :])

    # Compare determinant with trace², so the conditioning criterion is
    # dimensionless and also removes cells without neighbours.
    trace = np.trace(gram, axis1=1, axis2=2)
    support &= np.linalg.det(gram) > 1e-12 * trace**2
    gradient = np.full_like(response, np.nan)
    gradient[support] = np.linalg.solve(gram[support], response[support])
    return gradient, support


def horizontal_momentum_terms(
    grid: SphereGrid,
    wind_enu,
    geopotential,
    wind_mask,
    geopotential_mask,
    time_step_seconds: float,
    *,
    edge_chunk: int = DEFAULT_EDGE_CHUNK,
):
    """Evaluate a centred time and full-neighbour horizontal stencil.

    Supply wind in m/s as (3, cell, 2), ordered earlier, centre, later,
    with equal spacing in seconds. The last axis is U east and V north.
    Supply centre-time geopotential in m²/s² as (cell,). Both masks are
    Boolean with the same shape as their corresponding field.

    The centre requires both wind components at all three times. Its
    neighbours require centre-time wind and geopotential only. All terms
    are returned on common support in m/s², with NaN at unsupported cells.
    Only the supplied pressure level enters this diagnostic.
    """
    n = grid.n_cells
    wind = np.asarray(wind_enu, dtype=np.float64)
    phi = np.asarray(geopotential, dtype=np.float64)
    wm, pm = np.asarray(wind_mask), np.asarray(geopotential_mask)
    if (wind.shape != (3, n, 2) or phi.shape != (n,)
            or wm.shape != wind.shape or pm.shape != phi.shape
            or wm.dtype != np.bool_ or pm.dtype != np.bool_):
        raise ValueError("Momentum requires 3 wind frames, centre geopotential and matching Boolean masks.")
    if not math.isfinite(time_step_seconds) or time_step_seconds <= 0:
        raise ValueError("Momentum time spacing must be finite and positive.")
    if type(edge_chunk) is not int or edge_chunk < 1:
        raise ValueError("Momentum edge chunk must be a positive integer.")
    if not np.isfinite(wind[wm]).all() or not np.isfinite(phi[pm]).all():
        raise ValueError("Nonfinite momentum input on declared support.")

    xyz, edges = np.asarray(grid.xyz, dtype=np.float64), np.asarray(grid.edges)
    if (xyz.shape != (n, 3) or not np.allclose(np.linalg.norm(xyz, axis=1), 1, atol=1e-7, rtol=0)
            or edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu"
            or np.any(edges < 0) or np.any(edges >= n)):
        raise ValueError("Invalid spherical momentum geometry.")

    wind_valid = wm.all(-1)
    spatial_valid = wind_valid[1] & pm
    centre_wind = np.where(spatial_valid[:, None], wind[1], 0)
    gradient, support = _horizontal_gradients(
        grid, xyz, _tangent_basis(xyz), centre_wind, np.where(pm, phi, 0), spatial_valid, edge_chunk,
    )
    support &= wind_valid[0] & wind_valid[2]
    local_change = np.full((n, 2), np.nan)
    local_change[support] = (wind[2, support] - wind[0, support]) / (2 * time_step_seconds)
    advection = np.einsum("ni,nij->nj", centre_wind, gradient[..., :2])
    coriolis = (2 * EARTH_ANGULAR_VELOCITY * xyz[:, 2])[:, None] * np.column_stack(
        (-centre_wind[:, 1], centre_wind[:, 0]),
    )
    terms = {
        "local_wind_change": local_change,
        "horizontal_wind_advection": advection,
        "coriolis": coriolis,
        "geopotential_gradient": gradient[..., 2],
    }
    for term in terms.values():
        term[~support] = np.nan
    terms["horizontal_momentum_sum"] = sum(terms.values())
    return {
        **terms,
        "support": support,
        "units": "m s-2",
        "omitted_terms": ("vertical_advection", "friction_and_other_momentum_forcing"),
    }
