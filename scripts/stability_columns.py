"""Decompose the diagnosed 1 hPa pulse between two analyses at one fixed cell."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.direct_wind_momentum import IsobaricGradient, forced_coriolis
from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY
from global_weather.profile_physics import RD, EPSILON
from scripts.issue_real_fields import PRESSURE
from scripts.score_wind_extremes import verified


def layers(x, y, pressure):
    """Exact symmetric split of the difference of layer thicknesses, y minus x."""
    t, q = x[..., 0], x[..., 1]
    u, r = y[..., 0], y[..., 1]
    c = 1 / EPSILON - 1
    thermal = (u - t) * (1 + c * (q + r) / 2)
    moisture = c * (u + t) * (r - q) / 2

    def changes(delta):
        return RD * (delta[..., 1:] + delta[..., :-1]) / 2 * np.log(pressure[:-1]/pressure[1:])
    return changes(thermal), changes(moisture)


def audit(folder, output):
    manifest = read_json(folder/'issued.json')
    grid = build_grid(4)
    ll = latlon(grid.xyz)
    lat, lon = np.deg2rad(ll).T
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lat)))
    basis = np.stack((east, np.cross(grid.xyz, east)), axis=1)
    op = IsobaricGradient(grid, basis, device='cpu', dtype=torch.float64)

    def get(name):
        return read_arrays(verified(folder/name, manifest['files'][name]))

    trace = get('trace_both.npz')
    if not np.array_equal(trace['pressure_pa'], PRESSURE) or not np.allclose(ll, trace['latlon']):
        raise ValueError('Different vertical or horizontal grid')
    fields = {k: get(k+'.npz')['profiles'][:2].astype(float)
              for k in ('cold_base', 'both_base', 'both_localized')}
    first = fields['both_base'][1]
    cell, top = np.unravel_index(np.nanargmax(np.hypot(first[..., 2], first[..., 3])), first.shape[:2])
    if PRESSURE[top] != 100 or not trace['pg'][cell, top]:
        raise ValueError('Expected a supported 1 hPa peak')
    indices = op.neighbours[cell].numpy()
    points = np.r_[cell, indices]
    f = torch.tensor([2 * EARTH_ANGULAR_VELOCITY * grid.xyz[cell, 2]], dtype=torch.float64)

    def impulse(phi):
        a = -(op.weights[cell].numpy() @ (phi[1:] - phi[0]))
        acc = torch.tensor(a.T[None, ...], dtype=torch.float64)
        return forced_coriolis(torch.zeros_like(acc), acc, f).numpy()[0].T

    valid = np.logical_and.reduce([np.isfinite(v[0, points, :, :5]).all(axis=(0, 2))
                                   for v in fields.values()])
    start = int(np.flatnonzero(~valid)[-1] + 1) if not valid.all() else 0
    if start >= top:
        raise ValueError('No contiguous atmospheric column')
    p = PRESSURE[start:].astype(float)
    rows = {}
    for run in ('cold_base', 'both_localized'):
        x, y = (fields[k][0, points, start:] for k in ('both_base', run))
        dt, dq = layers(x, y, p)
        t, q = impulse(dt), impulse(dq)
        diff = impulse(y[..., 4] - x[..., 4])
        anchor, actual = diff[:, 0], diff[:, -1]
        error = actual - anchor - t.sum(1) - q.sum(1)
        if not np.isfinite(error).all() or np.max(np.abs(error)) > .01:
            raise ValueError("Hydrostatic impulse decomposition does not close to 1 cm/s")
        if run == 'cold_base':
            cold = get('trace_cold.npz')
            def pulse(a):
                return a['physical'][cell, top] - a['rotated'][cell, top]
            if not np.allclose(actual, pulse(cold) - pulse(trace), atol=.001, rtol=0):
                raise ValueError("Column attribution differs from direct step")
        rows[run] = dict(change=actual.tolist(), reference_level=anchor.tolist(),
                         temperature=t.sum(1).tolist(), humidity=q.sum(1).tolist(),
                         closure=error.tolist(), by_layer_temperature=t.T.tolist(),
                         by_layer_humidity=q.T.tolist())
    if output.exists():
        raise FileExistsError(output)
    atomic_json(output, dict(receipt=sha256(folder/'issued.json'), cell=int(cell), latlon=ll[cell].tolist(),
                             units='m/s, U and V', pressure_hpa=(p/100).tolist(),
                             convention='alternative minus both_base at the both_base peak',
                             comparisons=rows))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    audit(**vars(parser.parse_args()))
