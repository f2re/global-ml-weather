"""Offline momentum budget on the common, continuously exposed Mesh4 stencils.

In each local east/north frame write W = U + iV. Then W' = -ifW - grad(Phi)
plus other tendencies. For a piecewise constant acceleration over 3 h, the
rotation R and acceleration integral B are exact, including at the equator.
This diagnosis of archived forecasts does not advance the network or read
observations. A fixed forcing here retains the actual path's other tendencies.
"""
from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
import torch

from global_weather.direct_wind_momentum import IsobaricGradient, STEP_SECONDS
from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json, read_arrays
from global_weather.profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY
from global_weather.profile_physics import EPSILON, RD
from scripts.aviation_assimilation import WP
from scripts.issue_real_fields import ISSUE, LEADS, PRESSURE
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_columns import layers


def rotation(f):
    angle = np.asarray(f) * STEP_SECONDS
    half = np.exp(-0.5j * angle)
    return half**2, STEP_SECONDS * half * np.sinc(angle / (2 * np.pi))


def common_stencils(valid, neighbours):
    """Each cell uses one fixed bottom isobar shared with all its neighbours."""
    complete = valid & valid[neighbours].all(axis=1)
    keep = np.logical_and.accumulate(complete[:, ::-1], axis=1)[:, ::-1]
    if not keep.any():
        raise ValueError('No continuously supported column')
    return keep


def accelerations(frame, pressure, neighbours, weights, keep):
    """Split -grad(Phi) in m/s² via edge differences of hypsometric thickness.

    At each edge the exact symmetric split of delta(T*q) assigns the product
    once, via mean(q)*delta(T) and mean(T)*delta(q). The anchor here is the
    lowest continuously shared isobar, not surface pressure or the decoder bias.
    """
    x = np.asarray(frame, dtype=np.float64)
    other = x[neighbours]
    thermal, moisture = layers(x[:, None], other, pressure)

    def gradient(delta):
        return -np.einsum('cn,cnl->cl', weights, delta)

    def thickness(parts):
        increments = gradient(np.where(keep[:, None, :-1], parts, 0.))
        return np.pad(np.cumsum(increments, axis=1), ((0, 0), (1, 0)))

    raw = gradient(other[..., 4] - x[:, None, :, 4])
    total = np.where(keep, raw, 0.)
    bottom = np.argmax(keep, axis=1)[:, None]
    anchor = np.where(keep, np.take_along_axis(total, bottom, axis=1), 0.)
    t, q = thickness(thermal), thickness(moisture)
    if not all(np.isfinite(a).all() for a in (total, anchor, t, q)):
        raise ValueError('Invalid gradient on a retained column')
    return dict(anchor=anchor, temperature=t, humidity=q, hydro_error=total-anchor-t-q)


def hydro_error(frame, pressure, keep):
    """Largest absolute per-layer hydrostatic defect on the same support, m²/s²."""
    x = np.asarray(frame, dtype=np.float64)
    tv = x[..., 0] * (1 + (1/EPSILON - 1) * x[..., 1])
    dz = RD * (tv[:, 1:] + tv[:, :-1]) * .5 * np.log(pressure[:-1] / pressure[1:])
    defect = np.diff(x[..., 4], axis=1) - dz
    active = keep[:, :-1] & keep[:, 1:]
    return float(np.abs(defect[active]).max()) if active.any() else None


def summarize(wind, terms, keep, areas, ll, pressure):
    """Area-weighted RMS vector lengths, with equal weight per retained level."""
    area = np.broadcast_to(areas[:, None], keep.shape)

    def stats(mask):
        if not mask.any():
            return None
        return dict(n=int(mask.sum()), rms_ms={
            key: float(np.sqrt(np.average(abs(value[mask])**2, weights=area[mask])))
            for key, value in terms.items()})

    def peak(mask):
        cell, level = np.unravel_index(np.argmax(np.where(mask, abs(wind), -1.)), keep.shape)
        row = dict(cell=int(cell), latlon=ll[cell].tolist(), hpa=float(pressure[level]/100),
                   speed_ms=float(abs(wind[cell, level])), supported=bool(keep[cell, level]))
        if row['supported']:
            row['anchor_hpa'] = float(pressure[keep[cell].argmax()] / 100)
            row['uv_ms'] = {k: [float(z[cell, level].real), float(z[cell, level].imag)]
                            for k, z in terms.items()}
        return row

    return dict(global_common=stats(keep), equatorial_10deg=stats(keep & (abs(ll[:, :1]) <= 10)),
                peak=peak(np.isfinite(wind)), common_peak=peak(keep))


def diagnose(fields, keep, neighbours, weights, f, areas, ll, pressure, *, frozen=False):
    """Archive arrays are time, cell, level, variable with 3 h between frames."""
    r, b = rotation(f[:, None])
    wind = fields[..., 2].astype(float) + 1j * fields[..., 3].astype(float)
    first = accelerations(fields[0], pressure, neighbours, weights, keep)
    fixed = {k: np.zeros_like(v) for k, v in first.items()}
    varying = {k: np.zeros_like(v) for k, v in first.items()}
    leads = {}
    defects = [hydro_error(frame, pressure, keep) for frame in fields]
    own = [hydro_error(frame, pressure, np.isfinite(frame[..., [0, 1, 4]]).all(-1))
           for frame in fields]
    for step in range(1, len(fields)):
        now = first if frozen or step == 1 else accelerations(
            fields[step-1], pressure, neighbours, weights, keep)
        for key in first:
            fixed[key] = r * fixed[key] + b * first[key]
            varying[key] = r * varying[key] + b * (now[key] - first[key])
        if 3 * step not in (3, 24, 48, 72):
            continue
        rotated = r**step * wind[0]
        pg0, change = sum(fixed.values()), sum(varying.values())
        terms = dict(actual=wind[step], rotated_initial=rotated,
                     fixed_pg=pg0, changing_pg=change, total_pg=pg0+change,
                     other=wind[step]-rotated-pg0-change)
        for name, values in [('fixed', fixed), ('changing', varying)]:
            terms.update({name+'_'+k: v for k, v in values.items()})
        leads[str(3 * step)] = summarize(wind[step], terms, keep, areas, ll, pressure)
    return dict(by_lead=leads, max_layer_hydro_error_m2_s2=defects,
                own_max_layer_hydro_error_m2_s2=own,
                valid_wind_by_frame=np.isfinite(wind).sum(axis=(1, 2)).tolist(),
                wind_mask_transitions=int(np.count_nonzero(np.diff(np.isfinite(wind), axis=0))))


def audit(folder, output, receipt, modes):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest = pinned(folder / 'issued.json', receipt)
    if (manifest['issue'] != ISSUE.isoformat() or manifest['wp_sha256'] != WP
            or manifest['hours'] != 72 or manifest['target_windows_read'] is not False):
        raise ValueError('Unexpected issue, inputs or forecast horizon')
    if not modes or len(set(modes)) != len(modes):
        raise ValueError('Specify unique modes')
    grid = build_grid(4)
    ll = latlon(grid.xyz)
    lon = np.deg2rad(ll[:, 1])
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    basis = np.stack((east, np.cross(grid.xyz, east)), axis=1)
    op = IsobaricGradient(grid, basis, device='cpu', dtype=torch.float64)
    neighbours = op.neighbours.numpy()
    weights = op.weights[:, 0].numpy() + 1j * op.weights[:, 1].numpy()
    f = 2 * EARTH_ANGULAR_VELOCITY * grid.xyz[:, 2]
    valid = np.ones((grid.n_cells, len(PRESSURE)), dtype=bool)
    archives = {}
    for mode in modes:
        if not re.fullmatch(r'(cold|both|stations|soundings)_[A-Za-z0-9_-]+', mode):
            raise ValueError('Invalid archive mode')
        filename = mode + '.npz'
        x = read_arrays(verified(folder / filename, manifest['files'][filename]))['profiles']
        if x.shape != (len(LEADS), *valid.shape, 6) or x.dtype.kind != 'f' or np.isinf(x).any():
            raise ValueError('Invalid archive fields')
        valid &= np.isfinite(x[..., :5]).all(axis=(0, 3))
        archives[mode] = x
    keep = common_stencils(valid, neighbours)
    runs = {k: diagnose(x, keep, neighbours, weights, f, grid.areas_m2, ll, PRESSURE.astype(float),
                        frozen=k.endswith("_fixed_phi"))
            for k, x in archives.items()}
    atomic_json(output, dict(receipt=receipt, forecast_commit=manifest['commit'], issue=manifest['issue'],
                             lead_hours=LEADS.tolist(), common_cell_levels=int(keep.sum()),
                             support='Complete common T q U V Phi stencils across all times and modes. '
                                     'Continuous to 1 hPa. RMS weighted by area per level.',
                             budget='W = rotated_initial + fixed_pg + changing_pg + other. '
                                    'Other includes learned tendencies, rounding and interventions. Wave modes report a 3h fixed-within-step PG diagnostic, with substep differences in other. '
                                    'Changing PG is zero for fixed_phi on permanent support. Other runs use actual Phi changes.',
                             modes=runs, scientific_acceptance=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--modes', nargs='+', default=['cold_base', 'both_base', 'both_localized'])
    audit(**vars(parser.parse_args()))
