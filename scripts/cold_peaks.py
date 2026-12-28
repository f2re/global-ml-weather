"""Check whether extreme grid winds coincide with changing terrain support."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import read_arrays, atomic_json
from scripts.issue_real_fields import LEADS, PRESSURE
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_score import inventory


def extrema(x, points, ll, levels):
    """Track the maximum at one fixed cell/level, including adjacent cells."""
    speed = np.hypot(x[..., 2], x[..., 3])
    if not np.isfinite(speed).any((1, 2)).all():
        raise ValueError("Missing wind frame")
    time, cell, level = np.unravel_index(np.nanargmax(speed), speed.shape)
    columns = np.r_[cell, points[1, points[0] == cell]]
    local = x[:, columns, :, :5]
    exposed = np.isfinite(local).all(-1)
    ring = local[:, :, level]
    snapshots = []
    for i in range(len(x)):
        p = ring[i, 0]
        ok = exposed[i, :, level]
        snapshots.append(dict(
            lead=int(3*i), supported=int(ok.sum()), complete=bool(ok.all()),
            uv_ms=p[2:4].tolist() if np.isfinite(p[2:4]).all() else None,
            speed_ms=float(speed[i, cell, level]) if ok[0] else None,
            local_t_range_k=[float(ring[i, ok, 0].min()), float(ring[i, ok, 0].max())] if ok.any() else None,
            local_phi_range=float(np.ptp(ring[i, ok, 4])) if ok.any() else None,
            transitions_in_columns=int((exposed[i] != exposed[i-1]).sum()) if i else 0))
    return dict(peak_ms=float(speed[time, cell, level]), hour=int(3*time), cell=int(cell),
                latlon=ll[cell].tolist(), pressure_hpa=float(levels[level]/100),
                stencil_transitions=int(np.diff(exposed[..., level], axis=0).sum()),
                column_transitions=int(np.diff(exposed, axis=0).sum()), snapshots=snapshots)


def audit(folder, output, receipt):
    if output.exists():
        raise FileExistsError(output)
    ref = pinned(folder/'issued.json', receipt)
    plan = pinned(Path('experiments/measured-profile-scale/cold-balance.json'),
                  'd38a8af575e72f589fea6f7fb6c14177edc8c08ff19ee87a4b844f1167e2c0ba')
    files = inventory(ref, plan['checkpoint_sha256'], ('base', 'joint', 'wave48', 'wave96'))
    grid = build_grid(4)
    rows = {}
    for name, digest in files.items():
        x = read_arrays(verified(folder/name, digest))['profiles']
        if x.shape != (len(LEADS), grid.n_cells, len(PRESSURE), 6) or np.isinf(x).any():
            raise ValueError("Invalid issued array")
        rows[Path(name).stem] = extrema(x, grid.edges, latlon(grid.xyz), PRESSURE)
    atomic_json(output, dict(receipt=receipt, modes=rows))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('receipt')
    audit(**vars(parser.parse_args()))
