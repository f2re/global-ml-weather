"""Offline GFS verification on the four registered DUAL72 cycles only.

The command line checks the actual archive at synthetic locations. It never
loads IGRA labels. Use a dedicated process for the ecCodes multi-field switch.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import local_path, read_json
from scripts import gfs_match
from scripts.dual72_fetch import PLAN
from scripts.dual72_history import dates
from scripts.energy_issuance import stamp
from scripts.guard72_loss import _vector
from scripts.layer72_fit import layers
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_loss import LAYERS

INDEX = '87748dc684656796b5cfbe4f02e0b66e672320216b841204e649e1638f087456'
COLUMNS = ('lat', 'lon', 'pa', 'hours')


def _cycles():
    axis = dates('test')
    selected = [utc(s) for s in read_json(PLAN)['gfs']]
    if (len(axis) != 72 or len(set(axis)) != len(axis) or len(selected) != 4 or len(set(selected)) != 4
            or any(t not in axis or t.year != 2022 or t.hour not in (0, 12) for t in selected)):
        raise ValueError('Invalid GFS verification calendar')
    return axis, {stamp(t, 'both'): (axis.index(t), t) for t in selected}


def _queries(x, axis):
    ids = _vector(x['issue'], 'issue')
    columns = [_vector(x[k], k) for k in COLUMNS]
    if (ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= len(axis)))
            or any(a.shape != ids.shape for a in columns)):
        raise ValueError('Invalid issue indices or mismatched coordinates')
    coords = np.column_stack(columns).astype(np.float64, order='C', copy=False)
    lat, lon, pa, hours = coords.T
    if (np.any(np.abs(lat) > 90) or np.any((lon < -180) | (lon > 360))
            or np.any((pa < 100) | (pa > 100000)) or np.any((hours <= 0) | (hours > 72))):
        raise ValueError('Invalid IGRA query')
    bins = 3*np.ceil(hours/3)
    for k, expected in [('lead', bins), ('year', np.array([t.year for t in axis])[ids]),
                        ('month', np.array([t.month for t in axis])[ids])]:
        if k in x and not np.array_equal(_vector(x[k], k), expected):
            raise ValueError('Misaligned GFS query '+k)
    return ids, coords, bins


def verify(folder, x):
    """Return earth-relative wind in m/s aligned to all test rows, NaN outside support."""
    axis, cycles = _cycles()
    return verify_cycles(folder, x, axis, cycles, INDEX)


def verify_cycles(folder, x, axis, cycles, digest):
    import eccodes as ec

    folder = Path(folder)
    ids, coords, bins = _queries(x, axis)
    index = pinned(gfs_match.grib.local_file(folder/'index.json'), digest)
    if set(index) != set(cycles) or any(i not in ids for i, _ in cycles.values()):
        raise ValueError('Missing GFS cycles or queries')
    pa, hours = coords[:, 2:].T
    levels = gfs_match.LEVELS_PA
    outside = (pa < levels[0]) | (pa > levels[-1])
    selected = np.isin(ids, [i for i, _ in cycles.values()])
    uv = np.full((len(ids), 2), np.nan)
    underground = np.zeros(len(ids), bool)
    by_issue = {}
    ec.codes_grib_multi_support_on()
    try:
        for key, (i, t) in cycles.items():
            entry = index[key]
            path = local_path(folder, entry['path'])
            mask = ids == i
            query = np.ascontiguousarray(coords[mask])
            wind, below, grid = gfs_match._cycle(ec, path, entry['sha256'], t, query)
            if (grid != (360, 181) or wind.shape != (len(query), 2) or below.shape != (len(query),)
                    or below.dtype != bool or np.isinf(wind).any()
                    or np.any(np.isfinite(wind).any(1) != np.isfinite(wind).all(1))
                    or np.isfinite(wind[below | outside[mask] | (query[:, 3] < 3)]).any()):
                raise ValueError('Inconsistent GFS grid, wind or support')
            uv[mask], underground[mask] = wind, below
            by_issue[key] = dict(manifest=entry['sha256'], issue=t.isoformat(), grid=grid,
                                 coords_sha256=sha256(query.astype('<f8', copy=False).tobytes()).hexdigest(),
                                 uv_sha256=sha256(wind.astype('<f8', copy=False).tobytes()).hexdigest())
    finally:
        ec.codes_grib_multi_support_off()

    valid = np.isfinite(uv).all(1)

    def coverage(mask):
        counts = gfs_match._coverage(mask, valid, underground, hours)
        return dict(counts, outside_pressure=int((mask & outside).sum()))

    for key, (i, _) in cycles.items():
        by_issue[key].update(coverage(ids == i))
    layer = layers(pa)
    meta = dict(index_sha256=digest, units='m s-1', levels_pa=levels, by_issue=by_issue,
                by_lead={str(h): coverage(selected & (bins == h)) for h in gfs_match.LEADS},
                by_layer={name: coverage(selected & (layer == j)) for j, name in enumerate(LAYERS)},
                outside_cycles=int((~selected).sum()), files=len(cycles)*len(gfs_match.LEADS),
                scientific_acceptance=False, **coverage(selected))
    if not all(row['valid'] for row in by_issue.values()):
        raise ValueError('No supported GFS queries for a registered cycle')
    return uv, meta


def preflight(folder):
    """Probe every lead, native and intermediate levels, and a pressure outside support."""
    _, cycles = _cycles()
    rows = [(i, 0., -150., p, h) for i, _ in cycles.values()
            for h in (*gfs_match.LEADS, 4.5) for p in (100., 1000., 47500., 85000., 100000.)]
    x = dict(zip(('issue', *COLUMNS), map(np.array, zip(*rows))))
    uv, meta = verify(folder, x)
    if not np.isfinite(uv[x['pa'] == 47500.]).all() or not np.isnan(uv[x['pa'] == 100.]).all():
        raise ValueError('Unexpected GFS preflight coverage')
    return dict(meta, synthetic_coordinates=True, observations_read=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(preflight(parser.parse_args().folder), allow_nan=False, indent=2))
