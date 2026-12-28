"""Check a sealed D1/D2 replay, without model execution or target access."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.r1_replay import TOL, VARIABLES
from scripts.score_wind_extremes import verified


def norm(x):
    return np.linalg.norm(x.astype(np.float64), axis=-1)


def effects(trace):
    full, direct, edge, neither = (trace[k].astype(float) for k in ('M11', 'M10', 'M01', 'M00'))
    valid = np.logical_and.reduce([trace['valid_' + tag].all(-1)
                                   for tag in ('M11', 'repeat', 'M00', 'M10', 'M01', 'L0')])
    keep = valid & trace['pg']
    if not keep.any():
        raise ValueError('No common complete pressure stencil')
    p = trace['physical'].astype(float) - trace['rotated']
    learned_pg = full - direct
    vectors = dict(explicit=p, edge=learned_pg, repeat=full-trace['repeat'],
                   interaction=full-direct-edge+neither, learned=trace['increment'],
                   pressure_replay_error=full-edge-p,
                   learned_replay_error=full-trace['L0']-trace['increment'],
                   anchor=trace['anchor'], thickness=trace['thickness'],
                   column_error=p-trace['anchor']-trace['thickness'])
    denom = np.sum(p[keep] ** 2)
    result = dict(n=int(keep.sum()), projection=float(np.sum(p[keep]*learned_pg[keep])/denom)
                  if denom else None)
    for name, x in vectors.items():
        magnitude = norm(x[keep])
        if not np.isfinite(magnitude).all():
            raise ValueError('Nonfinite contrast')
        result[name] = dict(rms=float(np.sqrt(np.mean(magnitude**2))), maximum=float(magnitude.max()))
    return result


def point(trace, cell, level):
    keys = ['w', 'rotated', 'physical', 'increment', 'M11', 'M10', 'M01', 'M00',
            'anchor', 'thickness']
    row = {key: trace[key][cell, level].tolist() for key in keys}
    row['pressure'] = (trace['physical'][cell, level] - trace['rotated'][cell, level]).tolist()
    return dict(row, cell=int(cell), hpa=float(trace['pressure_pa'][level]/100),
                latlon=trace['latlon'][cell].tolist(), pg=bool(trace['pg'][cell, level]),
                additive=bool(trace['valid'][cell, level].all()))


def compare(x, y):
    if x.shape != y.shape or x.ndim != 4 or x.shape[-1] != 6 or len(x) < 2:
        raise ValueError('Missing frames or incompatible layouts')
    report = {}
    for name, i in VARIABLES.items():
        a, b = x[:2, ..., i], y[:2, ..., i]
        keep = np.isfinite(a)
        if (not np.array_equal(keep, np.isfinite(b)) or not keep.any(axis=(1, 2)).all()
                or np.isinf(a).any() or np.isinf(b).any()):
            raise ValueError('Missing or different support for ' + name)
        delta = np.abs(a[keep].astype(float) - b[keep])
        report[name] = dict(n=len(delta), maximum=float(delta.max()),
                            above=int(np.count_nonzero(delta > TOL[name])))
    return report


def check(folder, archive, output):
    receipt = read_json(folder/'issued.json')
    seal = read_json(verified(archive/'seal.json',
                             'c4e1f257fa2c7fc8d53ae5a956a490219e8b2566f45bfc73801148cd9fe2dc60'))
    summary = read_json(verified(folder/'summary.json', receipt['summary_sha256']))

    def arrays(key):
        name = key + '.npz'
        return read_arrays(verified(folder/name, receipt['files'][name]))

    peaks, traces, results = {}, {}, {}
    for arm in ('cold', 'both'):
        name = 'fields_' + arm + '.npz'
        historical = read_arrays(verified(archive/name, seal[name]))['profiles']
        trace = traces[arm] = arrays('trace_' + arm)
        base = arrays(arm + '_base')['profiles']
        observed = arrays(arm + '_M11')['profiles']
        if len(base) != receipt['hours']//3 + 1:
            raise ValueError('Incomplete forecast')
        speed = norm(observed[1, ..., 2:4])
        peaks[arm] = np.unravel_index(np.nanargmax(speed), speed.shape)
        row = summary[arm + '_M11']['budget'][0]
        results[arm] = dict(archive=compare(base[:2], historical), hook=compare(base, observed),
                            effects=effects(trace), budget=row)
    for arm, trace in traces.items():
        results[arm]['peaks'] = {name: point(trace, *key) for name, key in peaks.items()}
    ok = all(not metric['above'] for arm in results.values() for name in ('archive', 'hook')
             for metric in arm[name].values())
    ok &= all(row['budget']['max_abs_velocity_residual'] <= .0002
              and row['budget']['max_abs_energy_residual'] <= .02 for row in results.values())
    if output.exists():
        raise FileExistsError(output)
    atomic_json(output, dict(first_step_within_tolerance=ok, arms=results,
                             receipt=sha256(folder/'issued.json')))
    if not ok:
        raise SystemExit("First step differs beyond tolerance")


if __name__ == '__main__':
    parser = ArgumentParser()
    for label in ('folder', 'archive', 'output'):
        parser.add_argument(label, type=Path)
    check(**vars(parser.parse_args()))
