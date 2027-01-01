"""Reconstruct STABLE72 maps independently and audit RECAL72 paired summaries."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid, latlon
from global_weather.high72_probability import metrics
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, digest, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.gs5_score import gate
from scripts.high72_map_check import _interpolate
from scripts.loss72_export import probabilities
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

BASE = Path(__file__).resolve().parents[1]/'experiments/measured-profile-scale'
CALENDARS = {'high': 'high72', 'exchange': 'exchange72', 'late': 'grid72_fresh'}


def check_map(actual, expected, threshold):
    if (not actual.size or actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.allclose(actual, expected, atol=1e-12, rtol=0)
            or not np.array_equal(actual >= threshold, expected >= threshold)):
        raise ValueError('Changed STABLE72 map, coverage or warning decision')
    return float(np.max(np.abs(actual-expected)))


def check_values(row, numbers):
    for key, value in numbers.items():
        text = row[key]
        if value is None:
            ok = text == ''
        elif isinstance(value, int):
            ok = int(text) == value
        else:
            ok = abs(float(text)-value) <= 1e-11
        if not ok:
            raise ValueError(f'Wrong summary {key}: {text} vs {value}')


def replay(x, thresholds):
    truth = np.hypot(x['u'], x['v']) >= 30.
    common = dict(n=len(truth), events=int(truth.sum()))
    values = {}
    for key, cut in thresholds.items():
        p = x[key]
        scores = metrics(truth, p)
        del scores['reliability']
        values[key] = dict(**scores, **counts(truth, p >= cut), threshold=cut)
    for name in ('stable', 'new', 'flow'):
        u, v = x[name+'_u'], x[name+'_v']
        norm = np.sqrt(len(u))
        values['stable_wind' if name == 'stable' else name] = dict(
            **common, **counts(truth, np.hypot(u, v) >= 30.),
            rmse_u=float(np.linalg.norm(u-x['u'])/norm), rmse_v=float(np.linalg.norm(v-x['v'])/norm))
    base = np.hypot(x['flow_u'], x['flow_v']) >= 30.
    warning = x['seasonal'] >= thresholds['seasonal']
    status = {}
    for h in range(3, 73, 3):
        use = x['lead'] == h
        status[str(h)] = gate(counts(truth[use], base[use]), counts(truth[use], warning[use]))['status']
    return values, status


def high_map(stable, loss, grid, panels, t, model, checksum, pairs):
    key = stamp(t, 'both')
    coords = []
    offset = 0
    for panel, index in panels.items():
        record = index['cases'][key]
        path = verified(loss/'paired'/panel/(key+'.npz'), record['sha256'])
        block = read_arrays(path, limit=32*1024**2)
        n = record['n']
        take = slice(offset, offset+n)
        c = block['coords']
        if (c.shape != (n, 4) or not np.array_equal(c[:, 0], pairs['lat'][take])
                or not np.array_equal(c[:, 2]/100., pairs['pressure'][take])
                or not np.array_equal(3*np.ceil(c[:, 3]/3), pairs['lead'][take])
                or not np.array_equal(block['obs'], np.column_stack((pairs['u'][take], pairs['v'][take])))
                or not np.array_equal(block['new'], np.column_stack((pairs['stable_u'][take], pairs['stable_v'][take])))):
            raise ValueError('Changed HIGH72 pair ordering or observations')
        coords.append(c)
        offset += n
    path = verified(stable/'issued'/key/'new.npy', checksum)
    field = np.load(path, mmap_mode='r', allow_pickle=False)
    if field.shape != (25, grid.n_cells, 37, 6):
        raise ValueError('Unexpected wind field')
    full = probabilities(field, latlon(grid.xyz), t, model)
    result = _interpolate(grid, full, np.concatenate(coords))
    difference = check_map(result, pairs['stable'], model['threshold'])
    return dict(n=offset, source=checksum, max_abs=difference, disagreements=0)


def run(root, stable, loss):
    dest = root/'audit.json'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    plan = read_json(BASE/'recal72.json')
    grid = build_grid(4)
    parent = read_json(BASE/'stable72/issued/issued.json')
    model = pinned(BASE/'stable72/probability.json', plan['probability'])['model']
    report = BASE/'loss72/paired/results.json'
    old = read_json(report)
    panels = {k: pinned(loss/'paired'/k/'index.json', h) for k, h in old['panel_hashes'].items()}
    decision_path = root/'tables/decision.json'
    decision = read_json(decision_path)
    index = pinned(root/'pairs/index.json', decision['inputs']['pairs/index.json'])
    seal = pinned(root/'issued/issued.json', index['issued'])
    cuts = pinned(root/'thresholds.json', index['thresholds'])
    if (any(r['plan'] != sha256(BASE/'recal72.json') for r in (index, seal, cuts, decision))
            or parent['choice'] != plan['choice'] or parent['risk_model'] != digest(model)
            or parent['grid'] != grid.fingerprint or parent['probability'] != plan['probability']
            or seal['thresholds'] != index['thresholds'] or cuts['thresholds']['stable'] != model['threshold']
            or any(r['test_read'] is not False for r in (cuts, seal, parent))
            or len(panels) != 5 or any(v['issued'] != old['issued'] for v in panels.values())):
        raise ValueError('Incompatible archive')
    path = verified(root/'tables/summary.csv', decision['files']['summary.csv'])
    with path.open(encoding='utf8') as handle:
        rows = list(csv.DictReader(handle))
    summary = {(r['sample'], r['method']): r for r in rows}
    if len(summary) != len(rows):
        raise ValueError('Duplicate summary')
    maps, checks = {}, {}
    for cohort, calendar in CALENDARS.items():
        blocks = []
        for t in map(utc, read_json(BASE/(calendar+'.json'))['issues']):
            filename = f'{cohort}/{t:%Y%m%dT%H}.npz'
            path = artifact(root/'pairs', dict(path=filename, sha256=index['files'][filename]))
            pairs = read_arrays(path, limit=64*1024**2)
            if cohort == 'high':
                key = stamp(t, 'both')
                checksum = parent['cases'][key]['files']['new']
                if seal['cases'][key]['reference'] != checksum:
                    raise ValueError('Changed HIGH72 baseline')
                maps[key] = high_map(stable, loss, grid, panels, t, model, checksum, pairs)
                print(key, maps[key], flush=True)
            blocks.append(pairs)
        data = {k: np.concatenate([b[k] for b in blocks]).astype(float) for k in blocks[0]}
        values, gates = replay(data, cuts['thresholds'])
        for method, scores in values.items():
            check_values(summary[cohort, method], scores)
        if gates != decision['cohorts'][cohort]['flow_by_lead']:
            raise ValueError('Changed FLOW72 decisions')
        checks[cohort] = dict(scores=values, flow_by_lead=gates)
    if len(maps) != 8 or len(index['files']) != 22:
        raise ValueError('Incomplete verification')
    atomic_json(dest, dict(commit=revision(), decision=sha256(decision_path), pairs=decision['inputs']['pairs/index.json'],
                           summary=decision['files']['summary.csv'], stable=sha256(BASE/'stable72/issued/issued.json'),
                           loss=sha256(report), high_maps=maps, cohorts=checks, scientific_acceptance=False))
    print('Audit', sha256(dest), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'stable', 'loss'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
