"""Audit CROSS72 seasonal warnings using archived IGRA heights and STABLE72 wind donors."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid
from global_weather.high72_probability import metrics
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.cross72_metrics import verify_issued
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_stencil import stencil
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_audit import check_map, check_values
from scripts.recal72_issue import CALENDARS, SEALS
from scripts.recal72_metrics import BASE, PREVIOUS
from scripts.recal72_validate import mapped
from scripts.score_wind_extremes import verified

PLAN = BASE/'cross72.json'
MONTHS = ('DJF', 'DJF', 'MAM', 'MAM', 'MAM', 'JJA', 'JJA', 'JJA', 'SON', 'SON', 'SON', 'DJF')


def transitions(event, old, new):
    """Keep both directions even when aggregate changes cancel."""
    gained, lost = new & ~old, old & ~new
    return dict(hits_gained=int((gained & event).sum()), hits_lost=int((lost & event).sum()),
                false_gained=int((gained & ~event).sum()), false_lost=int((lost & ~event).sum()))


def decisions(stable, seasonal, season, cuts):
    limit = cuts['safe'][season]
    p, cut = (stable, cuts['stable']) if limit is None else (seasonal, limit)
    return dict(stable=stable, seasonal=seasonal, safe=p, cut=np.full(len(p), cut, dtype=float))


def score(data, old_cut, mask):
    truth = data['event'][mask]
    old = data['stable'][mask] >= old_cut
    result = {}
    for name in ('stable', 'seasonal', 'safe'):
        p = data[name][mask]
        cut = data['cut'][mask] if name == 'safe' else old_cut
        alerts = p >= cut
        row = metrics(truth, p)
        del row['reliability']
        row.update(counts(truth, alerts))
        row.update(transitions(truth, old, alerts))
        ref = result.get('stable', row)
        if (row['hits']-ref['hits'] != row['hits_gained']-row['hits_lost']
                or row['false']-ref['false'] != row['false_gained']-row['false_lost']):
            raise ValueError('Incorrect paired transition counts')
        for k in ('misses', 'false', 'far', 'pod'):
            row['d_'+k] = None if row[k] is None or ref[k] is None else row[k]-ref[k]
        if not row['events'] or row['far'] is None or ref['far'] is None:
            row['guard'] = 'undefined'
        else:
            ok = row['d_misses'] <= 0 and row['d_false'] <= 0 and row['far'] <= ref['far']
            row['guard'] = 'pass' if ok else 'fail'
        result[name] = row
    return result


def stratify(data, cuts):
    z = data['z']
    if np.isinf(z).any():
        raise ValueError('Invalid geopotential height')
    groups = {}
    for label in ['all', *sorted(set(data['season']))]:
        mask = np.ones(len(z), dtype=bool) if label == 'all' else data['season'] == label
        measured = mask & np.isfinite(z)
        upper = measured & (z > 25000.)
        groups[label] = dict(pairs=int(mask.sum()), height_known=int(measured.sum()),
                             height_missing=int((mask & ~measured).sum()), above_25km=int(upper.sum()),
                             scores=score(data, cuts['stable'], mask),
                             upper=score(data, cuts['stable'], upper))
    return groups


def controls(folder, cohort):
    result = read_json(BASE/PREVIOUS[cohort]/'results.json')
    refs = result['panel_hashes' if cohort == 'high' else 'panels_sha256']
    panels = {k: pinned(folder/k/'index.json', v) for k, v in refs.items()}
    if any(panel['issued'] != result['issued'] or panel['panel'] != k for k, panel in panels.items()):
        raise ValueError('Wrong comparison sample')
    return panels


def archive_rows(folder, panels, key, current):
    coords, height = [], []
    start = 0
    for name, panel in panels.items():
        record = panel['cases'][key]
        path = verified(folder/name/(key+'.npz'), record['sha256'])
        raw = read_arrays(path, limit=32*1024**2)
        n, c = record['n'], raw['coords']
        take = slice(start, start+n)
        if (c.shape != (n, 4) or raw['z'].shape != (n,)
                or not np.array_equal(raw['obs'], np.column_stack((current['u'][take], current['v'][take])))
                or not np.array_equal(c[:, 0], current['lat'][take])
                or not np.array_equal(c[:, 2]/100., current['pressure'][take])
                or not np.array_equal(3*np.ceil(c[:, 3]/3), current['lead'][take])):
            raise ValueError('Changed IGRA ordering, coordinates or targets')
        coords.append(c)
        height.append(raw['z'])
        start += n
    if start != len(current['u']):
        raise ValueError('Unexpected IGRA sample size')
    return np.concatenate(coords), np.concatenate(height)


def read_pairs(folder, name, h):
    path = artifact(folder/'pairs', dict(path=name, sha256=h))
    return read_arrays(path, limit=64*1024**2)


def recover(grid, t, field, coords, z, current, cuts, model, cal):
    """Evaluate the trained logit on each wind donor before weighting by the stencil."""
    season = MONTHS[t.month-1]
    pred = mapped(model, cal, t, stencil(grid, field[..., 2:4], coords))
    differences = {}
    for name, before in [('stable', 'raw'), ('seasonal', 'seasonal'), ('global', 'global')]:
        values = current[name]
        if np.any((values < 0) | (values > 1)):
            raise ValueError('Invalid probability')
        differences[name] = check_map(pred[before], values, cuts['stable'])
    check_map(pred['seasonal'], current['seasonal'], cuts['recal'])
    if cuts['safe'][season] is not None:
        check_map(pred['seasonal'], current['seasonal'], cuts['safe'][season])
    data = decisions(current['stable'], current['seasonal'], season, cuts)
    event = np.hypot(current['u'], current['v']) >= 30.
    data.update(z=z, event=event, season=np.full(len(z), season))
    return data, dict(n=len(z), max_abs=differences, disagreements=0)


def table(root, decision, name):
    path = verified(root/'tables'/name, decision['files'][name])
    with path.open(encoding='utf8') as handle:
        rows = list(csv.DictReader(handle))
    mapping = {(r['sample'], r['axis'], r['slice'], r['method']): r for r in rows}
    if len(mapping) != len(rows):
        raise ValueError('Duplicate summary row')
    return mapping


def compare(groups, cohort, summary, strata):
    for label, group in groups.items():
        source, axis = (summary, 'total') if label == 'all' else (strata, 'season')
        for name, scores in group['scores'].items():
            row = source[cohort, axis, label, name]
            check_values(row, {k: v for k, v in scores.items() if k != 'guard'
                               and not k.endswith(('_gained', '_lost'))})
            if row['guard'] != scores['guard']:
                raise ValueError('Seasonal guard mismatch')


def run(root, recal, stable, grid, loss):
    out = root/'audit.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    result = root/'tables/decision.json'
    decision = read_json(result)
    index = pinned(root/'pairs/index.json', decision['inputs']['pairs/index.json'])
    verify_issued(root, index)
    config = pinned(root/'thresholds.json', decision['inputs']['thresholds.json'])
    cuts = config['thresholds']
    parent = BASE/'recal72'
    prior = pinned(recal/'pairs/index.json', sha256(parent/'pairs/index.json'))
    previous = pinned(recal/'thresholds.json', prior['thresholds'])
    cal = pinned(recal/'calibration.json', previous['calibration'])
    model = pinned(stable/'probability.json', cal['probability'])['model']
    if (index['thresholds'] != sha256(root/'thresholds.json') or config['test_read'] is not False
            or any(v['plan'] != sha256(PLAN) for v in (index, config, decision))
            or set(index['files']) != set(prior['files']) or cuts['stable'] != model['threshold']
            or cuts['recal'] != previous['thresholds']['seasonal'] or cal['test_read'] is not False):
        raise ValueError('Invalid CROSS72 lineage')
    summary = table(root, decision, 'summary.csv')
    strata = table(root, decision, 'strata.csv')
    mesh = build_grid(4)
    maps, cohorts = {}, {}
    for cohort, raw, source in [('exchange', grid, grid), ('high', loss/'paired', stable),
                                ('late', grid/'late', grid/'late')]:
        panels = controls(raw, cohort)
        seal = read_json(BASE/SEALS[cohort]/'issued/issued.json')
        field_name = 'new' if cohort == 'high' else 'stable'
        blocks = []
        for t in map(utc, read_json(BASE/(CALENDARS[cohort]+'.json'))['issues']):
            key = stamp(t, 'both')
            filename = f'{cohort}/{t:%Y%m%dT%H}.npz'
            current = read_pairs(root, filename, index['files'][filename])
            prev = read_pairs(recal, filename, prior['files'][filename])
            for k in ('u', 'v', 'flow_u', 'flow_v', 'lat', 'lead', 'pressure', 'recal'):
                if not np.array_equal(current[k], prev['seasonal' if k == 'recal' else k]):
                    raise ValueError('Changed RECAL72 controls')
            coords, z = archive_rows(raw, panels, key, current)
            digest = seal['cases'][key]['files'][field_name]
            path = verified(source/'issued'/key/(field_name+'.npy'), digest)
            field = np.load(path, mmap_mode='r', allow_pickle=False)
            block, maps[key] = recover(mesh, t, field, coords, z, current, cuts, model, cal)
            blocks.append(block)
            print(cohort, key, maps[key], flush=True)
        data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        cohorts[cohort] = stratify(data, cuts)
        compare(cohorts[cohort], cohort, summary, strata)
    if len(maps) != 22 or sum(len(c)-1 for c in cohorts.values()) != 10:
        raise ValueError('Missing release or season')
    atomic_json(out, dict(commit=revision(), plan=sha256(PLAN), decision=sha256(result),
                          inputs=decision['inputs'], calibration=previous['calibration'],
                          height='IGRA geopotential height in m, measured support only, z > 25000',
                          event='wind speed >= 30 m/s', maps=maps, cohorts=cohorts,
                          scientific_acceptance=False))
    print('Audit', sha256(out), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'recal', 'stable', 'grid', 'loss'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
