"""Evaluate frozen probability maps and the physical controls on the same IGRA pairs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid
from global_weather.high72_probability import LEADS, metrics
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import SEASONS, counts
from scripts.energy_issuance import stamp
from scripts.exchange72_verify import PANEL_HASHES
from scripts.flow72_validate import revision
from scripts.grid72_fit import ALL, PLAN, evaluate, guard
from scripts.grid72_fresh import PLAN as LATE, schedule
from scripts.grid72_issue import EXCHANGE, frozen
from scripts.grid72_stencil import stencil
from scripts.gs5_score import gate
from scripts.high72_map_check import _interpolate
from scripts.high72_verify import PANEL_HASHES as LATE_PANELS
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_score import _stats


def stack(parts):
    if not parts or any(set(b) != set(parts[0]) for b in parts):
        raise ValueError('Inconsistent panels')
    return {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}


def samples(root, issued, hashes, late):
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    fit = frozen(seal['heads'])
    panels = LATE_PANELS if late else PANEL_HASHES
    dates = schedule(read_json(LATE))[0] if late else list(map(utc, read_json(EXCHANGE)['issues']))
    keys = [stamp(t, 'both') for t in dates]
    if (seal['plan'] != sha256(PLAN) or seal['fresh'] is not late or seal['test_read'] is not False
            or seal['grid'] != grid.fingerprint or set(seal['cases']) != set(keys)):
        raise ValueError('Shifted forecast or calendar')
    records = {}
    for panel, checksum in zip(panels, hashes, strict=True):
        entry = pinned(root/panel/'index.json', checksum)
        if (entry['issued'] != issued or entry['panel'] != panel or entry['holdout'] != panels[panel]
                or set(entry['cases']) != set(keys)):
            raise ValueError('Wrong verification panels')
        records[panel] = entry['cases']
    rows = []
    checks = []
    for i, (t, key) in enumerate(zip(dates, keys, strict=True)):
        blocks = []
        for panel, items in records.items():
            item = items[key]
            path = verified(root/panel/(key+'.npz'), item['sha256'])
            block = read_arrays(path, limit=32*1024**2)
            n = item['n']
            if not n or any(len(x) != n for x in block.values()):
                raise ValueError('Incomplete paired inputs')
            blocks.append(dict(**block, panel=np.full(n, panel)))
        row = stack(blocks)
        n = len(row['obs'])
        row['issue'] = np.full(n, i)
        files = seal['cases'][key]['files']

        def field(name):
            source = verified(root/'issued'/key/(name+'.npy'), files[name])
            return np.load(source, allow_pickle=False, mmap_mode='r')

        links = stencil(grid, field('stable')[..., 2:4], row['coords'])
        x = {'grid_'+k: v for k, v in links.items()}
        x['month'] = np.full(n, t.month)
        for k in ALL:
            row[k] = evaluate(fit['models'][k], x)
        # Recompute probabilities from stored fields via the independent scalar operator.
        for k in ('stable_map', fit['selected']):
            p = _interpolate(grid, field(k), row['coords'])
            error = float(np.max(np.abs(row[k]-p)))
            threshold = fit['models'][k]['threshold']
            if not np.isfinite(error) or error > 1.e-12 or np.any((p >= threshold) != (row[k] >= threshold)):
                raise ValueError('Probability map changed or unsupported')
            checks.append(dict(issue=key, variant=k, n=n, max_abs=error))
            row[k] = p
        rows.append(row)
        print(key, n, checks[-1]['max_abs'], flush=True)
    return stack(rows), fit, dates, checks


def resample(rows, winner, late):
    """Resample releases jointly. The six consecutive late dates are one separate cohort."""
    rng = np.random.default_rng(461)
    if len(rows) != (6 if late else 8):
        raise ValueError('Missing release')
    if late:
        indices = rng.integers(6, size=(2000, 6))
    else:
        indices = np.hstack([rng.choice([j, j+1], (2000, 2)) for j in range(0, 8, 2)])

    def pooled(k):
        row = [r[k] for r in rows]
        n, err, hits, alerts, events = np.array([[v['n'], v['brier']*v['n'], v['hits'],
                                                   v['alerts'], v['events']] for v in row])[indices].sum(1).T
        if not np.all((n > 0) & (alerts > 0) & (events > 0)):
            raise ValueError('Unsupported bootstrap replicate')
        return dict(brier=err/n, far=1.-hits/alerts, pod=hits/events)

    a, b = pooled(winner), pooled('stable_map')
    return {k: np.percentile(a[k]-b[k], [2.5, 97.5]).tolist() for k in b}


def score(data, fit, dates, late):
    y = np.hypot(*data['obs'].T) >= 30.
    lead = 3*np.ceil(data['coords'][:, 3]/3.)
    winner = fit['selected']
    winds = ['stable', 'base', 'persistence', 'noaa'] + ([] if late else ['gfs'])
    if any(not np.isfinite(data[k]).all() for k in (*winds, 'obs', 'coords', *ALL)):
        raise ValueError('Nonfinite verification data')

    def group(mask, full=False):
        target = y[mask]
        row = dict(n=len(target), events=int(target.sum()))
        for k in winds:
            row[k] = _stats(data['obs'][mask], data[k][mask])
        for k in ALL:
            p = data[k][mask]
            r = metrics(target, p)
            if not full:
                del r['reliability']
            r.update(counts(target, p >= fit['models'][k]['threshold']))
            row[k] = r
        row['vs_flow'] = {k: gate(row['base'], row[k]) for k in ALL}
        return row

    total = group(np.ones(len(y), dtype=bool), True)
    upper = group(data['z'] > 25000.)
    by_lead = {str(h): group(lead == h) for h in LEADS}
    by_issue = {t.isoformat(): group(data['issue'] == j) for j, t in enumerate(dates)}
    panels = {str(k): group(data['panel'] == k) for k in np.unique(data['panel'])}
    months = np.array([t.month for t in dates])[data['issue']]
    seasons = {k: group(np.isin(months, v)) for k, v in SEASONS.items()}
    if any(sum(r['n'] for r in group_.values()) != len(y) for group_ in (by_lead, by_issue, panels, seasons)):
        raise ValueError('Pair accounting error')
    a, b = total[winner], total['stable_map']
    passed = {k: [h for h, r in by_lead.items() if r['vs_flow'][k]['status'] == 'pass'] for k in ALL}
    decision = dict(validation_guard=fit['validation_guard'], brier=a['brier'] < b['brier'],
                    warning_guard=guard(a, b), passed_leads=passed,
                    strict_flow=len(passed[winner]) == len(LEADS))
    decision['joint'] = all(decision[k] for k in ('validation_guard', 'brier', 'warning_guard'))
    return dict(total=total, upper=upper, by_lead=by_lead, by_issue=by_issue, panels=panels, seasons=seasons,
                paired_95=resample(list(by_issue.values()), winner, late), decision=decision, selected=winner)


def run(root, issued, panels, late=False):
    out = root/'results.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    data, fit, dates, checks = samples(root, issued, panels, late)
    result = score(data, fit, dates, late)
    atomic_json(out, dict(commit=revision(), plan=sha256(PLAN), late=late, issued=issued,
                          panels_sha256=dict(zip(LATE_PANELS if late else PANEL_HASHES, panels, strict=True)),
                          map_checks=checks, prospective=False, scientific_acceptance=False, **result))
    print(sha256(out), result['decision'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    parser.add_argument('panels', nargs='+')
    parser.add_argument('--late', action='store_true')
    run(**vars(parser.parse_args()))
