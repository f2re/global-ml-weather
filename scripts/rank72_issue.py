"""Evaluate locked RANK72 point heads on new dates and on the old common panels."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256, write_arrays
from scripts.anomaly_train import load
from scripts.cross72_audit import controls, read_pairs
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.guard72_features import forecast, level_times
from scripts.guard72_zero import memory
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN, calendar
from scripts.rank72_data import FIELDS, predictors, setup, stations, thermal_mask
from scripts.rank72_fit import ARMS, EXTRA, PRIMARY, predict
from scripts.recal72_issue import source
from scripts.recal72_metrics import validate
from scripts.recal72_pairs import matched
from scripts.season72_history import times as original
from scripts.season72_verify import _fields
from scripts.stable72_fit_risk import match


def require_empty(root, *files):
    """Fail before a replay reads any observations, including after an interrupted write."""
    for name in files:
        path = root/name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def frozen(root, seal):
    heads = pinned(root/'heads.json', seal)
    if (heads['plan'] != sha256(PLAN) or heads['test_read'] is not False or heads['primary'] != PRIMARY
            or tuple(heads['features']) != EXTRA or heads['design'] != sha256(root/'design/index.json')
            or set(heads['models']) != set(ARMS)
            or any(m['arm'] != k or not 0 <= m['threshold'] <= 1 for k, m in heads['models'].items())):
        raise ValueError('Wrong classifier, partition or feature schema')
    return heads['models']


def score_query(grid, sites, a, field, query, models):
    x = predictors(grid, sites, a, field, query)
    probs = {k: predict(m, x) for k, m in models.items()}
    return dict(pa=x['pa'], issue=x['issue'], month=x['month'],
                lead=(3*np.ceil(x['hours']/3.)).astype(int), **probs)


def save(root, name, blocks):
    bundle = stack(blocks)
    path = root/(name+'.npz')
    write_arrays(path, **bundle)
    print(name, len(bundle['event']), sha256(path), flush=True)
    return sha256(path)


@torch.no_grad()
def fresh(root, work, net, stable, axis, heads_sha, history_sha):
    require_empty(root, 'fresh.npz', 'fresh.json')
    models = frozen(root, heads_sha)
    sites = stations(axis)
    _, _, grid, _, device, lock, cores = setup(stable, net)
    core = cores['aux']
    history = pinned(work/'samples/index.json', history_sha)
    windows = history['windows']
    calendar([utc(w['issue']) for w in windows], original())
    if (history['rank72'] != sha256(PLAN) or history['holdout'] is not True
            or history['test_read'] is not False or history['archives'] != sha256(work/'archives.json')
            or history['history'] != read_json(PLAN)['history']):
        raise ValueError('Changed held-out dates')
    blocks, cases = [], {}
    for number, w in enumerate(windows):
        a = load(local_path(work/'samples', w['file']), w['digest'])
        if utc(a['issue']) != utc(w['issue']):
            raise ValueError('Changed analysis date')
        analysis, wind, digest = forecast(grid, core, a, device)
        field = thermal_mask(wind, wind, core.terrain)
        print('Issued', number, w['issue'], digest, flush=True)
        labels = load(local_path(work/'labels', w['file']), w['labels'])
        pairs, trace = match(grid, analysis, dict(new=wind, aux=wind), dict(new=core), labels,
                             number, vector_targets=True, locations=True)
        x = pairs['aux']
        scores = score_query(grid, sites, a, field, {k: x[k] for k in FIELDS}, models)
        exact3, timing = level_times(w['issue'], labels['rows'], x)
        blocks.append(dict(scores, exact3=exact3, event=x['event'], base=np.hypot(x['u'], x['v']) >= 30.))
        cases[w['issue']] = dict(analysis=w['digest'], labels=w['labels'], uv=digest, h3=timing,
                                 stations=w['stations'], sites=len(w['input_sites']), **trace)
        del field, analysis, wind
        memory(device)
    result = save(root, 'fresh', blocks)
    path = root/'fresh.json'
    atomic_json(path, dict(plan=sha256(PLAN), commit=revision(), heads=heads_sha, history=history_sha,
                           auxiliary=lock['selected']['aux']['sha256'], device=str(device), cases=cases,
                           pairs=result, test_read=True, **memory(device)))
    print('Fresh', sha256(path))


def old_query(t, i, x, batch):
    coords = batch['coords']
    if (not np.array_equal(x['lat'], coords[:, 0]) or not np.array_equal(x['pressure'], coords[:, 2]/100)
            or not np.array_equal(x['lead'], 3*np.ceil(coords[:, 3]/3))
            or any(not np.array_equal(batch[key], np.column_stack([x[p+'u'], x[p+'v']]))
                   for key, p in [('obs', ''), ('stable', 'stable_'), ('base', 'flow_')])):
        raise ValueError('Changed order, reference or support')
    return dict(lat=x['lat'], lon=coords[:, 1], hours=coords[:, 3], pa=coords[:, 2],
                u=x['stable_u'], v=x['stable_v'], year=np.full(len(coords), t.year),
                month=np.full(len(coords), t.month), issue=np.full(len(coords), i))


def retrospective(root, net, stable, axis, archive, exchange, high, loss, recal, heads_sha, fresh_sha):
    from global_weather.grid import build_grid
    require_empty(root, 'exchange.npz', 'high.npz', 'late.npz', 'forecasts.json')
    models = frozen(root, heads_sha)
    item = pinned(root/'fresh.json', fresh_sha)
    if (item['heads'] != heads_sha or item['plan'] != sha256(PLAN)
            or item['pairs'] != sha256(root/'fresh.npz')):
        raise ValueError('Mismatched historical results')
    files, cases = dict(fresh=item['pairs']), {}
    grid, sites = build_grid(4), stations(axis)
    cfg = read_json(PLAN)
    spec = pinned(PLAN.with_name('stable72.json'), cfg['stable_plan'])
    meta = pinned(net/'cache/manifest.json', spec['cache'])
    stable_cut = pinned(stable/'probability.json', cfg['probability'])['model']['threshold']
    index = pinned(recal/'pairs/index.json', cfg['pairs'])
    for cohort, parent, origin in [('exchange', exchange, archive), ('high', high, stable),
                                   ('late', archive/'late', archive/'late')]:
        dates, initial, prior = source(cohort, parent, origin, grid, meta)
        name = 'new' if cohort == 'high' else 'stable'
        links = loss/'paired' if cohort == 'high' else origin
        panels = controls(links, cohort)
        blocks = []
        for i, t in enumerate(dates):
            key = stamp(t, 'both')
            old, src = prior['cases'][key], initial['cases'][key]
            path, h = ('wide.pt', src['wide']) if cohort == 'high' else ('analysis.pt', src['field'])
            a = load(parent/'initial'/key/path, h)
            if utc(a['issue']) != t or src['sites'] != old['input_sites'] or key in cases:
                raise ValueError('Changed historical initial state')
            field = _fields(origin/'issued'/key, old, grid, (name,))[name]
            file = f'{cohort}/{t:%Y%m%dT%H}.npz'
            x = validate(read_pairs(recal, file, index['files'][file]), gfs=cohort != 'late')
            q = old_query(t, i, x, matched(links, panels, key, cohort))
            scores = score_query(grid, sites, a, field, q, models)
            blocks.append(dict(scores, event=np.hypot(x['u'], x['v']) >= 30., stable=x['stable'] >= stable_cut,
                               base=np.hypot(x['flow_u'], x['flow_v']) >= 30.))
            cases[key] = dict(analysis=h, wind=old['files'][name], n=len(x['u']), pairs=index['files'][file])
            print('Matched', key, len(x['u']), flush=True)
        files[cohort] = save(root, cohort, blocks)
    if set(cases) != set(index['checks']) or any(r['n'] != index['checks'][k]['n'] for k, r in cases.items()):
        raise ValueError('Incomplete RECAL72 common mask')
    path = root/'forecasts.json'
    atomic_json(path, dict(plan=sha256(PLAN), commit=revision(), heads=heads_sha, files=files, fresh=fresh_sha,
                           pairs=cfg['pairs'], cases=cases, test_read=True, scientific_acceptance=False))
    print('Forecasts', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='action', required=True)
    for f, paths, seal in [(fresh, 'work', 'history_sha'),
                           (retrospective, 'archive exchange high loss recal', 'fresh_sha')]:
        sub = tasks.add_parser(f.__name__)
        for arg in ['root', 'net', 'stable', 'axis', *paths.split()]:
            sub.add_argument(arg, type=Path)
        sub.add_argument('heads_sha')
        sub.add_argument(seal)
    args = vars(parser.parse_args())
    task = args.pop('action')
    (fresh if task == 'fresh' else retrospective)(**args)
