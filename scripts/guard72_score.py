"""Paired wind-warning verification. Neither retune thresholds nor drop undefined leads."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather import high72_probability as ref
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.cross72_audit import MONTHS
from scripts.cross72_rollback import COUNTS
from scripts.flow72_validate import revision
from scripts.grid72_fit import evaluate, inputs
from scripts.gs5_score import gate
from scripts.guard72_fit import ARMS, PRIMARY, historical
from scripts.guard72_issue import frozen
from scripts.guard72_loss import LEADS
from scripts.guard72_plan import PLAN
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def eligibility(y, control):
    if not len(y):
        return 'no_pairs'
    if not y.any():
        return 'no_events'
    if not control.any():
        return 'no_control_alerts'
    if 20*int((control & ~y).sum()) < int(control.sum()):
        return 'control_far_below_5pp'
    return 'eligible'


def interval(y, base, new, issue):
    """Paired bootstrap over whole releases. Intervals describe these dates only."""
    ids, ix = np.unique(issue, return_inverse=True)
    if len(ids) < 2:
        return {}
    picks = np.random.default_rng(461).integers(len(ids), size=(2000, len(ids)))

    def total(mask):
        return np.bincount(ix[mask], minlength=len(ids))[picks].sum(1)
    events, a, b = total(y), total(base), total(new)
    ha, hb = total(y & base), total(y & new)
    ok = (events > 0) & (a > 0) & (b > 0)
    if not ok.any():
        return {}
    gain = 100*(hb[ok]/b[ok]-ha[ok]/a[ok])
    change = 100*(hb[ok]-ha[ok])/events[ok]
    return dict(valid=int(ok.sum()), far_gain_pp=np.percentile(gain, [2.5, 97.5]).tolist(),
                pod_change_pp=np.percentile(change, [2.5, 97.5]).tolist())


def evaluate_slice(data, sel, cuts, cohort, axis, label):
    y, base, issue = (data[k][sel] for k in ('event', 'base', 'issue'))
    control = counts(y, base)
    meta = dict(cohort=cohort, axis=axis, label=label, n=len(y), events=int(y.sum()),
                issues=len(np.unique(issue)), eligibility=eligibility(y, base))
    records = []
    for name in ('base', 'stable', *ARMS):
        p = None if name == 'base' else data[name][sel]
        metrics = dict(brier=None, logloss=None, ece=None)
        if p is not None:
            result = ref.metrics(y, p)
            metrics = {k: result[k] for k in metrics}
        for policy in (('validation', 'fixed') if name in ARMS else ('reference',)):
            cut = .5 if policy == 'fixed' else cuts.get(name)
            forecast = base if p is None else p >= cut
            row = counts(y, forecast)
            lost = int((base & y & ~forecast).sum())
            gained = int((forecast & y & ~base).sum())
            records.append(dict(**meta, model=name, policy=policy, threshold=cut,
                                **row, **metrics, lost=lost, gained=gained, **gate(control, row)))
    return records


def panel(data, cuts, name):
    if (data['event'].dtype != bool or data['base'].dtype != bool
            or any(x.shape != data['event'].shape for x in data.values())
            or not np.isin(data['lead'], LEADS).all() or not np.isin(data['season'], MONTHS).all()):
        raise ValueError('Invalid or unpaired vectors')
    rows = evaluate_slice(data, slice(None), cuts, name, 'total', 'all')
    for field, values in [('lead', LEADS), ('season', sorted(set(data['season'])))]:
        for value in values:
            rows.extend(evaluate_slice(data, data[field] == value, cuts, name, field, str(value)))
    primary = [r for r in rows if r['axis'] == 'lead' and r['model'] == PRIMARY and r['policy'] == 'validation']
    if len(primary) != 24 or sum(r['n'] for r in primary) != len(data['event']):
        raise ValueError('Incomplete lead coverage')
    tests = dict(passed=lambda r: r['status'] == 'pass',
                 eligible=lambda r: r['eligibility'] == 'eligible',
                 undefined=lambda r: r['status'] == 'undefined',
                 lost_hits=lambda r: r['lost'] > r['gained'],
                 far_gain_5pp=lambda r: r['reduction'] is not None and r['reduction'] >= 5.)
    stats = {k: [int(r['label']) for r in primary if test(r)] for k, test in tests.items()}
    proposed, base, y = data[PRIMARY] >= cuts[PRIMARY], data['base'], data['event']
    rounded = data['tie_event']
    tie_gate = [h for h in LEADS if gate(counts(rounded[data['lead'] == h], base[data['lead'] == h]),
                                         counts(rounded[data['lead'] == h], proposed[data['lead'] == h])
                                         )['status'] == 'pass']
    summary = dict(**stats, control='aux' if name in ('reserve', 'short') else 'FLOW72',
                   tie_changes=int((rounded != y).sum()), tie_passed=tie_gate,
                   bootstrap=interval(y, base, proposed, data['issue']), success=len(stats['passed']) == 24)
    print(name, 'passed', stats['passed'], 'lost hits', stats['lost_hits'], flush=True)
    return rows, summary


def sampled(x, models, validation):
    _, y, base, groups, issue = ref._split(x)
    return dict(lead=groups['lead'], issue=issue, event=y, season=np.array(MONTHS)[x['month'].astype(int)-1],
                tie_event=np.round(np.hypot(*x['truth'].T), 10) >= 30.,
                base=base if validation else np.hypot(x['u'], x['v']) >= 30.,
                **{k: evaluate(model, x) for k, model in models.items()})


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(root, work, grid, heads_sha, reserve_sha, issued_sha, pairs_sha, zero_sha, short_sha=None):
    cfg = read_json(PLAN)
    heads = frozen(root, heads_sha)
    issued = pinned(root/'issued.json', issued_sha)
    zero = pinned(root/'zero.json', zero_sha)
    if (issued['heads'] != heads_sha or issued['plan'] != sha256(PLAN) or issued['test_read'] is not False
            or zero['plan'] != sha256(PLAN) or zero['pairs'] != cfg['pairs'] or issued['pairs'] != cfg['pairs']):
        raise ValueError('Mismatched evaluation set')
    stable = pinned(PLAN.parent/'stable72/probability.json', cfg['probability'])['model']
    models = dict(stable=stable, **heads['models'])
    cuts = {k: m['threshold'] for k, m in models.items()}
    pairs = read_arrays(verified(root/'retrospective.npz', pairs_sha), limit=256*1024**2)
    dates = {row['issue']: row['cohort'] for row in issued['cases'].values()}
    if (len(dates) != 22 or set(dates) != set(pairs['issue'])
            or any(np.any(pairs['cohort'][pairs['issue'] == i] != c) for i, c in dates.items())):
        raise ValueError('Incomplete test dates')
    snapshots = inputs(grid, cfg['grid_inputs'])
    validation = sampled(snapshots['validation'], models, True)
    extra, x = historical(root, work, 'reserve', reserve_sha, heads_sha)
    if extra['history'] != heads['history'] or extra['auxiliary'] != heads['auxiliary']:
        raise ValueError('Wrong historical core')
    panels = dict(validation=validation, reserve=sampled(x, models, False))
    if short_sha:
        extra, x = historical(root, work/'short', 'short', short_sha, heads_sha)
        if extra['history'] == heads['history'] or extra['auxiliary'] != heads['auxiliary']:
            raise ValueError('Expected separate short-lead calendar with the same core')
        panels['short'] = sampled(x, models, False)
        if np.any(x['exact3'] & (x['hours'] != 3)):
            raise ValueError('Shifted measurement time')
    for c, n in COUNTS.items():
        batch = panels[c] = {k: v[pairs['cohort'] == c] for k, v in pairs.items()}
        if len(np.unique(batch['issue'])) != n:
            raise ValueError('Incomplete retrospective cohort')
    panels['pooled'] = pairs
    rows, decision = [], {}
    for c, data in panels.items():
        output, decision[c] = panel(data, cuts, c)
        rows.extend(output)
        if c == 'short':
            rows.extend(evaluate_slice(data, x['exact3'], cuts, c, 'level_time', '3'))
    for row in rows:
        if row['cohort'] not in (*COUNTS, 'pooled') or row['axis'] == 'season' or row['model'] != 'base':
            continue
        parent = 'all' if row['cohort'] == 'pooled' else row['cohort']
        control, = (r for r in zero['summaries'] if r['cohort'] == parent and r['slice'] == 'all'
                    and str(r['lead']) == row['label'])
        if (any(control[k] != row[k] for k in ('n', 'events'))
                or any(control['flow'][k] != row[k] for k in ('hits', 'false'))):
            raise ValueError('Changed test labels or FLOW72 decisions')
    folder = root/('tables' if short_sha else 'initial')
    folder.mkdir()
    write_csv(folder/'metrics.csv', rows)
    write_csv(folder/'summary.csv', [r for r in rows if r['axis'] == 'total'])
    atomic_json(folder/'decision.json', dict(commit=revision(), plan=sha256(PLAN), heads=heads_sha,
                                             reserve=reserve_sha, short=short_sha, zero=zero_sha,
                                             issued=issued_sha, retrospective=pairs_sha, primary=PRIMARY,
                                             groups=decision, scientific_acceptance=False,
                                             target_met=all(decision[k]['success'] for k in COUNTS)))
    print('Decision', sha256(folder/'decision.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'work', 'grid'):
        parser.add_argument(arg, type=Path)
    for arg in ('heads_sha', 'reserve_sha', 'issued_sha', 'pairs_sha', 'zero_sha'):
        parser.add_argument(arg)
    parser.add_argument('--short-sha')
    run(**vars(parser.parse_args()))
