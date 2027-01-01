"""Check HIGH72 physical scores, probability calibration and disjoint station panels."""
from argparse import ArgumentParser
from math import fsum, isclose, log
from pathlib import Path

from global_weather.pipeline.io import atomic_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.exchange72_audit import coverage_sites
from scripts.gs5_score import gate
from scripts.high72_report import AXES, HIGH, LABELS, load_risk, risk_summary, verify_issuance
from scripts.high72_verify import PANEL_HASHES
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_audit import LEADS, audit, check_alerts

# global_weather.high72_probability.metrics clips forecasts only for log loss.
MAX_LOG_LOSS = -log(min(1.e-12, 1.-(1.-1.e-12)))


def check_seasons(data, entry):
    """Recompute seasonal decisions using rational comparisons against 1/20."""
    for key in SEASONS:
        rows = data['seasons'][key]['by_lead']
        if set(rows) != set(LEADS):
            raise ValueError('Missing seasonal lead')
        alerts = {k: [] for k in ('pass', 'fail', 'undefined')}
        for h in LEADS:
            alerts[check_alerts(rows[h], models=(*HIGH.methods, 'gfs'))].append(int(h))
        losses = {h: {k: r[k]['hits'] for k in ('base', 'new')} for h, r in rows.items()
                  if r['base']['hits'] > r['new']['hits']}
        if dict(alerts=alerts, lost_hits=losses) != entry['seasonal_alerts'][key]:
            raise ValueError('Changed seasonal warning counts or decisions')


def check_row(row):
    n, bins = row['n'], row['reliability']
    if type(n) is not int or n < 0 or len(bins) != 10:
        raise ValueError('Invalid probability support')
    check_alerts(dict(row, vs={'base': row['gate']}), models=('base', 'new'))
    base = row['base']
    if (row['gate'] != gate(base, row['new'])
            or row['base_brier'] != ((base['false']+base['misses'])/n if n else None)):
        raise ValueError('Incorrect probability decision or control Brier score')
    count = events = 0
    error = 0.
    for j, b in enumerate(bins):
        size, p, observed = b['count'], b['predicted'], b['observed']
        if (type(size) is not int or size < 0 or b['lower'] != j/10 or b['upper'] != (j+1)/10
                or (not size and (p is not None or observed is not None))):
            raise ValueError('Invalid calibration bin')
        if size:
            if (p is None or observed is None or not 0 <= observed <= 1
                    or not b['lower']-1e-12 <= p <= b['upper']+1e-12
                    or not isclose(size*observed, round(size*observed), rel_tol=0., abs_tol=1e-8)):
                raise ValueError('Invalid calibration frequency')
            count += size
            events += round(size*observed)
            error += size*abs(p-observed)
    if count != n or events != row['events']:
        raise ValueError('Invalid calibration counts')
    if not n:
        if any(row[k] is not None for k in ('brier', 'logloss', 'ece')):
            raise ValueError('Nonempty score without pairs')
    elif (any(row[k] is None for k in ('brier', 'logloss', 'ece'))
          or not 0 <= row['brier'] <= 1 or not 0 <= row['logloss'] <= MAX_LOG_LOSS + 1.e-12
          or not isclose(row['ece'], error/n, abs_tol=1e-12)):
        raise ValueError('Invalid probability score or calibration error')


def check_partition(rows, total):
    """Weight scores by pairs. Calibration error is nonadditive, so compare bin masses."""
    n = total['n']
    if (any(total[k] != sum(r[k] for r in rows) for k in ('n', 'events'))
            or any(total[m][k] != sum(r[m][k] for r in rows)
                   for m in ('base', 'new') for k in ('hits', 'false'))):
        raise ValueError('Inconsistent probability alert counts')
    for key in ('brier', 'logloss'):
        mass = fsum(r[key]*r['n'] for r in rows if r['n'])
        if n and not isclose(mass/n, total[key], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Inconsistent probability '+key)
    for j, b in enumerate(total['reliability']):
        bins = [r['reliability'][j] for r in rows]
        if b['count'] != sum(x['count'] for x in bins):
            raise ValueError('Inconsistent calibration bin size')
        for key in ('observed', 'predicted'):
            mass = fsum(x[key]*x['count'] for x in bins if x['count'])
            if b['count'] and not isclose(mass/b['count'], b[key], abs_tol=1e-12):
                raise ValueError('Inconsistent calibration bin mass')


def _cells(row, key):
    """Include correct negatives so each cell above 25 km must be a subset."""
    m = row[key]
    return m['hits'], m['false'], m['misses'], row['n']-row['events']-m['false']


def check_risk(data, issues, files, entry):
    seasons = list(data['seasons'].values())
    for block in [*issues.values(), *seasons, data]:
        for name, axis in AXES:
            rows = block[axis]
            if set(rows) != set(LEADS):
                raise ValueError('Missing probability lead')
            check_row(block[name])
            for row in rows.values():
                check_row(row)
            check_partition(list(rows.values()), block[name])
        for all_rows, upper in [(block['total'], block['upper']),
                                *((block['by_lead'][h], block['upper_by_lead'][h]) for h in LEADS)]:
            for key in ('base', 'new'):
                if any(a < b for a, b in zip(_cells(all_rows, key), _cells(upper, key), strict=True)):
                    raise ValueError('Invalid upper wind subset')
    for name, axis in AXES:
        check_partition([s[name] for s in seasons], data[name])
        for h in LEADS:
            check_partition([s[axis][h] for s in seasons], data[axis][h])
    if entry != risk_summary(data, files):
        raise ValueError('Changed probability decision')
    return dict(n=data['total']['n'], alerts=entry['alerts'], lost_hits=entry['lost_hits'],
                sha256=entry['sha256'], by_issue_sha256=entry['by_issue_sha256'])


def run(root, issued):
    out = root/'audit.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    dates, seal, _ = verify_issuance(root, issued)
    seen = {site for case in seal['cases'].values() for site in case['input_sites']}
    panels = {}
    for panel in LABELS:
        dest = root/panel
        summary = audit(dest, issued, seal, dates, PANEL_HASHES[panel], spec=HIGH, season_check=check_seasons)
        sites = coverage_sites(dest, summary['decision'])
        if seen & sites:
            raise ValueError('Overlapping observed station identities')
        summary['stations'] = len(sites)
        seen.update(sites)
        report = pinned(dest/'report/decision.json', summary['decision'])
        for folder, entry in [('wind', report), ('wind_timed', report['timed'])]:
            receipt = report['receipts']['verification'][folder]
            files = pinned(dest/folder/'summary.json', receipt)['files']
            wind = pinned(dest/folder/'wind.json', files['wind.json'])
            risk = load_risk(dest/folder, receipt, seal, wind)
            summary[folder]['risk'] = check_risk(*risk, entry['risk'])
        panels[panel] = summary
    atomic_json(out, dict(issued=issued, plan=seal['plan'], panels=panels, scientific_acceptance=False,
                          energy_sha256=seal['energy'], risk_model=seal['risk_model'], threshold=seal['threshold'],
                          posthoc=True, selection_changed=False))
    print('Audit', sha256(out))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
