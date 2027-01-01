"""Evaluate a predeclared HIGH72 panel, keeping physical and probability alerts separate."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.exchange72_report import seasonal_alerts
from scripts.flow72_report import plot
from scripts.high72_calendar import PLAN, schedule
from scripts.high72_issue import METHODS
from scripts.high72_risk import pool
from scripts.high72_train import selected_epochs
from scripts.high72_verify import PANEL_HASHES, SCALARS, VECTORS, risk_model
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_report import Comparison, evaluate, issuance

LABELS = {'main': 'основная группа', 'external': 'внешняя группа', 'previous': 'группа STRATA72',
          'exchange': 'группа EXCHANGE72', 'fresh': 'новая группа HIGH72'}
CONTRASTS = (
    ('full', 'base'), ('upper', 'base'), ('upper', 'full'), ('wide', 'upper'),
    ('standard', 'wide'), ('new', 'standard'), ('new', 'wide'), ('new', 'base'),
    ('new', 'persistence'), ('new', 'noaa'), ('new', 'gfs'),
)
HIGH = Comparison(PLAN, METHODS, CONTRASTS, VECTORS, SCALARS, selected_epochs)
AXES = (('total', 'by_lead'), ('upper', 'upper_by_lead'))


def verify_panels(cfg):
    names = dict(main='panel', external='external', previous='strata_holdout', exchange='exchange_holdout')
    if (set(PANEL_HASHES) != set(LABELS) or len(set(PANEL_HASHES.values())) != len(LABELS)
            or any(PANEL_HASHES[k] != cfg[v] for k, v in names.items())):
        raise ValueError('Unexpected HIGH72 panel registry')


def verify_issuance(root, issued):
    cfg = read_json(PLAN)
    verify_panels(cfg)
    dates, gaps = schedule(cfg)
    seal, epochs = issuance(root, issued, cfg, dates, gaps, spec=HIGH)
    if seal['energy'] != sha256(root/'issued/energy.json'):
        raise ValueError('Changed energy diagnostics')
    risk_model(root, seal)
    return dates, seal, epochs


def _common(row, physical):
    if (row['n'] != physical['n'] or row['events'] != physical['events']
            or any(row['base'][k] != physical['base'][k] for k in ('alerts', 'hits', 'false', 'misses', 'pod', 'far'))):
        raise ValueError('Different physical and probability wind samples or control')


def load_risk(folder, receipt, seal, wind):
    files = pinned(folder/'summary.json', receipt)['files']
    if not {'risk.json', 'risk_by_issue.json'} <= files.keys():
        raise ValueError('Missing probability receipts')
    data = pinned(folder/'risk.json', files['risk.json'])
    issues = pinned(folder/'risk_by_issue.json', files['risk_by_issue.json'])
    if (data['model_sha256'] != seal['risk_model'] or data['threshold'] != seal['threshold']
            or set(issues) != set(wind['by_issue']) or data != pool(issues)):
        raise ValueError('Different probability model, threshold, issues or pooled scores')
    for key, row in issues.items():
        _common(row['total'], wind['by_issue'][key])
    for key in (None, *SEASONS):
        risk = data if key is None else data['seasons'][key]
        physical = wind if key is None else wind['seasons'][key]
        for total, axis in AXES:
            _common(risk[total], physical[total])
            # The physical scorer stores upper-by-lead rows only for all seasons combined.
            if key is not None and axis == 'upper_by_lead' and axis not in physical:
                continue
            if risk[axis].keys() != physical[axis].keys():
                raise ValueError('Different physical and probability leads')
            for h, row in risk[axis].items():
                _common(row, physical[axis][h])
    return data, issues, files


def risk_summary(data, files):
    """Keep the ten-bin diagnostics for totals. Lead bins remain in the signed source."""
    def group(rows):
        result = dict(passes=rows['passes'])
        for total, axis in AXES:
            result[total] = rows[total]
            result[axis] = {h: {k: v for k, v in row.items() if k != 'reliability'}
                            for h, row in rows[axis].items()}
            alerts = {s: [] for s in ('pass', 'fail', 'undefined')}
            losses = {}
            for h in sorted(rows[axis], key=int):
                row = rows[axis][h]
                alerts[row['gate']['status']].append(int(h))
                if row['new']['hits'] < row['base']['hits']:
                    losses[h] = {m: row[m]['hits'] for m in ('base', 'new')}
            prefix = '' if total == 'total' else 'upper_'
            result[prefix+'alerts'] = alerts
            result[prefix+'lost_hits'] = losses
        return result

    return dict(**group(data), seasons={k: group(data['seasons'][k]) for k in SEASONS},
                sha256=files['risk.json'], by_issue_sha256=files['risk_by_issue.json'],
                issues=data['issues'], model_sha256=data['model_sha256'], threshold=data['threshold'],
                scientific_acceptance=False)


def run(root, issued, panel):
    dates, seal, epochs = verify_issuance(root, issued)
    report, wind, timed, seasons = evaluate(root, issued, panel, PANEL_HASHES[panel],
                                           dates, seal, epochs, spec=HIGH)
    for folder, physical, entry in [('wind', wind, report), ('wind_timed', timed, report['timed'])]:
        receipt = report['receipts']['verification'][folder]
        data, _, files = load_risk(root/panel/folder, receipt, seal, physical)
        entry['seasonal_alerts'] = seasonal_alerts(physical)
        entry['risk'] = risk_summary(data, files)
    out = root/panel/'report'
    out.mkdir()
    plot(out, wind, seasons, LABELS[panel], labels=('HIGH72', 'FLOW72'),
         footer='По два выпуска 2026 года на сезон в 06 и 18 UTC. Только осенние выпуски отделены от прежних более чем на 84 ч.')
    atomic_json(out/'decision.json', report)
    print(panel, sha256(out/'decision.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(LABELS))
    run(**vars(parser.parse_args()))
