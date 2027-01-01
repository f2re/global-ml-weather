"""Evaluate the fixed EXCHANGE72 forecast on one sealed IGRA panel."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_issue import METHODS
from scripts.exchange72_train import selected_epochs
from scripts.exchange72_verify import PANEL_HASHES, SCALARS, VECTORS
from scripts.flow72_report import plot
from scripts.gs5_score import gate
from scripts.strata72_report import Comparison, evaluate, issuance

LABELS = {'main': 'основная группа', 'external': 'внешняя группа',
          'previous': 'группа STRATA72', 'fresh': 'новая группа EXCHANGE72'}
CONTRASTS = (
    ('flux', 'base'), ('wind', 'flux'), ('thermal', 'base'),
    ('standard', 'wind'), ('standard', 'thermal'), ('new', 'standard'),
    ('new', 'base'), ('new', 'persistence'), ('new', 'noaa'), ('new', 'gfs'),
)
EXCHANGE = Comparison(PLAN, METHODS, CONTRASTS, VECTORS, SCALARS, selected_epochs)


def verify_panels(cfg):
    """Never alias the previous STRATA72 panel to the newly reserved one."""
    if (set(PANEL_HASHES) != set(LABELS) or len(set(PANEL_HASHES.values())) != len(LABELS)
            or PANEL_HASHES['main'] != cfg['panel'] or PANEL_HASHES['external'] != cfg['external']
            or PANEL_HASHES['previous'] != cfg['strata_holdout']):
        raise ValueError('Unexpected EXCHANGE72 panel registry')


def seasonal_alerts(data):
    """A seasonal loss of hits can disappear when several seasons are pooled."""
    hours = range(3, 73, 3)
    out = {}
    for key in SEASONS:
        rows = data['seasons'][key]['by_lead']
        if set(rows) != set(map(str, hours)):
            raise ValueError('Incomplete seasonal lead coverage')
        alerts = {name: [] for name in ('pass', 'fail', 'undefined')}
        losses = {}
        for h in hours:
            row = rows[str(h)]
            base, new = row['base'], row['new']
            result = gate(base, new)
            if row['vs']['base'] != result:
                raise ValueError('Incorrect seasonal FAR or recall decision')
            alerts[result['status']].append(h)
            if new['hits'] < base['hits']:
                losses[str(h)] = dict(base=base['hits'], new=new['hits'])
        out[key] = dict(alerts=alerts, lost_hits=losses)
    return out


def run(root, issued, panel):
    cfg = read_json(PLAN)
    verify_panels(cfg)
    dates, gaps = schedule(cfg)
    seal, epochs = issuance(root, issued, cfg, dates, gaps, spec=EXCHANGE)
    if seal['energy'] != sha256(root/'issued/energy.json'):
        raise ValueError('Changed energy diagnostics')
    report, wind, timed, seasons = evaluate(root, issued, panel, PANEL_HASHES[panel],
                                           dates, seal, epochs, spec=EXCHANGE)
    report['seasonal_alerts'] = seasonal_alerts(wind)
    report['timed']['seasonal_alerts'] = seasonal_alerts(timed)
    out = root/panel/'report'
    out.mkdir()
    plot(out, wind, seasons, LABELS[panel], labels=('EXCHANGE72', 'FLOW72'),
         footer='По два выпуска 2026 года на сезон в 00 и 12 UTC. Только осенние выпуски отделены от прежних более чем на 84 ч.')
    atomic_json(out/'decision.json', report)
    print(panel, sha256(out/'decision.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(LABELS))
    run(**vars(parser.parse_args()))
