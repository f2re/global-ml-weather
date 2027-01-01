"""Evaluate the preregistered STRATA72 model without selecting on the test set."""
from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.bal72_report import stats
from scripts.energy_issuance import stamp
from scripts.flow72_report import STAGES, differences, gates, plot
from scripts.net72_audit import check_time_filter
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_calendar import PLAN, schedule
from scripts.strata72_issue import METHODS
from scripts.strata72_plots import selected_epochs
from scripts.strata72_verify import FRESH, SCALARS, VECTORS

LABELS = {'main': 'основная группа', 'external': 'внешняя группа', 'fresh': 'новая группа'}
CONTRASTS = (
    ('height', 'base'), ('moving', 'base'), ('joint', 'height'), ('joint', 'moving'), ('joint', 'base'),
    ('standard', 'joint'), ('new', 'standard'), ('new', 'joint'), ('new', 'base'),
    ('new', 'persistence'), ('new', 'noaa'), ('new', 'gfs'),
)


@dataclass(frozen=True)
class Comparison:
    """Bind each evaluation and its arithmetic audit to the same experiment."""
    plan: Path
    methods: tuple[str, ...]
    contrasts: tuple[tuple[str, str], ...]
    vectors: str
    scalars: str
    epoch_check: Callable[[dict, dict], dict]


STRATA = Comparison(PLAN, METHODS, CONTRASTS, VECTORS, SCALARS, selected_epochs)


def paired(dates, wind, scalar, *, spec=STRATA):
    return differences(dates, wind, scalar, methods=spec.methods, contrasts=spec.contrasts)


def check_sources(wind, scalar, timed, digest, *, spec=STRATA):
    if (wind['gfs'] != spec.vectors or wind['thermo'] != spec.scalars or wind['holdout'] != digest
            or any(wind[k] != scalar[k] or wind[k] != timed[k]
                   for k in ('gfs', 'thermo', 'policy', 'holdout', 'bytes'))):
        raise ValueError('Mismatched verification inputs')
    check_time_filter(wind['coverage'], timed['coverage'])
    for key, row in wind['coverage'].items():
        other = scalar['coverage'][key]
        if any(row[k] != other[k] for k in ('sites', 'measured_ps', 'unique', 'admitted', 'launches')):
            raise ValueError('Different sounding population')
    if (not {'thermo.json', 'thermo.csv', *(f'thermo_{s}.json' for s in SEASONS)} <= scalar['files'].keys()
            or any(not {'wind.json', 'wind.csv'} <= x['files'].keys() for x in (wind, timed))):
        raise ValueError('Missing score receipts')


def wind_summary(data, source, dates):
    if (set(data['by_issue']) != {t.isoformat() for t in dates}
            or data['csv_sha256'] != source['files']['wind.csv']):
        raise ValueError('Unverified wind scores')
    for t in dates:
        row = data['by_issue'][t.isoformat()]
        case = source['coverage'][stamp(t, 'both')]
        if (row['n'], row['observed']) != (case['wind_common'], case['wind_observed']):
            raise ValueError('Unmatched sounding coverage')
    leads = {h: {k: row[k] for k in ('n', 'events', 'base', 'standard', 'new', 'vs')}
             for h, row in data['by_lead'].items()}
    return dict(wind=data['total'], upper=data['upper'], decisions=gates(data), by_lead=leads)


def seasonal(dates, wind, scalar, seasons):
    out = {}
    for key, months in SEASONS.items():
        issues = [t for t in dates if t.month in months]
        rows = wind['seasons'][key]
        fields = seasons[key]['total']
        if (sum(wind['by_issue'][t.isoformat()]['n'] for t in issues) != rows['total']['n']
                or any(sum(scalar['coverage'][stamp(t, 'both')]['total'][k]['n'] for t in issues) != v['n']
                       for k, v in fields.items())):
            raise ValueError('Unmatched seasonal pairs')
        out[key] = dict(issues=[t.isoformat() for t in issues], wind=rows['total'], upper=rows['upper'],
                        thermo=fields)
    return out


def issuance(root, issued, cfg, dates, gaps, *, spec=STRATA):
    seal = pinned(root/'issued/issued.json', issued)
    epochs = spec.epoch_check(pinned(root/'fit/selected.json', seal['choice']), cfg)
    if (seal['test_read'] is not False or seal['plan'] != sha256(spec.plan) or seal['best'] != 'new'
            or seal['cache'] != cfg['cache'] or seal['control'] != cfg['flow_choice']
            or seal['choice'] != seal['selection'] or tuple(cfg['variants']) != spec.methods
            or set(seal['cases']) != {stamp(t, 'both') for t in dates}
            or any(set(case['files']) != set(spec.methods) for case in seal['cases'].values())
            or read_json(root/'calendar.json') != dict(plan=seal['plan'], gaps=gaps)
            or [t for t in dates if t.month in SEASONS['SON']] != dates[6:]):
        raise ValueError('Unexpected model or verification dates')
    return seal, epochs


def evaluate(root, issued, panel, digest, dates, seal, epochs, *, spec=STRATA):
    dest = root/panel
    a, b, timed = [stats(dest, f, issued, seal, plan=spec.plan) for f in STAGES]
    check_sources(a, b, timed, digest, spec=spec)
    wind = read_json(dest/'wind/wind.json')
    known = read_json(dest/'wind_timed/wind.json')
    thermo = read_json(dest/'scalars/thermo.json')['total']
    seasons = {s: read_json(dest/'scalars'/('thermo_'+s+'.json')) for s in SEASONS}
    season = seasonal(dates, wind, b, seasons)
    for key, row in thermo.items():
        if sum(s['thermo'][key]['n'] for s in season.values()) != row['n']:
            raise ValueError('Inconsistent thermodynamic coverage')
    info = {k: {f: r[f] for f in ('sites', 'launches', 'unique', 'wind_common')} for k, r in a['coverage'].items()}
    refs = dict(issued=issued, plan=seal['plan'], choice=seal['choice'], holdout=digest,
                verification={s: sha256(dest/s/'summary.json') for s in STAGES})
    result = dict(receipts=refs, panel=panel, best=seal['best'], selected_epochs=epochs,
                  coverage=info, launches=sum(r['launches'] for r in info.values()),
                  sites=sorted({s for r in info.values() for s in r['sites']}),
                  **wind_summary(wind, a, dates), thermo=thermo, timed=wind_summary(known, timed, dates),
                  seasons=season, son=season['SON'], paired=paired(dates, wind, b, spec=spec),
                  paired_exposed=paired(dates[:6], wind, b, spec=spec),
                  paired_son=paired(dates[6:], wind, b, spec=spec),
                  interval='Whole UTC issues. Paired 2000 draws, seed 461. Descriptive only.',
                  excluded_wind=wind['excluded_observations'], prospective=False, scientific_acceptance=False)
    return result, wind, known, seasons


def run(root, issued, panel):
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    seal, epochs = issuance(root, issued, cfg, dates, gaps)
    digest = {'main': cfg['panel'], 'external': cfg['external'], 'fresh': FRESH}[panel]
    result, wind, _, seasons = evaluate(root, issued, panel, digest, dates, seal, epochs)
    out = root/panel/'report'
    out.mkdir()
    plot(out, wind, seasons, LABELS[panel], labels=('STRATA72', 'FLOW72'),
         footer='Выпуски 2026 года по сезонам UTC — 2, 2, 2 и 3. Осенью охвачены октябрь и ноябрь.')
    atomic_json(out/'decision.json', result)
    print(panel, sha256(out/'decision.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(LABELS))
    run(**vars(parser.parse_args()))
