"""Check FLOW72 receipts and report paired, retrospective results on both panels."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.bal72_report import _better, acceptance, stats
from scripts.energy_issuance import stamp
from scripts.flow72_calendar import PLAN, schedule
from scripts.flow72_issue import METHODS, VARIANTS
from scripts.flow72_validate import read_choice
from scripts.flow72_verify import SCALARS, VECTORS
from scripts.net72_audit import check_time_filter
from scripts.net72_report import WIND, SCALAR, compare
from scripts.prepare_qc_retraining import pinned

CONTRASTS = ([(k, 'persistence') for k in VARIANTS]
             + [(k, 'fixed') for k in ('decay', 'tendency', 'transport', 'new')]
             + [('new', k) for k in ('base', 'noaa', 'gfs')])
STAGES = ('wind', 'scalars', 'wind_timed')


def gates(wind):
    decision = acceptance(wind)
    for season, values in decision['seasonal_superiority'].items():
        row = wind['seasons'][season]['total']
        values['persistence'] = {k: _better(row, 'persistence', k) for k in ('u', 'v')}
    decision['all_seasons'] = all(x is True for s in decision['seasonal_superiority'].values()
                                  for ref in s.values() for x in ref.values())
    upper = wind['upper']
    checks = {k: upper['new']['rmse_v'] <= upper[k]['rmse_v'] if upper['n'] else None
              for k in ('base', 'persistence')}
    decision.update(upper_v_by_control=checks,
                    upper_v_no_regression=all(checks.values()) if upper['n'] else None)
    return decision


def differences(dates, wind, scalar, *, methods=METHODS, contrasts=CONTRASTS):
    out = {}
    for k in (*WIND, *SCALAR):
        rows = []
        for t in dates:
            if k in WIND:
                r = wind['by_issue'][t.isoformat()]
                rows.append(dict(n=r['n'], rmse={m: r[m]['rmse_'+k] for m in (*methods, 'gfs')}))
            else:
                rows.append(scalar['coverage'][stamp(t, 'both')]['total'][k])
        for a, b in contrasts:
            out.setdefault(a+'_minus_'+b, {})[k] = compare(rows, a, b)
    return out


def plot(out, wind, seasons, panel, *, labels=('FLOW72', 'NET72'),
         footer='Выпуски 2026 года по сезонам UTC — 1, 3, 3 и 2. Осенью охвачен только октябрь.'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    series = [('new', labels[0], '#007568'), ('base', labels[1], '#dc7428'),
              ('persistence', 'Инерция', '#a85596'), ('noaa', 'NOAA 1991–2020', '#8996a4'),
              ('gfs', 'GFS', '#275cb2')]
    for ax, k, name in zip(axes.flat, ('u', 'v', 'temperature', 'height'),
                           ('U, м/с', 'V, м/с', 'Температура, К', 'Геопотенциальная высота, м'), strict=True):
        vector = k in ('u', 'v')
        groups = [wind['seasons'][s]['total'] if vector else seasons[s]['total'][k] for s in SEASONS]
        for i, (method, label, color) in enumerate(series):
            values = [g[method]['rmse_'+k] if vector else g['rmse'][method] for g in groups]
            ax.bar(np.arange(4)+.165*(i-2), np.array(values, dtype=float), .16, color=color, label=label)
        ax.set_xticks(range(4), [f"{s}\nn={g['n']}" for s, g in zip(SEASONS, groups, strict=True)], fontsize=9)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e1e5e7')
        ax.set_title(name, loc='left', fontsize=11)
    fig.suptitle(f'RMSE по данным IGRA, +3…+72 ч  ·  {panel}', x=.07, ha='left', fontsize=16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, frameon=False, loc='upper left',
               bbox_to_anchor=(.06, .94))
    fig.text(.07, .022, footer+' Для каждой величины n — число общих пар.', fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, bottom=.13, top=.82, hspace=.48)
    fig.savefig(out/'season.png', dpi=150)
    plt.close(fig)


def evaluate(dest, dates, seal, issued, panel, label):
    a, b, timed = [stats(dest, f, issued, seal, plan=PLAN) for f in STAGES]
    if (a['gfs'] != VECTORS or a['thermo'] != SCALARS or a['holdout'] != panel
            or any(a[k] != b[k] or a[k] != timed[k] for k in ('gfs', 'thermo', 'policy', 'holdout', 'bytes'))):
        raise ValueError('Unmatched verification inputs')
    check_time_filter(a['coverage'], timed['coverage'])
    for key, r in a['coverage'].items():
        if any(r[k] != b['coverage'][key][k] for k in ('sites', 'measured_ps', 'unique', 'admitted', 'launches')):
            raise ValueError('Different sounding population')
    wind = read_json(dest/'wind/wind.json')
    known = read_json(dest/'wind_timed/wind.json')
    for data in (wind, known):
        if set(data['by_issue']) != {t.isoformat() for t in dates}:
            raise ValueError('Missing forecast cycle')
    thermo = read_json(dest/'scalars/thermo.json')
    seasons = {s: read_json(dest/'scalars'/('thermo_'+s+'.json')) for s in SEASONS}
    for k, r in thermo['total'].items():
        if sum(s['total'][k]['n'] for s in seasons.values()) != r['n']:
            raise ValueError('Seasonal totals do not reconcile')
    info = {k: {f: r[f] for f in ('sites', 'launches', 'unique', 'wind_common')} for k, r in a['coverage'].items()}
    out = dest/'report'
    out.mkdir()
    plot(out, wind, seasons, label)
    refs = dict(issued=issued, plan=seal['plan'], choice=seal['choice'], holdout=panel,
                verification={s: sha256(dest/s/'summary.json') for s in STAGES})
    atomic_json(out/'decision.json', dict(receipts=refs, best=seal['best'], decisions=gates(wind),
                coverage=info, launches=sum(r['launches'] for r in info.values()),
                sites=sorted({s for r in info.values() for s in r['sites']}),
                wind=wind['total'], upper=wind['upper'], thermo=thermo['total'],
                timed=dict(wind=known['total'], upper=known['upper'], decisions=gates(known)),
                october=dict(wind=wind['seasons']['SON']['total'], upper=wind['seasons']['SON']['upper'],
                             thermo=seasons['SON']['total']),
                paired=differences(dates, wind, b), interval='Whole UTC issues. Paired 2000 draws, seed 461.',
                excluded_wind=wind['excluded_observations'], prospective=False, scientific_acceptance=False))
    print(label, sha256(out/'decision.json'), flush=True)


def run(root, issued):
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    seal = pinned(root/'issued/issued.json', issued)
    choice = read_choice(root, seal['choice'], cfg)
    if (seal['test_read'] is not False or seal['plan'] != sha256(PLAN) or seal['best'] != choice['best']
            or seal['cache'] != cfg['cache'] or seal['selection'] != cfg['selection']
            or set(seal['cases']) != {stamp(t, 'both') for t in dates}
            or {t.month for t in dates if t.month in SEASONS['SON']} != {10}):
        raise ValueError('Invalid selection or calendar')
    evaluate(root, dates, seal, issued, cfg['panel'], 'основная группа')
    evaluate(root/'external', dates, seal, issued, cfg['external'], 'внешняя группа')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
