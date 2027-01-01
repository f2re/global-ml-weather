"""Independent seasonal scorecard with descriptive release-block uncertainty."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import read_json, sha256, atomic_json
from scripts.alert_metrics import SEASONS
from scripts.bal72_report import acceptance, stats
from scripts.energy_issuance import stamp
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_issue import INITIAL
from scripts.net72_verify import VECTORS, SCALARS
from scripts.prepare_qc_retraining import pinned
from scripts.season72_report import plot

COMPARISONS = [('dense', 'base'), ('wide', 'dense'), ('wide', 'base'), ('new', 'wide'),
               ('core', 'base'), ('new', 'core'), ('new', 'base'), ('new', 'noaa'), ('new', 'gfs'),
               ('base', 'persistence'), ('dense', 'dense_fixed'), ('wide', 'wide_fixed'),
               ('new', 'wide_fixed'), ('new', 'cold')]
WIND = ('u', 'v', 'speed')
SCALAR = ('temperature', 'specific_humidity', 'height')


def compare(blocks, a, b):
    """Differences are always a minus b. Use total paired squared error, not mean RMSE."""
    usable = [x for x in blocks if x['n']]
    if not usable:
        return None
    n = np.array([r['n'] for r in usable])
    draw = np.random.default_rng(461).integers(0, len(n), size=(2000, len(n)))

    def calc(k):
        x = np.array([r['rmse'][k] for r in usable])
        if not np.isfinite(x).all():
            raise ValueError('Undefined RMSE on nonempty subset')
        sse = n*x**2
        return x, np.sqrt(sse.sum()/n.sum()), np.sqrt(sse[draw].sum(1)/n[draw].sum(1))

    x, ax, sx = calc(a)
    y, ay, sy = calc(b)
    return dict(n=int(n.sum()), releases=len(n), wins=int((x < y).sum()), delta=float(ax-ay),
                interval95=np.percentile(sx-sy, [2.5, 97.5]).tolist() if len(n) >= 2 else None)


def differences(dates, wind, scalar):
    out = {}
    for k in (*WIND, *SCALAR):
        blocks = []
        for t in dates:
            if k in WIND:
                r = wind['by_issue'][t.isoformat()]
                blocks.append(dict(n=r['n'], rmse={m: r[m]['rmse_'+k] for pair in COMPARISONS for m in pair}))
            else:
                blocks.append(scalar['coverage'][stamp(t, 'both')]['total'][k])
        for a, b in COMPARISONS:
            out.setdefault(a+'_minus_'+b, {})[k] = compare(blocks, a, b)
    return out


def training(meta):
    data = {}
    for name in ('train', 'validation'):
        rows = [x for x in meta['windows'] if x['split'] == name]
        counts = Counter()
        for r in rows:
            counts.update(r['ps_qc'])
        data[name] = dict(windows=len(rows), dates=[r['issue'] for r in rows],
                          inputs=sum(r['inputs'] for r in rows),
                          new_inputs=sum(r['additional_inputs'] for r in rows),
                          sites=len({s for r in rows for s in r['input_sites']}),
                          target_sites_before_q_mask=len({s for r in rows for s in r['target_sites']}),
                          targets=sum(r['targets'] for r in rows), station_values=sum(r['stations'] for r in rows),
                          ps_qc_before_sampling=dict(counts))
    return data


def run(root, issued, analysis, external=None):
    cfg = read_json(PLAN)
    dates = calendar(cfg)
    seal = pinned(root/'issued/issued.json', issued)
    selection = pinned(root/'fit/selected.json', seal['selection'])
    cache = pinned(root/'cache/manifest.json', seal['cache'])
    dest = root if external is None else root/'external'
    holdout = cfg['holdout_sha'] if external is None else external
    first = pinned(dest/'analysis/summary.json', analysis)
    if first['holdout'] != holdout:
        raise ValueError('Incorrect initial panel')
    if (seal['plan'] != sha256(PLAN) or seal['test_read'] is not False or seal['initial'] != INITIAL
            or first['issued'] != issued or first['csv_sha256'] != sha256(dest/'analysis/analysis.csv')
            or selection['identity']['manifest'] != seal['cache'] or selection['test_targets_read'] is not False
            or selection['identity']['plan'] != sha256(PLAN) or cache['test_read'] is not False):
        raise ValueError('Unmatched analysis, cache or selection')
    manifest = dict(**seal, choice=seal['selection'])
    a, b = [stats(dest, f, issued, manifest, plan=PLAN) for f in ('wind', 'scalars')]
    if (a['gfs'] != VECTORS or a['thermo'] != SCALARS or a['holdout'] != holdout
            or any(a[k] != b[k] for k in ('policy', 'holdout', 'gfs', 'thermo', 'bytes'))):
        raise ValueError('Unmatched verification data')
    for key, rec in a['coverage'].items():
        if any(rec[k] != b['coverage'][key][k] for k in ('measured_ps','unique','sites','launches','admitted')):
            raise ValueError('Different verification populations')
    wind = read_json(dest/'wind/wind.json')
    thermo = read_json(dest/'scalars/thermo.json')
    seasons = {s: read_json(dest/'scalars'/('thermo_'+s+'.json')) for s in SEASONS}
    for k, row in thermo['total'].items():
        if sum(s['total'][k]['n'] for s in seasons.values()) != row['n']:
            raise ValueError('Inconsistent seasonal total')
    decision = acceptance(wind)
    data = list(seal['cases'].values())
    limits = {k: max(r['stats']['new'][k] for r in data) for k in ('wind_peak', 'max_abs_omega')}
    limits['hydrostatic_rms_max'] = max(r['stats']['new']['hydrostatic']['rms_m2_s2'] for r in data)
    info = {k: {field:r[field] for field in ('measured_ps', 'sites', 'launches', 'unique', 'wind_common')}
            for k, r in a['coverage'].items()}
    network = {}
    for arm in ('base', 'dense', 'wide'):
        rows = [item['stats'][arm] for item in data]
        network[arm] = dict(distinct_sites=len({s for r in rows for s in r['sites']}),
                            sites=[len(r['sites']) for r in rows], inputs=[r['inputs'] for r in rows])
    checks = dict(issued=issued, analysis=analysis, plan=seal['plan'], cache=seal['cache'],
                  selection=seal['selection'], holdout=holdout, verification={k:sha256(dest/k/'summary.json')
                                                           for k in ('wind', 'scalars')})
    out = dest/'report'
    out.mkdir(exist_ok=False)
    plot(out, wind, seasons, labels=('NET72', 'SEASON72'))
    atomic_json(out/'decision.json', dict(receipts=checks, epoch=selection['selected']['expanded']['epoch'],
                network=network, training=training(cache), condition=limits, coverage=info,
                launches=sum(r['launches'] for r in info.values()), sites=sorted({s for r in info.values()
                                                                            for s in r['sites']}),
                decisions=decision, wind=wind['total'], upper=wind['upper'], thermo=thermo['total'],
                excluded_wind=wind['excluded_observations'], alerts_uncertainty=wind['bootstrap_95'],
                paired=differences(dates, wind, b), interval='Whole UTC issues. Paired 2000 draws, seed 461.',
                prospective=False, scientific_acceptance=False))
    print('Decision', decision, sha256(out/'decision.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    parser.add_argument('analysis')
    parser.add_argument('--external')
    run(**vars(parser.parse_args()))
