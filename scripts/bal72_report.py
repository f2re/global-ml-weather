"""BAL72 research decision. Distinguish failed metrics, missing evidence and sample size."""
from argparse import ArgumentParser
import json
from pathlib import Path

from global_weather.pipeline.io import atomic_json, sha256
from scripts.bal72 import PLAN, rank, read_json, pinned
from scripts.alert_metrics import SEASONS
from scripts.gs5_score import gate
from scripts.season72_report import plot


def _better(row, name, metric):
    a, b = row['new']['rmse_'+metric], row[name]['rmse_'+metric]
    return None if not row['n'] or a is None or b is None else a < b


def acceptance(wind):
    if (set(wind['seasons']) != set(SEASONS) or set(wind['by_lead']) != {str(i) for i in range(3,73,3)}
            or sum(s['total']['n'] for s in wind['seasons'].values()) != wind['total']['n']
            or sum(r['n'] for r in wind['by_lead'].values()) != wind['total']['n']
            or sum(r['n'] for r in wind['by_height_m'].values()) != wind['total']['n']
            or wind['upper'] != wind['by_height_m']['gt25']):
        raise ValueError('Incomplete or inconsistent wind verification')
    comparisons = {key: {ref: {k: _better(s['total'], ref, k) for k in ('u', 'v')}
                         for ref in ('base', 'noaa', 'gfs')} for key, s in wind['seasons'].items()}
    skill = all(v is True for s in comparisons.values() for ref in s.values() for v in ref.values())
    leads = {k: [] for k in ('pass', 'fail', 'undefined')}
    for h in range(3, 73, 3):
        row = wind['by_lead'][str(h)]
        check = gate(row['base'], row['new'])
        if check != row['vs']['base']:
            raise ValueError('Inconsistent event decision')
        leads[check['status']].append(h)
    upper = wind['upper']
    upper_ok = upper['new']['rmse_v'] <= upper['base']['rmse_v'] if upper['n'] else None
    issues = {k: s['total']['issues'] for k, s in wind['seasons'].items()}
    return dict(seasonal_superiority=comparisons, all_seasons=skill, upper_v_no_regression=upper_ok,
                alerts=leads, all_leads=len(leads['pass']) == 24, issues=issues,
                sufficient_episodes=False if min(issues.values()) < 30 else None,
                P1='unverified', prospective=False, scientific_acceptance=False)


def stats(root, folder, issued, manifest, *, plan=PLAN):
    meta = read_json(root/folder/'summary.json')
    if (meta['issued'] != issued or meta['plan'] != sha256(plan)
            or meta['choice'] != manifest['choice'] or set(meta['coverage']) != set(manifest['cases'])):
        raise ValueError('Different issuance')
    for name, digest in meta['files'].items():
        if Path(name).name != name or sha256(root/folder/name) != digest:
            raise ValueError('Changed verification file')
    return meta


def run(root):
    issued = sha256(root/'issued/issued.json')
    manifest = read_json(root/'issued/issued.json')
    choice = pinned(root/'validation/choice.json', manifest['choice'])
    validation = pinned(root/'validation/profiles.json', choice['profiles'])
    best, ranking = rank(validation, read_json(PLAN))
    if (ranking != choice['ranking'] or best != manifest['best'] or best != choice['best']
            or choice['test_read'] is not False or manifest['test_read'] is not False):
        raise ValueError('Not the validation winner')
    a, b = [stats(root, folder, issued, manifest) for folder in ('wind', 'scalars')]
    if any(a[k] != b[k] for k in ['gfs','thermo','policy','holdout','bytes']):
        raise ValueError('Nonidentical archives or policies')
    for key in a['coverage']:
        for k in ['unique', 'sites', 'launches', 'admitted']:
            if a['coverage'][key][k] != b['coverage'][key][k]:
                raise ValueError('Different soundings')
    wind = read_json(root/'wind/wind.json')
    thermo = read_json(root/'scalars/thermo.json')
    seasons = {k: read_json(root/'scalars'/('thermo_'+k+'.json')) for k in SEASONS}
    for k, total in thermo['total'].items():
        if sum(t['total'][k]['n'] for t in seasons.values()) != total['n']:
            raise ValueError('Inconsistent thermodynamic coverage')
    decisions = acceptance(wind)
    cases = manifest['cases']
    data = dict(issued=issued, choice=manifest['choice'], selected=best, decisions=decisions,
                coverage={k:{name:x[name] for name in ['sites', 'launches', 'unique', 'wind_common']}
                          for k, x in a['coverage'].items()},
                sites=sorted({s for c in a['coverage'].values() for s in c['sites']}),
                launches=sum(c['launches'] for c in a['coverage'].values()),
                condition=dict(wind_peak=max(c['stats']['new']['wind_peak'] for c in cases.values()),
                               max_abs_omega=max(c['stats']['new']['max_abs_omega'] for c in cases.values()),
                               hydrostatic_rms_max=max(c['stats']['new']['hydrostatic']['rms_m2_s2']
                                                       for c in cases.values())),
                wind=wind['total'], upper=wind['upper'], thermo=thermo['total'],
                bootstrap_95=wind['bootstrap_95'], excluded_observations=wind['excluded_observations'],
                validation=dict(total=validation['total'], upper=validation['by_height_m']['gt25']['v']),
                references={k:a[k] for k in ['policy','holdout','gfs','thermo','bytes']})
    out = root/'report'
    out.mkdir(exist_ok=False)
    atomic_json(out/'decision.json', data)
    plot(out, wind, seasons, labels=('Выбор BAL72', 'Контроль SEASON72'))
    print(best, json.dumps(decisions), sha256(out/'decision.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
