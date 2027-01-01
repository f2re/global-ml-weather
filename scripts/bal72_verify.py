"""Independent, offline BAL72 scoring after the validation decision and issue receipt."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from global_weather.grid import build_grid
from global_weather.pipeline.io import atomic_json, read_json, sha256, local_path
from global_weather.profile_physics import parse_policy
from scripts import season72_thermo as thermo
from scripts import season72_verify as wind
from scripts.alert_metrics import SEASONS
from scripts.bal72 import METHODS, PLAN, PREVIOUS, calendar, rank
from scripts.energy_issuance import PRESSURE, stamp
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def check_receipts(root, cfg, seal, grid, holds, gfs, scalar):
    choice = pinned(root/'validation/choice.json', seal['choice'])
    summary = pinned(root/'validation/profiles.json', choice['profiles'])
    best, ranking = rank(summary, cfg)
    if (seal['test_read'] is not False or choice['test_read'] is not False
            or seal['identity'] != choice['identity'] or seal['selection'] != cfg['selection']
            or seal['plan'] != sha256(PLAN) or seal['identity']['plan'] != seal['plan']
            or seal['grid'] != grid.fingerprint or seal['identity']['checkpoint'] != cfg['checkpoint']
            or seal['best'] != best or choice['best'] != best or choice['ranking'] != ranking):
        raise ValueError('Unsealed or altered selection')
    keys = {stamp(t, 'both') for t in calendar(cfg)}
    sites = set(read_json(PREVIOUS)['holdout'])
    if (holds['plan'] != sha256(PREVIOUS) or set(holds['sources']) | set(holds['absent']) != sites
            or set(holds['sources']) & set(holds['absent'])
            or set(gfs) != keys or set(scalar) != keys or set(seal['cases']) != keys):
        raise ValueError('Changed cohort or cycles')
    for case in seal['cases'].values():
        if (set(case['files']) != set(METHODS) or sites.intersection(case['input_sites'])
                or any(sites.intersection(v.get('sites', [])) for v in case['stats'].values())):
            raise ValueError('Missing forecast or held-out input')


def audit_gfs(root, gfs, scalar, dates):
    """Require every scalar and vector frame to refer to the same NOAA object."""
    sizes = {'gfs': 0, 'thermo': 0}
    for t in dates:
        key = stamp(t, 'both')
        a, x = thermo._inventory(root/'gfs', gfs[key], t)
        b, y = thermo._inventory(root/'thermo', scalar[key], t)
        for h in range(3, 73, 3):
            paths = thermo._pair(b, y[h], a, x[h], t, h)
            for kind, file, row in zip(('thermo', 'gfs'), paths, (y[h], x[h]), strict=True):
                if file.stat().st_size != row['bytes'] or not row['bytes']:
                    raise ValueError('Inconsistent GFS file')
                sizes[kind] += row['bytes']
    return sizes


def verify(root, old, train, issued, vectors, scalars, field):
    cfg = read_json(PLAN)
    dates = calendar(cfg)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    holds = pinned(old/'holdout/index.json', cfg['holdout_sha'])
    gfs = pinned(root/'gfs/index.json', vectors)
    scalar = pinned(root/'thermo/index.json', scalars)
    check_receipts(root, cfg, seal, grid, holds, gfs, scalar)
    score_fields(root, old, train, issued, vectors, scalars, field, cfg, grid, dates, seal, holds, gfs,
                 scalar, METHODS, seal['choice'])


def score_fields(root, old, train, issued, vectors, scalars, field, cfg, grid, dates, seal, holds, gfs,
                 scalar, methods, choice, *, target_filter=None, output_root=None, timed=False, risk_model=None,
                 diagnostic_model=None, map_check=None):
    import eccodes as ec
    risk = None
    if diagnostic_model is not None and risk_model is None:
        raise ValueError('Missing primary model')
    if risk_model is not None:
        from scripts import high72_risk
        from scripts.season72_score import HIGH_METHODS, STABLE_METHODS

        expected = HIGH_METHODS if diagnostic_model is None else STABLE_METHODS
        if field != 'wind' or tuple(methods) != expected:
            raise ValueError('Probability scoring requires the full wind comparison')
        gathered, diagnostic = {}, {}

        def risk(data, cycles, keep):
            row = high72_risk.evaluate(data, cycles, keep, risk_model)
            if row['issue'] in gathered:
                raise ValueError('Duplicate probability issue')
            gathered[row['issue']] = row
            if map_check is not None:
                map_check[0](data, cycles, keep, row)
            if diagnostic_model is not None:
                diagnostic[row['issue']] = high72_risk.evaluate(data, cycles, keep, diagnostic_model)

    sizes = audit_gfs(root, gfs, scalar, dates)
    print('GFS', len(dates), 'cycles x 24 leads', sizes, flush=True)
    config = read_json(wind.POLICY_PLAN)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', config)['physical_policy'])
    out = (output_root or root)/('wind_timed' if timed else field)
    out.mkdir(exist_ok=False)
    sections = (['profiles', 'profiles_all_levels', *('profiles_'+s for s in SEASONS)]
                if field == 'wind' else ['all', *SEASONS])
    reports = {k: ProfileMetrics(PRESSURE) for k in sections}
    blocks, coverage = {}, {}
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        wind._stage(old/'holdout', holds, dates, work)
        if field == 'scalars':
            ec.codes_grib_multi_support_on()
        try:
            for t in dates:
                key = stamp(t, 'both')
                if field == 'wind':
                    fields = wind._fields(root/'issued'/key, seal['cases'][key], grid, methods)
                    reference = local_path(root/'gfs', gfs[key]['path']), gfs[key]['sha256']
                    blocks[t], coverage[key] = wind._one(t, work/key, grid, fields, policy, holds, reports, reference,
                                                        target_filter=target_filter, risk=risk)
                    del fields
                else:
                    coverage[key] = thermo._score(ec, root, key, t, work/key, grid, seal, policy,
                                                  holds, gfs[key], scalar[key], reports, methods, target_filter=target_filter)
                print(key, coverage[key]['launches'], coverage[key]['unique'], wind._memory(), flush=True)
        finally:
            if field == 'scalars':
                ec.codes_grib_multi_support_off()
    if field == 'wind':
        wind._join(out, blocks, methods)
        if risk_model is not None:
            if set(gathered) != {t.isoformat() for t in dates}:
                raise ValueError('Missing probability issue')
            atomic_json(out/'risk_by_issue.json', gathered)
            atomic_json(out/'risk.json', high72_risk.pool(gathered))
            if map_check is not None:
                atomic_json(out/'map.json', map_check[1]())
                print('Map', sha256(out/'map.json'), flush=True)
            if diagnostic_model is not None:
                atomic_json(out/'diagnostic_by_issue.json', diagnostic)
                atomic_json(out/'diagnostic.json', high72_risk.pool(diagnostic))
        for k, report in reports.items():
            atomic_json(out/(k+'.json'), report.summary())
    else:
        thermo._save(out, reports, methods)
    verified(root/'issued/issued.json', issued)
    files = {p.name: sha256(p) for p in sorted(out.iterdir())}
    atomic_json(out/'summary.json', dict(issued=issued, choice=choice, plan=seal['plan'],
                policy=config, holdout=cfg['holdout_sha'], gfs=vectors, thermo=scalars, bytes=sizes,
                coverage=coverage, files=files, scientific_acceptance=False, prospective=False))
    print('Verified', sha256(out/'summary.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'old', 'train'):
        parser.add_argument(k, type=Path)
    for k in ('issued', 'vectors', 'scalars'):
        parser.add_argument(k)
    parser.add_argument('field', choices=('wind', 'scalars'))
    verify(**vars(parser.parse_args()))
