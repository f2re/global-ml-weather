"""Post-issuance HIGH72 check of the actual NetCDF probability field on fresh IGRA."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import netcdf_file

from global_weather.analysis.observation_operator import _horizontal, _vertical
from global_weather.grid import build_grid, latlon
from global_weather.high72_probability import predict
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.profile_physics import parse_policy
from scripts import season72_verify as wind
from scripts.alert_metrics import SEASONS, counts
from scripts.bal72_report import stats
from scripts.energy_issuance import stamp
from scripts.gs5_score import gate
from scripts.high72_calendar import PLAN
from scripts.high72_issue import METHODS
from scripts.high72_report import load_risk, verify_issuance
from scripts.high72_risk import evaluate
from scripts.high72_verify import PANEL_HASHES, VECTORS, risk_model
from scripts.issue_real_fields import LEADS, PRESSURE
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.net72_verify import measured
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_export import RISK


def _read_map(path, checksum, grid, issue, seal):
    key = stamp(issue, 'both')
    source = seal['cases'][key]['files']['new']
    coords = latlon(grid.xyz)
    axes = dict(lead_hours=LEADS, pressure=PRESSURE, latitude=coords[:, 0], longitude=coords[:, 1])
    attrs = dict(issue_time=issue.isoformat(), grid_sha256=grid.fingerprint, source_sha256=source,
                 risk_model_sha256=seal['risk_model'], probability_sha256=seal['probability'],
                 dynamics_sha256=seal['choice'], analysis_variant='new')
    with netcdf_file(verified(path, checksum), 'r', mmap=False) as f:
        var, mask = f.variables[RISK], f.variables[RISK+'_mask']
        if (any(getattr(f, k, None) != value.encode('ascii') for k, value in attrs.items())
                or any(not np.array_equal(f.variables[k][:], x) for k, x in axes.items())
                or var.dimensions != ('time', 'cell', 'pressure') or var.dimensions != mask.dimensions
                or var.shape != (len(LEADS), grid.n_cells, len(PRESSURE)) or var.units != b'1'
                or f.variables['pressure'].units != b'Pa' or f.variables['lead_hours'].units != b'h'
                or var.alert_probability_threshold != seal['threshold']
                or f.alert_probability_threshold != seal['threshold']):
            raise ValueError('Different HIGH72 map, axes or alert threshold')
        p = np.array(var[:], dtype=np.float64)
        if (np.isinf(p).any() or np.any((p < 0) | (p > 1)) or np.isfinite(p[0]).any()
                or not np.array_equal(mask[:], np.isfinite(p))):
            raise ValueError('Invalid HIGH72 probability or support mask')
    return p


def _interpolate(grid, field, coords):
    """Scalar spherical IDW and log pressure. Both UTC brackets must be supported."""
    @lru_cache(maxsize=4096)
    def horizontal(lat, lon):
        return _horizontal(grid, float(lat), float(lon))

    @lru_cache(maxsize=4096)
    def vertical(pa):
        return _vertical(PRESSURE, float(pa))

    result = np.full(len(coords), np.nan)
    for i, (lat, lon, pa, hours) in enumerate(coords):
        if not 3 <= hours <= 72 or vertical(pa) is None:
            continue
        cells, w = horizontal(lat, lon)
        levels, v = vertical(pa)
        right = int(np.searchsorted(LEADS, hours))
        left = right if LEADS[right] == hours else right - 1
        frames = []
        for j in range(left, right + 1):
            donors = field[j, cells[:, None], levels]
            valid = np.isfinite(donors).all(axis=1)
            if not valid.any():
                break
            frames.append(float(np.average(donors[valid] @ v, weights=w[valid])))
        else:
            alpha = (hours - LEADS[left]) / 3.
            result[i] = (1-alpha)*frames[0] + alpha*frames[-1]
    # All inputs were validated. Convex sums may exceed 1 by floating-point roundoff.
    return np.clip(result, 0., 1.)


def _paired(data, cycles, keep, model, expected, grid, field):
    if evaluate(data, cycles, keep, model) != expected:
        raise ValueError('Cannot reproduce primary HIGH72 probability scores')
    coords = data['coords'][keep]
    lat, _, pa, hours = coords.T
    u, v = data['new'][keep].T
    month = np.full(len(hours), cycles[0].month)
    vector = predict(model, dict(u=u, v=v, pa=pa, lat=lat, hours=hours, month=month))
    return dict(vector=vector, probability=_interpolate(grid, field, coords),
                truth=np.hypot(*data['obs'][keep].T) >= 30., base=np.hypot(*data['base'][keep].T) >= 30.,
                upper=data['z'][keep] > 25000., lead=3*np.ceil(hours/3), month=month)


def _summary(rows, threshold):
    """Use exactly the same supported observations for both probability orders."""
    all_rows = {k: np.concatenate([r[k] for r in rows.values()]) for k in next(iter(rows.values()))}
    supported = np.isfinite(all_rows['probability'])

    def group(mask):
        keep = mask & supported
        lost = mask & ~supported
        y = all_rows['truth'][keep]
        base = counts(y, all_rows['base'][keep])
        base['brier'] = (base['false'] + base['misses']) / len(y) if len(y) else None

        def score(p):
            result = counts(y, p >= threshold)
            return dict(**result, brier=float(np.mean((p-y)**2)) if len(y) else None,
                        gate=gate(base, result))

        a, b = all_rows['probability'][keep], all_rows['vector'][keep]
        mapped, vector = score(a), score(b)
        return dict(wind_n=int(mask.sum()), map_lost=int(lost.sum()),
                    events_lost=int(all_rows['truth'][lost].sum()), n=len(y), events=int(y.sum()),
                    base=base, map=mapped, vector=vector,
                    alert_disagreements=int(np.count_nonzero((a >= threshold) != (b >= threshold))),
                    mean_absolute_difference=float(np.mean(np.abs(a-b))) if len(y) else None,
                    brier_map_minus_vector=mapped['brier']-vector['brier'] if len(y) else None)

    def panel(mask):
        upper = mask & all_rows['upper']
        leads = {str(h): all_rows['lead'] == h for h in LEADS[1:]}
        return dict(total=group(mask), upper=group(upper),
                    by_lead={h: group(mask & m) for h, m in leads.items()},
                    upper_by_lead={h: group(upper & m) for h, m in leads.items()})

    index = np.repeat(list(rows), [len(r['truth']) for r in rows.values()])
    return dict(**panel(np.ones_like(supported)), by_issue={k: group(index == k) for k in rows},
                seasons={k: panel(np.isin(all_rows['month'], months)) for k, months in SEASONS.items()})


def support_proof(primary, report, issue):
    """GFS values are not a classifier input. Prove the common mask independently.

    If neither run has *any* unavailable GFS values left after domain and
    terrain exclusions, membership follows from the byte-identical coordinates,
    observations, height, underground flags and all non-GFS forecast arrays.
    Retain both GFS vector digests and compare the actual scored GFS statistics.
    """
    left, right = (item['sources'][issue] for item in (primary, report))
    hashes = left['arrays_sha256']
    required = {'coords', 'obs', 'underground', 'z', 'gfs', *METHODS}
    if (set(hashes) != required or set(right['arrays_sha256']) != required
            or any(item['excluded_observations']['gfs_missing'] != 0 for item in (primary, report))
            or any(left[k] != right[k] for k in ('manifest_sha256', 'grid'))
            or any(hashes[k] != right['arrays_sha256'][k] for k in required-{'gfs'})):
        raise ValueError('Cannot prove identical NetCDF evaluation support')
    a, b = (item['by_issue'][issue] for item in (primary, report))
    if any(a[k] != b[k] for k in a.keys()-{'gfs'}):
        raise ValueError('Changed wind or event results on map support')
    delta = {k: b['gfs'][k]-x for k, x in a['gfs'].items() if x != b['gfs'][k]}
    return dict(primary_gfs=hashes['gfs'], replay_gfs=right['arrays_sha256']['gfs'],
                gfs_statistic_changes=delta, exact_vector_replay=left == right,
                gfs_missing=0, common_n=a['n'])


def run(root, train, issued, netcdf, *, support_only=False):
    out = root/('map_support.json' if support_only else 'map_check.json')
    if out.exists() or out.is_symlink():
        raise FileExistsError('Existing HIGH72 map comparison')
    dates, seal, _ = verify_issuance(root, issued)
    model = risk_model(root, seal)
    grid = build_grid(4)
    index = pinned(root/'netcdf/index.json', netcdf)
    folder = root/'fresh/wind'
    receipt = sha256(folder/'summary.json')
    meta = stats(root/'fresh', 'wind', issued, seal, plan=PLAN)
    primary = pinned(folder/'wind.json', meta['files']['wind.json'])
    _, expected, files = load_risk(folder, receipt, seal, primary)
    holds = pinned(root/'fresh/holdout/recovered.json', PANEL_HASHES['fresh'])
    gfs = pinned(root/'gfs/index.json', VECTORS)
    config = read_json(wind.POLICY_PLAN)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', config)['physical_policy'])
    if (seal['grid'] != grid.fingerprint or index['issued'] != issued
            or set(index['files']) != {k+'.nc' for k in seal['cases']}
            or meta['holdout'] != PANEL_HASHES['fresh'] or holds['plan'] != seal['plan']
            or meta['gfs'] != VECTORS or set(gfs) != set(seal['cases']) or meta['policy'] != config
            or set(expected) != {t.isoformat() for t in dates}):
        raise ValueError('Different map or verification cohort')

    rows, proof = {}, {}
    reports = {k: ProfileMetrics(PRESSURE) for k in ('profiles', 'profiles_all_levels',
                                                     *('profiles_'+s for s in SEASONS))}
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        wind._stage(root/'fresh/holdout', holds, dates, work)
        for t in dates:
            key, issue = stamp(t, 'both'), t.isoformat()
            name = key+'.nc'
            field = _read_map(local_path(root/'netcdf', name), index['files'][name], grid, t, seal)
            fields = wind._fields(root/'issued'/key, seal['cases'][key], grid, METHODS)
            reference = local_path(root/'gfs', gfs[key]['path']), gfs[key]['sha256']

            def risk(data, cycles, keep, *, current=issue, probability=field):
                if current in rows or cycles[0].isoformat() != current:
                    raise ValueError('Duplicate or mismatched HIGH72 map issue')
                rows[current] = _paired(data, cycles, keep, model, expected[current], grid, probability)

            report, coverage = wind._one(t, work/key, grid, fields, policy, holds, reports, reference,
                                         target_filter=measured, risk=risk)
            if support_only:
                proof[issue] = support_proof(primary, report, issue)
            if ((not support_only and report['sources'][issue] != primary['sources'][issue]) or issue not in rows
                    or coverage['wind_common'] != meta['coverage'][key]['wind_common']):
                expected_hashes = primary['sources'][issue]['arrays_sha256']
                actual_hashes = report['sources'][issue]['arrays_sha256']
                changed = [k for k in expected_hashes if actual_hashes[k] != expected_hashes[k]]
                print('Mismatch', issue, changed, coverage['wind_common'], meta['coverage'][key]['wind_common'],
                      issue in rows, report['sources'][issue], flush=True)
                raise ValueError('Different IGRA, physical forecast or GFS sample')
            del fields, field, risk
            print(key, coverage['wind_common'], wind._memory(), flush=True)
    verified(folder/'summary.json', receipt)
    verified(root/'netcdf/index.json', netcdf)
    verified(root/'issued/issued.json', issued)
    atomic_json(out, dict(**_summary(rows, seal['threshold']), panel='fresh', issued=issued, netcdf=netcdf,
                          threshold=seal['threshold'], model_sha256=seal['risk_model'], primary_summary=receipt,
                          primary_risk=files['risk.json'], primary_by_issue=files['risk_by_issue.json'],
                          holdout=meta['holdout'], gfs=VECTORS, policy=config, primary_reproduced=not support_only,
                          support_only=support_only, support_proof=proof,
                          map_variable=RISK, event='speed >=30 m/s', base_method='FLOW72 speed >=30 m/s',
                          vector_method='Classifier after ENU wind interpolation',
                          map_method='NetCDF probabilities, spherical IDW, log pressure, linear time',
                          lead_basis=primary['lead_basis'], prospective=False, scientific_acceptance=False))
    print('MapCheck', sha256(out), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'train'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('issued')
    parser.add_argument('netcdf')
    parser.add_argument('--support-only', action='store_true',
                        help='Separate mask-only diagnostic. Does not certify bitwise GFS replay.')
    run(**vars(parser.parse_args()))
