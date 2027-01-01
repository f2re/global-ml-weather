"""Issue CPU probability maps on archived STABLE72 and replay on all RECAL72 pairs."""
from argparse import ArgumentParser
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import torch

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256, write_arrays
from scripts.cross72_audit import MONTHS, controls, read_pairs
from scripts.cross72_pairs import times
from scripts.cross72_rollback import COUNTS
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.guard72_fit import ARMS
from scripts.guard72_plan import PLAN
from scripts.guard72_zero import memory
from scripts.high72_map_check import _interpolate
from scripts.loss72_export import probabilities
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_audit import check_map
from scripts.recal72_issue import PLAN as RECAL, SEALS, STABLE
from scripts.recal72_metrics import validate
from scripts.recal72_pairs import matched
from scripts.season72_verify import _fields
from scripts.stable72_issue import risk_receipt

CPU = torch.device('cpu')


def frozen(root, heads_sha):
    heads = pinned(root/'heads.json', heads_sha)
    if (heads['test_read'] is not False or heads['plan'] != sha256(PLAN)
            or set(heads['models']) != set(ARMS) or heads['primary'] != 'expanded_guard'
            or any(type(m['threshold']) not in (int, float) or not 0 <= m['threshold'] <= 1
                   for m in heads['models'].values())):
        raise ValueError('Unfrozen GUARD72 models, thresholds or primary')
    return heads


def calendar(mesh, sources, cfg, prior):
    """Cross-check the three original issuances against the RECAL72 references."""
    cases = {}
    for cohort, count in COUNTS.items():
        dates = times(cohort)
        ref = sha256(PLAN.parent/SEALS[cohort]/'issued/issued.json')
        source = pinned(sources[cohort]/'issued/issued.json', ref)
        keys = {stamp(t, 'both') for t in dates}
        if (len(dates) != count or len(keys) != count or keys != set(source['cases'])
                or source['grid'] != mesh.fingerprint or source['test_read'] is not False
                or source['choice'] != cfg['choice']):
            raise ValueError('Changed STABLE72 calendar, mesh or checkpoint')
        arm = 'new' if cohort == 'high' else 'stable'
        for t in dates:
            key = stamp(t, 'both')
            original = source['cases'][key]
            row = prior['cases'][key]
            wind = original['files'][arm]
            if (key in cases or t.year != 2026 or row['cohort'] != cohort or row['reference'] != wind
                    or row['initial'] != source['initial'] or row['input_sites'] != original['input_sites']):
                raise ValueError('Changed initial conditions, issue or wind reference')
            cases[key] = dict(issue=len(cases), cohort=cohort, utc=t.isoformat(),
                              source=ref, arm=arm, wind=wind, pairs=f'{cohort}/{t:%Y%m%dT%H}.npz')
    if len(cases) != 22 or set(cases) != set(prior['cases']):
        raise ValueError('Incomplete RECAL72 calendar')
    return cases


def issue(mesh, folder, case, t, models):
    arm = case['arm']
    field = _fields(folder, {'files': {arm: case['wind']}}, mesh, (arm,))[arm]
    coords = latlon(mesh.xyz)
    support = np.isfinite(field[..., 2:4]).all(-1)
    support[0] = False
    maps, hashes = {}, {}
    for name in ARMS:
        p = probabilities(field, coords, t, models[name])
        if (not np.array_equal(np.isfinite(p), support) or np.isinf(p).any()
                or np.any((p < 0) | (p > 1))):
            raise ValueError('Invalid GUARD72 probability map or coverage')
        hashes[name] = hash_bytes(np.ascontiguousarray(p, dtype='<f8')).hexdigest()
        maps[name] = p
    memory(CPU)
    return maps, hashes, field


def collocate(mesh, case, t, maps, batch, pairs):
    """Align the original IGRA, FLOW and STABLE vectors before scalar sampling."""
    coords = batch['coords']
    n = len(pairs['u'])
    if (coords.shape != (n, 4) or set(maps) != set(ARMS)
            or not np.array_equal(coords[:, 0], pairs['lat'])
            or not np.array_equal(coords[:, 2]/100., pairs['pressure'])
            or not np.array_equal(3*np.ceil(coords[:, 3]/3), pairs['lead'])
            or any(not np.array_equal(batch[k], np.column_stack((pairs[u], pairs[v])))
                   for k, u, v in [('obs', 'u', 'v'), ('stable', 'stable_u', 'stable_v'),
                                   ('base', 'flow_u', 'flow_v')])):
        raise ValueError('Changed RECAL72 pairs, coordinates or controls')
    result = dict(cohort=np.full(n, case['cohort']), season=np.full(n, MONTHS[t.month-1]),
                  issue=np.full(n, case['issue'], dtype=int), lead=pairs['lead'].astype(int),
                  event=np.hypot(pairs['u'], pairs['v']) >= 30.,
                  tie_event=np.round(np.hypot(pairs['u'], pairs['v']), 10) >= 30.,
                  base=np.hypot(pairs['flow_u'], pairs['flow_v']) >= 30., stable=pairs['stable'])
    for name, p in maps.items():
        values = _interpolate(mesh, p, coords)
        if (values.shape != (n,) or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1))):
            raise ValueError('Lost paired probability support')
        result[name] = values
    return result


def verify(root, recal, sources, loss, mesh, receipt, heads_sha, baseline):
    seal = pinned(root/'issued.json', receipt)
    heads = frozen(root, heads_sha)
    if (seal['test_read'] is not False or seal['plan'] != sha256(PLAN) or seal['heads'] != heads_sha
            or seal['grid'] != mesh.fingerprint or seal['commit'] != revision()):
        raise ValueError('Changed GUARD72 issuance')
    index = pinned(recal/'pairs/index.json', seal['pairs'])
    cases = seal['cases']
    if (index['plan'] != sha256(RECAL) or index['issued'] != seal['recal']
            or set(index['checks']) != set(cases)
            or set(index['files']) != {c['pairs'] for c in cases.values()}):
        raise ValueError('Changed RECAL72 verification set')
    folders = dict(sources, high=loss/'paired')
    panels = {c: controls(folder, c) for c, folder in folders.items()}
    rows = []
    for key, case in cases.items():
        cohort, t, path = case['cohort'], utc(case['utc']), case['pairs']
        folder = sources[cohort]/'issued'/key
        maps, hashes, field = issue(mesh, folder, case, t, heads['models'])
        if hashes != case['maps']:
            raise ValueError('GUARD72 map replay mismatch')
        x = validate(read_pairs(recal, path, index['files'][path]), gfs=cohort != 'late')
        if len(x['u']) != index['checks'][key]['n']:
            raise ValueError('Changed RECAL72 pair count')
        batch = matched(folders[cohort], panels[cohort], key, cohort)
        rows.append(collocate(mesh, case, t, maps, batch, x))
        # Independently reproduce the sealed STABLE probability via the same
        # scalar operator. Keep the original RECAL72 vector for the comparison.
        ref = probabilities(field, latlon(mesh.xyz), t, baseline)
        error = check_map(_interpolate(mesh, ref, batch['coords']), x['stable'], baseline['threshold'])
        print('Matched', key, len(x['u']), 'stable_max_abs', error, flush=True)
        memory(CPU)
    result = stack(rows)
    if not np.array_equal(np.unique(result['issue']), np.arange(22)):
        raise ValueError('Missing or duplicated release number')
    write_arrays(root/'retrospective.npz', **result)
    print('Retrospective', sha256(root/'retrospective.npz'), len(result['event']), memory(CPU), flush=True)


def run(root, recal, stable, net, grid, loss, heads_sha):
    for dest in (root/'issued.json', root/'retrospective.npz'):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
    heads = frozen(root, heads_sha)
    cfg = read_json(PLAN)
    mesh = build_grid(4)
    parent = pinned(STABLE, cfg['stable_plan'])
    meta = pinned(net/'cache/manifest.json', parent['cache'])
    baseline = risk_receipt(stable, cfg['probability'], cfg['choice'])['model']
    previous = sha256(RECAL.parent/'recal72/issued/issued.json')
    prior = pinned(recal/'issued/issued.json', previous)
    if (meta['grid'] != mesh.fingerprint or prior['grid'] != mesh.fingerprint
            or prior['plan'] != sha256(RECAL) or prior['test_read'] is not False
            or meta['test_read'] is not False):
        raise ValueError('Changed NET72 or RECAL72 lineage')
    sources = dict(exchange=grid, high=stable, late=grid/'late')
    cases = calendar(mesh, sources, cfg, prior)
    for key, case in cases.items():
        folder = sources[case['cohort']]/'issued'/key
        case['maps'] = issue(mesh, folder, case, utc(case['utc']), heads['models'])[1]
        print('Issued', key, case['maps'][heads['primary']], flush=True)
    # Only the hash of the already registered pair manifest is used here.
    # No panel or verification metadata is opened until all 88 maps are sealed.
    out = root/'issued.json'
    atomic_json(out, dict(commit=revision(), plan=sha256(PLAN), heads=heads_sha, primary=heads['primary'],
                          grid=mesh.fingerprint, cache=parent['cache'], choice=cfg['choice'],
                          probability=cfg['probability'], recal=previous, pairs=cfg['pairs'], cases=cases,
                          encoding='SHA256 C-order little-endian float64 [25, cell, 37] including NaNs',
                          retrospective=True, scientific_acceptance=False, test_read=False, device='cpu'))
    receipt = sha256(out)
    print('Issued GUARD72', receipt, flush=True)
    verify(root, recal, sources, loss, mesh, receipt, heads_sha, baseline)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'recal', 'stable', 'net', 'grid', 'loss'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('heads_sha')
    run(**vars(parser.parse_args()))
