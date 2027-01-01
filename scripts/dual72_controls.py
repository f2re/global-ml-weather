"""Replay frozen core and compare all controls on identical IGRA vectors."""
from argparse import ArgumentParser
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, sha256
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.strata_extremes import prepare_pairs
from scripts.alert_metrics import counts
from scripts.anomaly_train import load
from scripts.dual72_gfs import verify
from scripts.dual72_history import windows
from scripts.dual72_issue import read_panel
from scripts.dual72_score import actions
from scripts.flow72_validate import guarded_rows, revision
from scripts.guard72_features import forecast
from scripts.guard72_score import write_csv
from scripts.guard72_zero import memory
from scripts.layer72_controls import CLIMATE, reference, sample
from scripts.rank72_data import setup
from scripts.rank72_score import slices


def report(x, winds, common):
    """The two heads change issued warnings only. RMSE refers to wind fields."""
    if common.dtype != bool or common.shape != x['event'].shape or not common.any():
        raise ValueError('No common support')
    if any(not np.isfinite(v[common]).all() for v in winds.values()):
        raise ValueError('Nonfinite common support')
    alarms = {k: np.hypot(*v.T) >= 30. for k, v in winds.items()}
    if not np.array_equal(alarms['base'], x['base']):
        raise ValueError('Control differs from issued wind')
    alarms['dual'] = x['alerts']['dual']
    rows = []
    for axis, label, ids in slices(x):
        ix = np.arange(len(common))[ids]
        take = ix[common[ix]]
        y = x['event'][take]
        for name, flags in alarms.items():
            errors = {}
            for i, component in enumerate(('u', 'v')):
                delta = winds[name][take, i]-x['truth'][take, i] if name in winds else []
                for k, stat in [('rmse', lambda d: np.sqrt(np.mean(d*d))),
                                ('bias', np.mean), ('mae', lambda d: np.mean(np.abs(d)))]:
                    errors[k+'_'+component] = float(stat(delta)) if len(delta) else None
            rows.append(dict(axis=axis, label=label, model=name, n=len(take), events=int(y.sum()),
                             issues=len(np.unique(x['issue'][take])), **counts(y, flags[take]), **errors))
    return rows


def baseline(grid, core, climate, a, targets, device, record, uv):
    t = utc(a['issue'])
    _, wind, digest = forecast(grid, core, a, device)
    if digest != record['uv']:
        raise ValueError('Different replay field')
    rows = guarded_rows(targets)
    ix = prepare_pairs(rows, t).indices.numpy()
    pred, ok = sample(grid, wind, core.terrain, t, rows)
    ix = ix[ok[ix].all(axis=1)]
    if (hash_bytes(np.ascontiguousarray(ix, dtype='<i8')).hexdigest() != record['support_sha256']
            or not np.array_equal(pred[ix], uv)):
        raise ValueError('Changed verification pairs')
    result = {}
    for key, field in [('persistence', wind[:1].expand_as(wind)), ('noaa', reference(climate, t, device))]:
        alt, valid = sample(grid, field, core.terrain, t, rows)
        good = valid[ix].all(axis=1)
        if not np.isfinite(alt[ix][good]).all():
            raise ValueError('Invalid baseline vector')
        result[key] = np.where(good[:, None], alt[ix].astype(float), np.nan)
    return result


@torch.no_grad()
def compare(root, work, stable, net, climate_dir, history, weights, policy, issued):
    out = root/'controls'
    out.mkdir()
    lock, _ = read_panel(root, policy, weights, history, 'validation')
    seal, panel = read_panel(root, issued, weights, history, 'test', policy)
    x = actions(panel, lock['cuts'])
    data = work/'history'
    releases = windows(data, history, 'test')
    _, _, grid, _, device, choice, cores = setup(stable, net)
    climate = SeasonalClimatology(climate_dir, grid)
    if climate.fingerprint != CLIMATE or choice['selected']['aux']['sha256'] != seal['auxiliary']:
        raise ValueError('Changed NOAA or core')
    wind = np.column_stack((x['u'], x['v']))
    winds = dict(base=wind, noaa=np.full_like(wind, np.nan), persistence=np.full_like(wind, np.nan))
    for i, w in enumerate(releases):
        rec = seal['cases'][w['issue']]
        a = load(local_path(data/'samples', w['file']), rec['analysis'])
        targets = load(local_path(data/'labels', w['file']), rec['labels'])
        ix = x['issue'] == i
        if utc(a['issue']) != utc(w['issue']) or not ix.any():
            raise ValueError('Different issue')
        values = baseline(grid, cores['aux'], climate, a, targets, device, rec, wind[ix])
        for name, v in values.items():
            winds[name][ix] = v
        print(w['issue'], int(ix.sum()), flush=True)
        memory(device)
    climate.verify_sources()
    masks = {}
    common = np.isfinite(winds['noaa']).all(1) & np.isfinite(winds['persistence']).all(1)
    for key, expected in (('climate', 72), ('gfs', 4)):
        if key == 'gfs':
            winds['gfs'], meta = verify(work/'gfs', x)
            common &= np.isfinite(winds['gfs']).all(1)
        issues = len(np.unique(x['issue'][common]))
        if issues != expected:
            raise ValueError('Incomplete reference coverage')
        path = out/(key+'.csv')
        write_csv(path, report(x, winds, common))
        masks[key] = dict(n=int(common.sum()), issues=issues, events=int(x['event'][common].sum()),
                          support=hash_bytes(common.tobytes()).hexdigest(), table=sha256(path))
    dest = out/'summary.json'
    atomic_json(dest, dict(issued=issued, climate=CLIMATE, commit=revision(), masks=masks, gfs=meta,
                           units='m s-1', bias='forecast - observation', scientific_acceptance=False,
                           **memory(device)))
    print('Controls', sha256(dest))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'stable', 'net', 'climate_dir'):
        parser.add_argument(key, type=Path)
    for key in ('history', 'weights', 'policy', 'issued'):
        parser.add_argument(key)
    compare(**vars(parser.parse_args()))
