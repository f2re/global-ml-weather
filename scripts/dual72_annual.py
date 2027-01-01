"""Supplementary monthly GFS comparison. Keep the original four-cycle gate separate."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.seasonal_climatology import SeasonalClimatology
from scripts.anomaly_train import load
from scripts.dual72_controls import CLIMATE, baseline, hash_bytes, report
from scripts.dual72_extend import ANNUAL, remaining
from scripts.dual72_gfs import _cycles, verify, verify_cycles
from scripts.dual72_history import windows
from scripts.dual72_issue import read_panel
from scripts.dual72_score import actions
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.guard72_score import write_csv
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_data import setup
from scripts.score_wind_extremes import verified


def combine(first, second, year):
    if first.shape != second.shape or first.shape != (len(year), 2):
        raise ValueError('Mismatched GFS shapes')
    old, new = (np.isfinite(uv).all(1) for uv in (first, second))
    if (old & new).any() or ((old | new) & (year != 2022)).any():
        raise ValueError('Overlapping or foreign releases')
    return np.where(old[:, None], first, second), old, new


def replay(path, spec, mask, rows):
    if hash_bytes(mask.tobytes()).hexdigest() != spec['support']:
        raise ValueError('Changed four-issue mask')
    with verified(path, spec['table']).open() as stream:
        original = list(csv.DictReader(stream))
    maximum = 0.
    for a, b in zip(original, rows, strict=True):
        for key in ('axis', 'label', 'model', 'n', 'events', 'issues', 'alerts', 'hits', 'false', 'misses'):
            if a[key] != str(b[key]):
                raise ValueError('Changed original GFS warning table')
        for key in ('rmse_u', 'rmse_v', 'bias_u', 'bias_v', 'mae_u', 'mae_v'):
            if a[key]:
                maximum = max(maximum, abs(float(a[key])-b[key]))
            elif b[key] is not None:
                raise ValueError('Changed vector support')
    if maximum > 1.e-9:
        raise ValueError('Incompatible GFS interpolation')
    return maximum


@torch.no_grad()
def annual(root, work, stable, net, climate_dir, digest):
    extension = read_json(ANNUAL)
    decision = pinned(root/'evaluation/decision.json', extension['decision'])
    old = pinned(root/'controls/summary.json', extension['controls'])
    if decision['issued'] != old['issued']:
        raise ValueError('Changed verification panel')
    w, h, p = (decision[k] for k in ('weights', 'history', 'policy'))
    cuts, _ = read_panel(root, p, w, h, 'validation')
    seal, panel = read_panel(root, decision['issued'], w, h, 'test', p)
    x = actions(panel, cuts['cuts'])
    out = root/'annual'
    out.mkdir()
    axis, _ = _cycles()
    cycles = {stamp(t, 'both'): (axis.index(t), t) for t in remaining()}
    first, check = verify(work/'gfs', x)
    second, meta = verify_cycles(work/'additional', x, axis, cycles, digest)
    union, original, fresh = combine(first, second, x['year'])
    data = work/'history'
    _, _, grid, _, device, choice, cores = setup(stable, net)
    climate = SeasonalClimatology(climate_dir, grid)
    if climate.fingerprint != CLIMATE or choice['selected']['aux']['sha256'] != seal['auxiliary']:
        raise ValueError('Changed NOAA or core')
    wind = np.column_stack((x['u'], x['v']))
    winds = dict(base=wind, noaa=np.full_like(wind, np.nan), persistence=np.full_like(wind, np.nan), gfs=union)
    for i, item in enumerate(windows(data, h, 'test')):
        if axis[i].year != 2022:
            continue
        record = seal['cases'][item['issue']]
        a = load(local_path(data/'samples', item['file']), record['analysis'])
        if utc(a['issue']) != axis[i]:
            raise ValueError('Issue mismatch')
        targets = load(local_path(data/'labels', item['file']), record['labels'])
        ix = x['issue'] == i
        values = baseline(grid, cores['aux'], climate, a, targets, device, record, wind[ix])
        for name, v in values.items():
            winds[name][ix] = v
        print('Replayed', item['issue'], flush=True)
    climate.verify_sources()
    common = np.isfinite(winds['noaa']).all(1) & np.isfinite(winds['persistence']).all(1)
    former = original & common
    error = replay(root/'controls/gfs.csv', old['masks']['gfs'], former, report(x, winds, former))
    tables = {}
    for key, mask, n in [('additional', common & fresh, 8), ('year', common & (original | fresh), 12)]:
        if len(np.unique(x['issue'][mask])) != n:
            raise ValueError('Missing complete release')
        dest = out/(key+'.csv')
        write_csv(dest, report(x, winds, mask))
        tables[key] = dict(sha256=sha256(dest), releases=n, pairs=int(mask.sum()),
                           support=hash_bytes(mask.tobytes()).hexdigest())
    dest = out/'summary.json'
    atomic_json(dest, dict(plan=sha256(ANNUAL), commit=revision(), original=extension['controls'],
                           original_vectors_identical=check['by_issue'] == old['gfs']['by_issue'],
                           matched_counts_identical=True, max_metric_delta_ms=error, additional=meta,
                           tables=tables, new_acceptance=False))
    print('Annual', sha256(dest))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'stable', 'net', 'climate_dir'):
        parser.add_argument(key, type=Path)
    parser.add_argument('digest')
    annual(**vars(parser.parse_args()))
