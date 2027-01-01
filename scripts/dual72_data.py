"""Issue STABLE72 once per window, then obtain verified wind pairs and predictors."""
from hashlib import sha256 as hash_bytes
import math

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import local_path
from global_weather.strata_extremes import prepare_pairs
from scripts.anomaly_train import load
from scripts.dual72_history import dates, windows
from scripts.flow72_validate import guarded_rows
from scripts.grid72_report import stack
from scripts.guard72_features import forecast, level_times
from scripts.guard72_zero import memory
from scripts.high72_fit_risk import features
from scripts.layer72_controls import sample
from scripts.layer72_issue import validate_dates
from scripts.rank72_data import FIELDS, predictors, setup, stations, thermal_mask


def measured_event(truth):
    """Use the same precision and threshold convention as prepare_pairs."""
    return np.fromiter((math.hypot(u, v) >= 30. for u, v in truth), dtype=bool, count=len(truth))


def query(grid, wind, terrain, t, labels, number):
    rows = guarded_rows(labels)
    pairs = prepare_pairs(rows, t)
    ix = pairs.indices.numpy()
    pred, ok = sample(grid, wind, terrain, t, rows)
    selected = ix[ok[ix].all(axis=1)]
    if not len(selected) or np.any((selected[:, 0] < 4000) != (selected[:, 1] < 4000)):
        raise ValueError('Empty or split vector support')
    x = features(t, number, rows, pairs, pred, np.zeros_like(pred), ok)
    x['lon'] = np.array([rows[i]['longitude'] for i in selected[:, 0]])
    x['truth'] = np.array([[rows[i]['value'] for i in pair] for pair in selected])
    x['extra'] = selected[:, 0] >= 4000
    if np.any(x['extra'] & (x['pa'] <= 70000)):
        raise ValueError('Unexpected extension outside lower troposphere')
    exact, timing = level_times(t.isoformat(), rows, x)
    x['exact3'] = exact
    trace = dict(raw_pairs=len(ix), pairs=len(selected), events=int(x['event'].sum()), h3=timing,
                 added=int(x['extra'].sum()), added_events=int((x['extra'] & x['event']).sum()),
                 support_sha256=hash_bytes(np.ascontiguousarray(selected, dtype='<i8')).hexdigest())
    return x, trace


@torch.no_grad()
def run(work, stable, net, axis, history, split):
    cases, blocks = {}, []
    rows = windows(work, history, split)
    sites = stations(axis)
    _, _, grid, _, device, lock, cores = setup(stable, net)
    core = cores['aux']
    for i, w in enumerate(rows):
        t = utc(w['issue'])
        a = load(local_path(work/'samples', w['file']), w['digest'])
        if utc(a['issue']) != t:
            raise ValueError('Changed analysis time')
        analysis, wind, digest = forecast(grid, core, a, device)
        print('Issued', i, w['issue'], digest, flush=True)
        labels = load(local_path(work/'labels', w['file']), w['labels'])
        x, trace = query(grid, wind, core.terrain, t, labels, i)
        field = thermal_mask(wind, wind, core.terrain)
        z = predictors(grid, sites, a, field, {k: x[k] for k in FIELDS})
        blocks.append(dict(**z, event=x['event'], extra=x['extra'], exact3=x['exact3'], truth=x['truth']))
        cases[w['issue']] = dict(analysis=w['digest'], labels=w['labels'], uv=digest,
                                 stations=w['stations'], sites=len(w['input_sites']), **trace)
        del analysis, wind, field
        memory(device)
    panel = stack(blocks)
    validate_dates(panel, cases, [t.isoformat() for t in dates(split)])
    if not np.array_equal(measured_event(panel['truth']), panel['event']):
        raise ValueError('Event and measured vector disagree')
    if (split == 'train') != bool(panel['extra'].any()):
        raise ValueError('Expansion missing or applied to held-out data')
    return panel, dict(cases=cases, auxiliary=lock['selected']['aux']['sha256'],
                       device=str(device), **memory(device))
