"""Additional analysis only. Never select thresholds by the audited measurements."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256
from global_weather.wind_probability import predict
from scripts.alert_season import (PLAN, background, batch, checked_load, full,
                                  history_winds, inputs)
from scripts.prepare_qc_retraining import pinned


def audit(train, wp, add, folder, digest):
    """Audit every ninth validation issue, including all four seasons if available."""
    selected = pinned(folder/'fit/selected.json', digest)
    if selected['plan'] != sha256(PLAN) or selected['test_opened'] is not False:
        raise ValueError('Unexpected calibration')
    model, data, climate, _ = checked_load(train, wp, add)
    checks = []
    windows = [w for w in selected['windows'] if w['split']=='validation']
    for row in windows[::9]:
        if row.get('missing'):
            continue
        issue = utc(row['issue'])
        if issue.year != 2025:
            raise ValueError('Not a validation case')
        hist = data.forecast_history(issue, limit=2000, policy=model.physical_policy)
        normals = background(model, issue)
        fast = history_winds(model, issue, hist[2], normals)
        exact = full(model, climate, hist, issue)
        valid = np.isfinite(normals[..., 2:4]).all(-1)
        a = valid & np.isfinite(fast).all(-1)
        b = valid & np.isfinite(exact).all(-1)
        common = a & b
        out = dict(issue=row['issue'], total_grid=int(valid.sum()), extra=int((a & ~b).sum()),
                   lost=int((b & ~a).sum()), common=int(common.sum()),
                   max_uv_difference=float(np.max(np.abs(fast[common]-exact[common]))))
        alerts = []
        for name, winds in [('training',fast),('issued',exact)]:
            x, _ = batch(model, data, issue, 'validation', hist[2], normals, winds)
            if name=='training' and len(x['lead']) != row['pairs']:
                raise ValueError('Changed validation support')
            _, alert = predict(selected['classifier'],*inputs(x))
            # Count duplicate sampling locations only once per actual vector.
            # The operator and prediction are identical at identical queries.
            grouped = Counter(map(tuple, x['coords']))
            labels = dict(zip(map(tuple, x['coords']), alert, strict=True))
            alerts.append((grouped, labels))
            out[name] = len(alert)
        shared = alerts[0][0] & alerts[1][0]
        out.update(common_pairs=sum(shared.values()),
                   changed=sum(shared[k] for k in shared if alerts[0][1][k]!=alerts[1][1][k]))
        checks.append(out)
        print(out, flush=True)
    data.verify()
    model.climatology.verify_sources()
    dest=folder/'mask-audit.json'
    if dest.exists():
        raise FileExistsError(dest)
    atomic_json(dest,dict(selected=digest,checks=checks))
    print('Audit',sha256(dest))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('train','wp','add','folder'):
        parser.add_argument(name,type=Path)
    parser.add_argument('digest')
    audit(**vars(parser.parse_args()))
