"""NET72. Fit a fresh SEASON72 core on the enlarged joint measurement archive."""
from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path
import platform

import torch

from global_weather.anomaly_core import AnomalyCore
from global_weather.observations import utc
from global_weather.pipeline.io import local_path, read_json, sha256
from scripts.anomaly_train import calendar_check, load, restore, train
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN as SEASON
from scripts.season72_history import times

PLAN = Path('experiments/measured-profile-scale/net72.json')
# Original initialization (not the epoch-7 forecast checkpoint), including scales,
# terrain, pressure grid, station geometry and pretrained joint weights.
SHARED = '29de07d50cfcf97772872ffe3b0cf6afedb845d5d6c99c3a83985baf10f48b9e'
VALIDATION = (
    '20250103T06', '20250127T00', '20250219T18', '20250315T18',
    '20250408T12', '20250502T12', '20250526T06', '20250619T00',
    '20250713T00', '20250805T18', '20250829T18', '20250922T12',
    '20251016T06', '20251109T06', '20251203T00', '20251227T00',
)


def validate_archive(meta, plan):
    """Check the full chronology and comparison protocol before opening any window."""
    baseline = read_json(SEASON)
    fixed = ('seed', 'lr', 'clip', 'weight_decay', 'variants', 'segment_steps', 'frozen_encoder')
    if (any(plan[k] != baseline[k] for k in fixed) or meta['shared'] != SHARED
            or plan['budget']['vram_gib'] != 4
            or plan['windows']['train'] * plan['epochs'] != baseline['windows']['train'] * baseline['epochs']):
        raise ValueError('Different initialization, optimizer, loss or update budget')
    seen = set()
    counts = Counter()
    history, validation = set(), []
    for row in meta['windows']:
        issue = utc(row['issue'])
        split = row['split']
        calendar_check(issue, split, historical=True)
        stamp = issue.strftime('%Y%m%dT%H')
        if (issue.minute or issue.second or issue.microsecond or issue in seen
                or row['file'] != stamp+'.pt'):
            raise ValueError('Repeated, mistimed or ambiguous NET72 window')
        seen.add(issue)
        counts[split] += 1
        if split == 'validation':
            validation.append(stamp)
        elif issue.year < 2023:
            history.add(issue)
    if counts != plan['windows'] or history != set(times()) or tuple(sorted(validation)) != VALIDATION:
        raise ValueError('Missing history, validation or training windows')


def run(cache, digest, output):
    plan = read_json(PLAN)
    meta = pinned(local_path(cache, 'manifest.json'), digest)
    from scripts.net72_inputs import CALENDAR
    validate_archive(meta, plan)
    dates = pinned(cache.parent/'calendar.json', CALENDAR)
    if (meta['calendar'] != CALENDAR or dates['plan'] != sha256(PLAN)
            or dates['dates'] != {w['issue']: w['split'] for w in meta['windows']}
            or meta['test_read'] is not False
            or any(set(plan['holdout']).intersection(w['input_sites']+w['target_sites'])
                   for w in meta['windows'])):
        raise ValueError('Unregistered observations or calibration dates')
    local_path(cache, 'shared.pt')
    for row in meta['windows']:
        local_path(cache, row['file'])
    train(cache, digest, output, historical=True, seasonal_plan=PLAN)


def selected(trained, digest, device, grid, shared, cache):
    """Restore the earliest validation minimum without reading cache targets."""
    lock = pinned(local_path(trained, 'selected.json'), digest)
    identity = lock['identity']
    if (lock['test_targets_read'] is not False or lock['selected'].keys() != {'expanded'}
            or identity['plan'] != sha256(PLAN) or identity['manifest'] != cache
            or identity['torch'] != str(torch.__version__) or identity['device'] != device.type
            or identity['python'] != platform.python_version() or identity['cuda'] != torch.version.cuda):
        raise ValueError('Different data, plan or numerical environment')
    receipts = lock['receipts']['expanded']
    folder = local_path(trained, 'expanded')
    history = pinned(local_path(folder, 'history.json'), receipts['history.json'])
    gradients = pinned(local_path(folder, 'gradients.json'), receipts['gradients.json'])
    if not gradients or not all(math.isfinite(g) and g > 0 for g in gradients.values()):
        raise ValueError('Failed gradient check')
    if [x['epoch'] for x in history] != list(range(1, read_json(PLAN)['epochs']+1)):
        raise ValueError('Incomplete training history')
    for x in history:
        if (not math.isfinite(x['validation']['objective'])
                or x['file'] != f"epoch-{x['epoch']:03d}.pt"):
            raise ValueError('Invalid validation history')
        verified(local_path(folder, x['file']), x['sha256'])
    row = min(history, key=lambda x: x['validation']['objective'])
    if row != lock['selected']['expanded']:
        raise ValueError('Not the validation minimum')
    state = load(local_path(folder, row['file']), row['sha256'])
    if (state['identity'] != identity or state['variant'] != 'expanded'
            or state['epoch'] != row['epoch']):
        raise ValueError('Inconsistent NET72 checkpoint')
    net = AnomalyCore(grid, shared, True)
    restore(net, state['parameters'])
    return net.to(device).eval()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('digest')
    parser.add_argument('output', type=Path)
    run(**vars(parser.parse_args()))
