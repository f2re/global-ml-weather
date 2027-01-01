"""Generate GUARD72 wind features with the core fitted only on 2023-24."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.stable_exchange import evolve
from scripts.anomaly_train import load, move
from scripts.flow72_validate import revision
from scripts.grid72_extract import archive
from scripts.grid72_stencil import stencil
from scripts.guard72_plan import PLAN, times
from scripts.guard72_short import HEADS, calendar as short_calendar
from scripts.guard72_zero import memory
from scripts.prepare_qc_retraining import pinned
from scripts.stable72_fit_risk import above_terrain, match, partitions
from scripts.stable72_train import PLAN as STABLE, models


def partition(history, previous, split):
    windows = history['windows']
    if split == 'short':
        short_calendar([utc(w['issue']) for w in windows], [utc(w['issue']) for w in previous])
        if history['test_read'] is not False or history['short'] is not True or history['heads'] != HEADS:
            raise ValueError('Changed short diagnostic')
        return windows
    if ([utc(w['issue']) for w in windows] != times() or history['test_read'] is not False
            or any(abs((t-utc(old['issue'])).total_seconds()) <= 84*3600 for t in times() for old in previous)):
        raise ValueError('Incomplete or overlapping historical issues')
    return [w for w in windows if utc(w['issue']) in times(split)]


@torch.no_grad()
def forecast(grid, core, a, device):
    if core.training:
        raise ValueError('Expected a frozen core')
    analysis = move(prepare_flow(grid, a, core.terrain.cpu()), device)
    field, _ = evolve(core, analysis)
    digest = hash_bytes(np.ascontiguousarray(field[..., 2:4], dtype='<f4')).hexdigest()
    return analysis, torch.from_numpy(field).to(device), digest


@torch.no_grad()
def collocate(grid, core, analysis, field, targets, number):
    # Both slots of the paired operator use the same auxiliary field. It needs
    # an aux trajectory for the thermal mask and a new trajectory for support.
    fields = dict(new=field, aux=field)
    pairs, trace = match(grid, analysis, fields, dict(new=core), targets, number,
                         vector_targets=True, locations=True)
    block = pairs['aux']
    coords = np.column_stack([block[k] for k in ('lat', 'lon', 'pa', 'hours')])
    support = above_terrain(fields, core.terrain)
    winds = field[..., 2:4].masked_fill(~support, float('nan'))
    links = stencil(grid, winds.cpu().numpy(), coords)
    block.update({'grid_'+k: v for k, v in links.items()})
    return block, trace


def level_times(issue, rows, block):
    """Link +3 h pairs back to timestamp quality, keeping ambiguous cases separate."""
    when = utc(issue)+timedelta(hours=3)
    keys = defaultdict(set)
    for u, v in zip(rows[::2], rows[1::2], strict=True):
        if utc(u['observed_at']) != when:
            continue
        key = (u['latitude'], u['longitude'], u['pressure_pa'], u['value'], v['value'])
        keys[key].update((u['time_basis'], v['time_basis']))
    labels = []
    selected = block['hours'] == 3.
    exact = np.zeros(len(selected), dtype=bool)
    for i in np.flatnonzero(selected):
        key = (block['lat'][i], block['lon'][i], block['pa'][i], *block['truth'][i])
        options = keys[key]
        if not options:
            raise ValueError('Missing time basis for a +3 h vector')
        label = next(iter(options)) if len(options) == 1 else 'ambiguous'
        labels.append(label)
        exact[i] = label in ('launch_plus_elapsed_seconds', 'reported_level_time')
    return exact, dict(Counter(labels))


def extract(root, work, stable, net, history_sha, split, heads_sha=None):
    result = root/(split+'.json')
    if result.exists() or (split != 'train') != bool(heads_sha):
        raise ValueError('Require sealed heads for the reserve only and a new destination')
    plan = read_json(PLAN)
    pinned(STABLE, plan['stable_plan'])
    history = pinned(work/'samples/index.json', history_sha)
    if history['plan'] != sha256(PLAN) or history['history'] != plan['history']:
        raise ValueError('Changed source or design')
    if heads_sha:
        frozen = pinned(root/'heads.json', heads_sha)
        if split == 'short' and (heads_sha != HEADS or history_sha == frozen['history']):
            raise ValueError('Wrong short-lead experiment')
        if (frozen['test_read'] is not False or frozen['plan'] != sha256(PLAN)
                or (split == 'reserve' and frozen['history'] != history_sha)
                or frozen['train'] != sha256(root/'train.json')):
            raise ValueError('Wrong model or changed history')
    cfg, meta, grid, shared, device = archive(net)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    windows = partition(history, partitions(meta, lock)['train'], split)
    core = models(stable, plan['choice'], cfg, grid, shared, device)['aux']
    blocks, receipts = [], {}
    for i, w in enumerate(windows, 72 if split == 'train' else 0):
        a = load(local_path(work/'samples', w['file']), w['digest'])
        if utc(a['issue']) != utc(w['issue']):
            raise ValueError('Mismatched issue time')
        analysis, field, uv = forecast(grid, core, a, device)
        print('Issued', w['issue'], uv, flush=True)
        b = load(local_path(work/'labels', w['file']), w['labels'])
        block, trace = collocate(grid, core, analysis, field, b, i)
        del field, analysis
        memory(device)
        receipts[w['issue']] = dict(uv=uv, sample=w['digest'], inputs=w['inputs'], stations=w['stations'],
                                    input_sites=w['input_sites'], target_sites=w['target_sites'],
                                    eligible_pairs=w['eligible_pairs'], **trace)
        if split == 'short':
            block['exact3'], basis = level_times(w['issue'], b['rows'], block)
            receipts[w['issue']].update(h3_before_mask=w['h3_pair_time_basis'], h3_after_mask=basis,
                                        h3_matched=int((block['hours'] == 3).sum()))
        blocks.append(block)
        print(split, i, w['issue'], trace['pairs'], trace['events'], flush=True)
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    path = work/(split+'.npz')
    with path.open('xb') as f:
        np.savez(f, **data)
    atomic_json(result, dict(plan=sha256(PLAN), commit=revision(), history=history_sha,
                             heads=heads_sha, split=split, sha256=sha256(path), issues=receipts,
                             pairs=len(data['event']), events=int(data['event'].sum()),
                             auxiliary=lock['selected']['aux']['sha256'], device=str(device),
                             test_read=split != 'train', **memory(device)))
    print(split, sha256(result))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'stable', 'net'):
        parser.add_argument(key, type=Path)
    parser.add_argument('history_sha')
    parser.add_argument('split', choices=('train', 'reserve', 'short'))
    parser.add_argument('--heads-sha')
    extract(**vars(parser.parse_args()))
