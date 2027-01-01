"""Freeze probability map donors and compare every training pair with LOSS72."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_arrays, read_json, sha256
from scripts.anomaly_train import load
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import extend
from scripts.flow72_validate import revision
from scripts.grid72_stencil import stencil
from scripts.score_wind_extremes import verified
from scripts.prepare_qc_retraining import pinned
from scripts.stable72_fit_risk import above_terrain, baseline, match, partitions, rollout
from scripts.stable72_issue import risk_receipt, verify_training
from scripts.stable72_train import PLAN as PARENT, archive as stable_archive, models

PLAN = PARENT.with_name('grid72.json')


def archive(net):
    # The parent sets its own allocator limit. Override it before creating any model.
    result = stable_archive(net)
    if result[-1].type == 'cuda':
        limit = read_json(PLAN)['budget']['vram_gib'] * 2**30
        if torch.cuda.memory_reserved() > limit:
            raise MemoryError('GRID72 allocator budget exceeded')
        torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory)
    return result


def extract(root, stable, net, flow, exchange, loss):
    plan = read_json(PLAN)
    pinned(PARENT, plan['stable_plan'])
    cfg, meta, grid, shared, device = archive(net)
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    prob = risk_receipt(stable, plan['probability'], plan['choice'])
    verify_training(meta, lock, prob, cfg)
    cores = models(stable, plan['choice'], cfg, grid, shared, device)
    extra = read_extra(exchange, cfg['extra_index'])
    old = pinned(loss/'pairs/index.json', plan['pairs'])
    out = root/'inputs'
    out.mkdir()
    hashes = {}
    for split, windows in partitions(meta, lock).items():
        train = split == 'train'
        nets = dict(new=cores['new'])
        if train:
            nets['aux'] = cores['aux']
        else:
            nets['base'] = baseline(net, flow, cfg, grid, shared, device)
        blocks = []
        for i, (w, expected) in enumerate(zip(windows, prob['forecasts'][split], strict=True)):
            a, b = load(local_path(net/'cache', w['file']), w['digest'])
            t = utc(w['issue'])
            if utc(a['issue']) != t:
                raise ValueError('Wrong forecast time')
            analysis, fields, uv = rollout(grid, a, device, nets)
            if train:
                b = extend(b, *extra[t], shared['std'])
            pairs, trace = match(grid, analysis, fields, nets, b, i, vector_targets=True, locations=True)
            if uv != expected['uv_sha256'] or any(expected[k] != v for k, v in trace.items()):
                raise ValueError('Changed wind or common sample at '+w['issue'])
            name = 'aux' if train else 'new'
            block = pairs[name]
            coords = np.column_stack([block[k] for k in ('lat', 'lon', 'pa', 'hours')])
            support = above_terrain(fields, nets['new'].terrain)
            winds = fields[name][..., 2:4].masked_fill(~support, float('nan'))
            links = stencil(grid, winds.cpu().numpy(), coords)
            block.update({'grid_'+k: v for k, v in links.items()})
            blocks.append(block)
            del fields, analysis
            if i % 10 == 0:
                print(split, i+1, flush=True)
        data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        parent = read_arrays(verified(loss/'pairs'/(split+'.npz'), old['files'][split]), limit=16*1024**2)
        if any(not np.array_equal(data[k], v) for k, v in parent.items()):
            raise ValueError('Changed data compared with LOSS72')
        path = out/(split+'.npz')
        with path.open('xb') as f:
            np.savez(f, **data)
        hashes[split] = dict(sha256=sha256(path), issues=len(blocks), pairs=len(data['event']),
                             events=int(data['event'].sum()))
    atomic_json(out/'index.json', dict(plan=sha256(PLAN), commit=revision(), files=hashes,
                                       probability=plan['probability'], test_read=False, device=str(device)))
    print(sha256(out/'index.json'))
    if device.type == 'cuda':
        print('Peak CUDA reserved bytes', torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'stable', 'net', 'flow', 'exchange', 'loss'):
        parser.add_argument(key, type=Path)
    extract(**vars(parser.parse_args()))
