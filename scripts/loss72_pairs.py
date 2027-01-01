"""Reconstruct held-out wind predictions and verify them against STABLE72 receipts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from scripts.anomaly_train import load
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import extend
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.stable72_fit_risk import baseline, match, partitions, rollout
from scripts.stable72_issue import risk_receipt, verify_training
from scripts.stable72_train import PLAN as PARENT, archive, models

PLAN = PARENT.with_name('loss72.json')


def extract(root, stable, net, flow, exchange):
    plan = read_json(PLAN)
    pinned(PARENT, plan['stable_plan'])
    cfg, meta, grid, shared, device = archive(net)
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    prob = risk_receipt(stable, plan['probability'], plan['choice'])
    verify_training(meta, lock, prob, cfg)
    cores = models(stable, plan['choice'], cfg, grid, shared, device)
    extra = read_extra(exchange, cfg['extra_index'])
    out = root/'pairs'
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
            pairs, trace = match(grid, analysis, fields, nets, b, i, vector_targets=True)
            if uv != expected['uv_sha256'] or any(expected[k] != v for k, v in trace.items()):
                raise ValueError('Changed wind or common sample at '+w['issue'])
            blocks.append(pairs['aux' if train else 'new'])
            del fields, analysis
            if i % 10 == 0:
                print(split, i+1, flush=True)
        path = out/(split+'.npz')
        with path.open('xb') as f:
            np.savez(f, **{k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
        hashes[split] = sha256(path)
    atomic_json(out/'index.json', dict(plan=sha256(PLAN), commit=revision(), files=hashes,
                                       probability=plan['probability'], test_read=False))
    print(sha256(out/'index.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'stable', 'net', 'flow', 'exchange'):
        parser.add_argument(key, type=Path)
    extract(**vars(parser.parse_args()))
