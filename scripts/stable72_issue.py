"""STABLE72 retrospective issuance. No access to 2026 verification targets."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, sha256
from global_weather.stable_exchange import evolve
from global_weather.stable_weighting import effective_size
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.exchange72_issue import fuse
from scripts.flow72_issue import check_inputs, save
from scripts.flow72_validate import revision
from scripts.high72_calendar import PLAN as HIGH, schedule
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_score import STABLE_METHODS as METHODS
from scripts.stable72_fit_risk import baseline, partitions
from scripts.stable72_train import ARMS, PLAN, archive, models

REPLAY = dict(base='base', high='new', wide='wide', persistence='persistence', noaa='noaa')
NEW = ('fixed', 'standard', 'new')


def risk_receipt(root, probability, choice):
    prob = pinned(root/'probability.json', probability)
    if (prob['choice'] != choice or prob['plan'] != sha256(PLAN) or prob['test_read'] is not False
            or len(prob['forecasts']['train']) != 72 or len(prob['forecasts']['validation']) != 16):
        raise ValueError('Changed classifier provenance')
    for arm, rec in [('aux', prob), ('new', prob['diagnostic'])]:
        if (rec['risk_model'] != digest(rec['model']) or not 0 <= rec['model']['threshold'] <= 1
                or rec['training']['core_held_out'] is not (arm == 'aux') or rec['training']['core'] != arm):
            raise ValueError('Invalid probability model or validation threshold')
    return prob


def verify_training(meta, lock, prob, cfg):
    windows = partitions(meta, lock)
    dates = list(map(utc, lock['dates']))
    for arm in ARMS:
        for row in lock['history'][arm]:
            indices = row['order']
            if (row['unique_windows'] != len(set(indices)) or len(indices) != (168 if arm == 'aux' else 240)
                    or row['by_year'] != Counter(str(dates[i].year) for i in indices)
                    or not 0 <= row['clipped'] <= row['updates']
                    or not np.isclose(effective_size(row['weights']), row['effective_dates'], rtol=1e-12)):
                raise ValueError('Inconsistent date coverage or weighting')
    for split, group in windows.items():
        trace = prob['forecasts'][split]
        hashes = dict(new=lock['selected']['new']['sha256'])
        if split == 'train':
            hashes['aux'] = lock['selected']['aux']['sha256']
        else:
            hashes['base'] = cfg['checkpoint']
        for case, w in zip(trace, group, strict=True):
            if (case['issue'] != w['issue'] or case['window'] != w['digest'] or case['checkpoints'] != hashes
                    or set(case['uv_sha256']) != set(hashes) or not 0 < case['pairs'] <= case['raw_pairs']
                    or not 0 <= case['events'] <= case['pairs']):
                raise ValueError('Unpaired risk forecast')
        for classifier in (prob, prob['diagnostic']):
            metrics = classifier['metrics'][split]
            if (sum(t['pairs'] for t in trace) != metrics['n']
                    or sum(t['events'] for t in trace) != metrics['events']):
                raise ValueError('Inconsistent classifier sample')


def reference(high, cfg):
    prev = pinned(high/'issued/issued.json', cfg['high_issued'])
    if (prev['plan'] != sha256(HIGH) or prev['plan'] != cfg['high_plan'] or prev['test_read'] is not False
            or prev['initial'] != cfg['high_initial'] or prev['choice'] != cfg['high_choice']
            or prev['probability'] != cfg['high_risk'] or prev['control'] != cfg['flow_choice']):
        raise ValueError('Changed HIGH72 run')
    return prev


@torch.no_grad()
def issue(root, net, flow, high, choice, probability):
    start = monotonic()
    cfg, meta, grid, shared, device = archive(net)
    prob = risk_receipt(root, probability, choice)
    nets = models(root, choice, cfg, grid, shared, device)
    verify_training(meta, pinned(root/'fit/selected.json', choice), prob, cfg)
    control = baseline(net, flow, cfg, grid, shared, device)
    terrain = control.terrain.cpu()
    prev = reference(high, cfg)
    analyses = pinned(high/'initial/index.json', cfg['high_initial'])
    dates = check_inputs(cfg, analyses, meta, plan=HIGH, calendar=schedule)
    pinned(high/'stations/index.json', analyses['supplemental'])
    if tuple(cfg['variants']) != METHODS or prev['grid'] != grid.fingerprint:
        raise ValueError('Unexpected comparison arms or grid')
    out = root/'issued'
    out.mkdir()
    atomic_json(root/'calendar.json', dict(plan=sha256(PLAN), gaps=schedule(cfg)[1]))
    cases, energy = {}, {}
    for t in dates:
        key = stamp(t, 'both')
        item = analyses['cases'][key]
        folder = out/key
        folder.mkdir()
        files, diagnostics = {}, {}
        for name, parent in REPLAY.items():
            files[name] = prev['cases'][key]['files'][parent]
            (folder/(name+'.npy')).hardlink_to(verified(high/'issued'/key/(parent+'.npy'), files[name]))
        a = load(high/'initial'/key/'wide.pt', item['wide'])
        if utc(a['issue']) != t:
            raise ValueError('Wrong forecast cycle')
        a = move(prepare_flow(grid, a, terrain), device)
        thermal, _ = evolve(control, a)
        wide = np.load(folder/'wide.npy', mmap_mode='r', allow_pickle=False)
        for name in NEW:
            wind, budget = evolve(nets[name], a)
            raw, physics = fuse(wind, thermal, grid, terrain.numpy())
            same_initial(wide, raw)
            for col in (0, 1, 4):
                if not np.array_equal(wide[..., col], raw[..., col], equal_nan=True):
                    raise ValueError('Thermodynamic control changed')
            diagnostics[name] = dict(**budget, **physics)
            files[name] = save(folder, name, raw)
        cases[key] = dict(input_sites=item['sites'], files=files)
        energy[key] = diagnostics
        print(key, round(monotonic()-start, 1), flush=True)
    atomic_json(out/'energy.json', energy)
    diag = prob['diagnostic']
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), initial=cfg['high_initial'],
                high_issued=cfg['high_issued'], grid=grid.fingerprint, choice=choice, selection=choice,
                cache=cfg['cache'], control=cfg['flow_choice'], best='new', energy=sha256(out/'energy.json'),
                cases=cases, probability=probability, risk_model=prob['risk_model'], threshold=prob['model']['threshold'],
                diagnostic_model=diag['risk_model'], diagnostic_threshold=diag['model']['threshold'],
                components={k: [k, 'base'] for k in NEW},
                device=str(device), seconds=monotonic()-start, test_read=False, retrospective=True))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'flow', 'high'):
        parser.add_argument(name, type=Path)
    for name in ('choice', 'probability'):
        parser.add_argument(name)
    issue(**vars(parser.parse_args()))
