"""STABLE72. Fit risk from held-out core forecasts and a matched in-sample diagnostic."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.flow_core import prepare_flow
from global_weather.joint_forecast_physics import G0
from global_weather.high72_probability import fit, metrics, predict
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, local_path, read_json, sha256
from global_weather.stable_exchange import evolve
from global_weather.strata_extremes import prepare_pairs
from global_weather.wind_readout import frames_for_scoring
from scripts.anomaly_train import HOUR, PRESSURE, calendar_check, load, move
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import extend, model
from scripts.flow72_calendar import PLAN as FLOW
from scripts.flow72_validate import guarded_rows, read_choice, revision
from scripts.high72_fit_risk import features
from scripts.net72_train import selected
from scripts.prepare_qc_retraining import pinned
from scripts.stable72_train import PLAN, archive, models


def baseline(net, flow, cfg, grid, shared, device):
    """Restore the fixed FLOW72 trajectory for threshold selection or later issuance."""
    spec = read_json(FLOW)
    control = read_choice(flow, cfg['flow_choice'], spec)
    if (control['best'] != 'joint' or spec['variants']['joint'] != [0., .125, .0625]
            or spec['factors'] != ['decay', 'tendency', 'advection']
            or any(cfg[k] != spec[k] for k in ('cache', 'selection', 'checkpoint'))
            or pinned(net/'fit/selected.json', cfg['selection'])['selected']['expanded']['sha256']
            != cfg['checkpoint']):
        raise ValueError('Changed FLOW72 reference')
    parent = selected(net/'fit', cfg['selection'], device, grid, shared, cfg['cache'])
    return model(grid, shared, parent, 0.).eval()


def partitions(meta, lock):
    """Cross-check the actual auxiliary updates against the pinned NET72 calendar."""
    windows = {'train': [], 'validation': []}
    dates = []
    for w in meta['windows']:
        t = utc(w['issue'])
        calendar_check(t, w['split'], historical=True)
        if w['split'] == 'train':
            dates.append(t)
            if t.year >= 2023:
                continue
        windows[w['split']].append(w)
    modern = {i for i, t in enumerate(dates) if t.year >= 2023}
    if (dates != list(map(utc, lock['dates'])) or len(set(dates)) != 240 or len(modern) != 168
            or len(windows['train']) != 72 or len(windows['validation']) != 16
            or not lock['history']['aux'] or any(sorted(row['order']) != sorted(modern)
                                                 for row in lock['history']['aux'])):
        raise ValueError('Incomplete forecast folds or auxiliary training overlap')
    if max(utc(w['issue']) for w in windows['train']) + 114*HOUR >= min(dates[i] for i in modern) - 54*HOUR:
        raise ValueError('Auxiliary analysis and risk target windows overlap')
    return windows


@torch.no_grad()
def rollout(grid, a, device, nets):
    """Run both trajectories before sampling any profile. No target argument."""
    t = utc(a['issue'])
    names = ('aux', 'new') if 2005 <= t.year <= 2022 else ('new', 'base')
    if ((names[1] == 'base' and t.year != 2025) or set(nets) != set(names)
            or any(core.training for core in nets.values())):
        raise ValueError('Unexpected risk cycle, unfrozen core or wrong forecast pair')
    analysis = move(prepare_flow(grid, a, nets['new'].terrain.cpu()), device)
    fields, hashes = {}, {}
    for name in names:
        field, _ = evolve(nets[name], analysis)
        if field.shape != (25, grid.n_cells, 37, 6):
            raise ValueError('Incomplete trajectory')
        # All cells and levels, including t0. Canonical C order (time, cell, level, U/V).
        hashes[name] = hashlib.sha256(np.ascontiguousarray(field[..., 2:4], dtype='<f4')).hexdigest()
        fields[name] = torch.from_numpy(field).to(device)
    return analysis, fields, hashes


def above_terrain(fields, terrain):
    """Use the issuing thermal trajectory, not static t0 support or target pressure.

    At validation the merged field takes Phi from FLOW72. The historical
    generator must never see FLOW72. Use its own aux Phi for both comparisons.
    """
    thermal = fields['aux'] if 'aux' in fields else fields['base']
    phi = thermal[..., 4:5]
    return torch.isfinite(phi) & (phi >= G0*terrain[None, :, None, None])


@torch.no_grad()
def match(grid, analysis, fields, nets, b, number, *, vector_targets=False, locations=False):
    """One measured pair index and one common support for both classifiers."""
    issue = utc(analysis['issue'])
    rows = guarded_rows(b)
    if any(not issue < utc(r['observed_at']) <= issue+72*HOUR for r in rows):
        raise ValueError('Profile outside the risk forecast window')
    pairs = prepare_pairs(rows, issue)
    valid = np.ones(len(rows), dtype=bool)
    winds = {}
    above = above_terrain(fields, nets['new'].terrain)
    for name, x in fields.items():
        support = torch.isfinite(x) & above
        frames = frames_for_scoring(x, support, issue)
        pred, ok = predict_profiles_batched(frames, grid, PRESSURE, rows)
        winds[name] = pred.cpu().numpy()
        valid &= ok.cpu().numpy()
    ix = pairs.indices.numpy()
    selected_pairs = ix[valid[ix].all(axis=1)]
    if not len(selected_pairs):
        raise ValueError('No common wind support at '+issue.isoformat())
    # fit() discards the train base column. Only validation carries FLOW72 alerts.
    control = winds['base'] if 'base' in winds else np.zeros_like(winds['new'])
    blocks = {name: features(issue, number, rows, pairs, uv, control, valid)
              for name, uv in winds.items() if name != 'base'}
    if vector_targets:
        bg = torch.nn.functional.pad(analysis['background'], (0, 1))
        frames = frames_for_scoring(bg, torch.isfinite(bg) & above, issue)
        pred, ok = predict_profiles_batched(frames, grid, PRESSURE, rows)
        if not ok.cpu().numpy()[selected_pairs].all():
            raise ValueError('Missing background for a supported pair')
        block = blocks['aux' if 'aux' in blocks else 'new']
        block['background'] = pred.cpu().numpy()[selected_pairs].astype(float)
        block['truth'] = np.array([[rows[i]['value'] for i in pair] for pair in selected_pairs])
        if locations:
            block['lon'] = np.array([rows[i]['longitude'] for i in selected_pairs[:, 0]])
    trace = dict(raw_pairs=len(ix), pairs=len(selected_pairs), events=int(blocks['new']['event'].sum()),
                 support_sha256=hashlib.sha256(np.ascontiguousarray(selected_pairs, dtype='<i8')).hexdigest())
    return blocks, trace


def classifier(train, validation, arm):
    fitted = fit(train, validation)
    scores = {k: metrics(x['event'], predict(fitted, x))
              for k, x in [('train', train), ('validation', validation)]}
    return dict(model=fitted, risk_model=digest(fitted), metrics=scores,
                training=dict(core=arm, core_held_out=arm == 'aux', issues=len(np.unique(train['issue'])),
                              pairs=fitted['train_pairs'], events=fitted['train_events'],
                              validation_core='new', validation_control='base'))


def train(root, net, flow, exchange, choice):
    start = monotonic()
    out = root/'probability.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg, meta, grid, shared, device = archive(net)
    lock = pinned(root/'fit/selected.json', choice)
    windows = partitions(meta, lock)
    cores = models(root, choice, cfg, grid, shared, device)
    extra = read_extra(exchange, cfg['extra_index'])
    if set(extra) != set(map(utc, lock['dates'])):
        raise ValueError('Changed training supplement calendar')
    forecasts, data = {}, {}
    for split in ('train', 'validation'):
        if split == 'train':
            nets = {k: cores[k] for k in ('aux', 'new')}
            checkpoints = {k: lock['selected'][k]['sha256'] for k in nets}
        else:
            nets = dict(new=cores['new'], base=baseline(net, flow, cfg, grid, shared, device))
            checkpoints = dict(new=lock['selected']['new']['sha256'], base=cfg['checkpoint'])
        forecasts[split], samples = [], []
        for i, w in enumerate(windows[split]):
            # Each sealed NET72 file serializes (analysis, targets) together.
            # Only the analysis goes to rollout. Access target rows afterwards.
            a, b = load(local_path(net/'cache', w['file']), w['digest'])
            t = utc(w['issue'])
            if utc(a['issue']) != t:
                raise ValueError('Changed forecast issue')
            analysis, fields, hashes = rollout(grid, a, device, nets)
            if split == 'train':
                b = extend(b, *extra[t], shared['std'])
            blocks, trace = match(grid, analysis, fields, nets, b, i)
            del fields, analysis
            samples.append(blocks)
            forecasts[split].append(dict(issue=w['issue'], window=w['digest'], checkpoints=checkpoints,
                                         uv_sha256=hashes, **trace))
            if not i or (i+1) % 12 == 0:
                print(split, i+1, round(monotonic()-start, 1), flush=True)
        data[split] = {arm: {k: np.concatenate([item[arm][k] for item in samples]) for k in block}
                       for arm, block in samples[0].items()}
    validation = data['validation']['new']
    primary = classifier(data['train']['aux'], validation, 'aux')
    diagnostic = classifier(data['train']['new'], validation, 'new')
    atomic_json(out, dict(plan=sha256(PLAN), choice=choice, commit=revision(), test_read=False,
                          extra=cfg['extra_index'], forecasts=forecasts, diagnostic=diagnostic,
                          seconds=monotonic()-start, **primary))
    print('Probability', sha256(out), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'net', 'flow', 'exchange'):
        parser.add_argument(key, type=Path)
    parser.add_argument('choice')
    train(**vars(parser.parse_args()))
