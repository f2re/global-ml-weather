"""Re-score sealed station forecasts. Optionally fit a paired loss on development windows."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from global_weather.grid import build_grid
from global_weather.joint_monthly_verification import persistence_surface
from global_weather.observation_data import NATIVE_VARIABLES, UNITS
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from global_weather.profile_physics import EPSILON, RD
from scripts import station_long as station
from scripts.alert_metrics import SEASONS
from scripts.anomaly_prepare import PLAN, encode
from scripts.anomaly_replay import selected_models
from scripts.anomaly_train import load_cache
from scripts.energy_issuance import LEADS, checked_load, inputs_for, stamp
from scripts.prepare_qc_retraining import HOUR, START, pinned
from scripts.prepare_wind_tail import Replay, calendar
from scripts.score_wind_extremes import verified

ISSUED = '0dc8ce636cfc8ea4363980c84d6f2a50d3e17db3c2c67b6e51a742a905abf93c'
SELECTION = '81e53098878ced1aac8afc9fc13ec49d13813ea978287a7b01cc5033b6a95141'
DIRECTION = 'wind_from_direction'
FIELDS = dict(zip(NATIVE_VARIABLES, UNITS), wind_speed='m s-1', wind_from_direction='degree',
              relative_humidity_water='%', specific_humidity='g kg-1', air_density='kg m-3',
              dew_point_depression='K')


def paired_error(net, item):
    """Six native terms plus speed and dew-point depression on their own supports."""
    cache, y, valid, _ = item
    x = station.predict(net, cache)[1:]

    def huber(diff):
        return F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='sum')

    base = huber(((x-y)/net.surface_std)[valid])
    loss = base
    for pair in (slice(0, 2), slice(2, 4)):
        keep = valid[..., pair].all(-1)
        left, right = x[..., pair][keep], y[..., pair][keep]
        if pair.start == 0:
            diff = (left-right)[:, 0] - (left-right)[:, 1]
        else:
            diff = torch.linalg.vector_norm(left, dim=-1) - torch.linalg.vector_norm(right, dim=-1)
        loss = loss + .25*huber(diff/torch.linalg.vector_norm(net.surface_std[pair]))
    return loss


def train(previous, dest):
    dest.mkdir(exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(station.SEED)
    grid = build_grid(4)
    shared, splits = load_cache(previous/'cache', station.MANIFEST, read_json(PLAN), grid)
    net = selected_models(grid, shared, device, previous/'train',
                          station.SELECTION, station.MANIFEST)['free']
    selection = station.fit(net, splits, dest, train_error=paired_error)
    record = pinned(dest/'selected.json', selection)
    if record['targets_read_test'] is not False or record['identity']['train_error'] != 'paired_error':
        raise ValueError('Unexpected station objective')
    print('Selected', selection, record['selected'], flush=True)
    return net, selection


@torch.no_grad()
def issue_all(model, data, climate, archive, wp, net, selection, dest):
    replay = Replay(data, archive)
    files = {}
    for issue in calendar():
        history = inputs_for(wp, model, replay, issue, 'both')
        state = encode(model, climate, issue, *history)
        forecast = station.predict(net, station.features(net, state))
        if not torch.isfinite(forecast).all():
            raise FloatingPointError('Invalid paired station forecast')
        path = dest/(stamp(issue, 'both')+'.npz')
        write_arrays(path, paired=np.where(state['covered'].numpy(), forecast.cpu().numpy(), np.nan))
        files[path.name] = sha256(path)
    replay.history.verify()
    atomic_json(dest/'issued.json', dict(files=files, selection=selection, targets_read=False))
    digest = sha256(dest/'issued.json')
    print('Issued', digest, flush=True)
    return digest


def vapour(t):
    """Water reference, Murphy & Koop (2005), Eq. 10, same domain as profile QC."""
    t = np.where((t > 123) & (t < 332), t, np.nan)
    return np.exp(54.842763 - 6763.22/t - 4.210*np.log(t) + .000367*t
                  + np.tanh(.0415*(t-218.8))*(53.878 - 1331.22/t - 9.44523*np.log(t) + .014025*t))


def fields(x):
    """Diagnostics from simultaneous station-hour bins. No clipping of supersaturation."""
    if x.shape[-1] != 6 or np.isinf(x).any():
        raise ValueError('Invalid station values')
    t, td, u, v, ps, mslp = np.moveaxis(x.astype(float), -1, 0)
    speed = np.hypot(u, v)
    angle = np.degrees(np.arctan2(-u, -v)) % 360
    e = vapour(td)
    p = np.where(ps > e, ps, np.nan)
    q = EPSILON*e/(p - (1-EPSILON)*e)
    tv = np.where(t > 0, t, np.nan)*(1 + (1/EPSILON-1)*q)
    return dict(zip(NATIVE_VARIABLES, (t, td, u, v, ps, mslp)), wind_speed=speed,
                wind_from_direction=np.where(speed >= .5, angle, np.nan),
                relative_humidity_water=100*e/vapour(t), specific_humidity=1000*q,
                air_density=p/(RD*tv), dew_point_depression=t-td)


def compare(values, common, name):
    """Pooled errors with a paired issue-block interval on the squared-error difference."""
    obs = values['obs']
    n = int(common.sum())
    result = dict(n=n, issues=int(common.reshape(len(obs), -1).any(1).sum()))
    if not n:
        return result
    sq = {}
    for key, value in values.items():
        if key == 'obs':
            continue
        delta = np.where(common, value-obs, 0.)
        if name == DIRECTION:
            delta = (delta+180) % 360-180
        sq[key] = (delta**2).reshape(len(obs), -1).sum(1)
        result[key] = dict(rmse=float(np.sqrt(sq[key].sum()/n)), mae=float(np.abs(delta).sum()/n),
                           bias=float(delta.sum()/n))
    if 'paired' in sq and result['issues'] > 1:
        draws = np.random.default_rng(461).integers(0, len(obs), (2000, len(obs)))
        size = common.reshape(len(obs), -1).sum(1)[draws].sum(1)
        good = size > 0
        rmse = [np.sqrt(sq[k][draws].sum(1)[good]/size[good]) for k in ('paired', 'long')]
        result['paired_minus_long_rmse_interval'] = np.quantile(rmse[0]-rmse[1], [.025, .975]).tolist()
    return result


def score(batch):
    output = {}
    for name, unit in FIELDS.items():
        values = {k: v[name] for k, v in batch.items()}
        prior = values.pop('persistence')
        keep = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
        output[name] = dict(units=unit, targets=int(np.isfinite(values['obs']).sum()),
                            **compare(values, keep, name),
                            persistence_mask=compare(dict(values, persistence=prior),
                                                     keep & np.isfinite(prior), name))
    return output


def collect(data, archive, climate, folder, dest, digest):
    issued = pinned(folder/'issued.json', ISSUED)
    dates = calendar()
    names = {stamp(t, 'both')+'.npz' for t in dates}
    if issued['selection'] != SELECTION:
        raise ValueError('Unexpected prior station selection')
    extra = pinned(dest/'issued.json', digest) if digest else None
    for r in (issued, extra) if digest else (issued,):
        if r['targets_read'] is not False or set(r['files']) != names or len(names) != 24:
            raise ValueError('Incomplete or unsealed station archive')
    history = Replay(data, archive).history
    if not np.array_equal(history.columns, np.arange(len(archive.latlon))):
        raise ValueError('Station ordering changed')
    blocks = []
    for t in dates:
        name = stamp(t, 'both')+'.npz'
        row = read_arrays(verified(folder/name, issued['files'][name]))
        raw, mask = history.history(t)
        if not np.array_equal(raw, row.pop('surface')) or not np.array_equal(mask, row.pop('surface_mask')):
            raise ValueError('Station inputs differ from issue-time history')
        if set(row) != {'analysis', 'free', 'long'}:
            raise ValueError('Unexpected archived arms')
        if digest:
            row['paired'] = read_arrays(verified(dest/name, extra['files'][name]))['paired']
        months = [(t+int(h)*HOUR).month-1 for h in LEADS]
        covered = climate.monthly_counts[months] > 0
        if any(x.shape != covered.shape or not np.array_equal(np.isfinite(x), covered) for x in row.values()):
            raise ValueError('Forecast coverage changed')
        idx = (t-START)//HOUR + LEADS[1:]
        block = {k: v[1:] for k, v in row.items()}
        block['obs'] = np.where(archive.mask[idx], archive.values[idx], np.nan)
        block['climate'] = np.where(covered, climate.monthly[months], np.nan)[1:]
        block['persistence'] = np.broadcast_to(persistence_surface(raw, mask), block['obs'].shape)
        blocks.append(block)
    history.verify()
    return {k: fields(np.stack([b[k] for b in blocks])) for k in blocks[0]}


def run(training, wp, additional, previous, output, fit=None):
    if output.exists():
        raise FileExistsError(output)
    dest = output.parent/'station-paired'
    if fit:
        net, selection = train(fit, dest)
    model, data, climate, archive = checked_load(training, wp, additional)
    digest = None
    if fit:
        info = pinned(fit/'cache/manifest.json', station.MANIFEST)
        if (info['data'] != data.fingerprint or info['climate'] != model.climatology.fingerprint
                or info['terrain'] != model.static_fingerprint or info['grid'] != model.grid.fingerprint):
            raise ValueError('Wrong replay archive')
        digest = issue_all(model, data, climate, archive, wp, net, selection, dest)
    batch = collect(data, archive, climate, previous/'station-extra', dest, digest)

    def subset(index):
        return score({k: {name: x[index] for name, x in v.items()} for k, v in batch.items()})

    dates = calendar()
    results = dict(issued=ISSUED, paired_issued=digest, selected=selection if fit else None,
                   independent=False, scientific_acceptance=False, archive=archive.manifest['hourly_sha256'],
                   pressure_qc=archive.manifest['pressure_qc'], station_qc=archive.manifest['station_qc'],
                   dates=[t.isoformat() for t in dates], pooled=score(batch),
                   by_lead={str(h): subset((slice(None), i)) for i, h in enumerate(LEADS[1:])},
                   seasons={s: subset([i for i, t in enumerate(dates) if t.month in ms])
                            for s, ms in SEASONS.items()})
    data.verify()
    model.climatology.verify_sources()
    atomic_json(output, results)
    print('Final', sha256(output), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for key in ('training', 'wp', 'additional', 'previous', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--fit', type=Path)
    run(**vars(parser.parse_args()))
