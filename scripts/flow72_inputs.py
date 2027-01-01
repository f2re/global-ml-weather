"""Build target-free FLOW72 analyses with one frozen input roster on all nine dates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, local_path, read_arrays, read_json, sha256
from scripts.energy_issuance import HOUR, checked_load, stamp, validate_history
from scripts.flow72_calendar import PLAN, schedule
from scripts.flow72_surface import MANIFEST
from scripts.flow72_validate import NET, revision
from scripts.net72_external import validate_sites
from scripts.net72_inputs import check_context, counts, extra, unique
from scripts.net72_sync import restage
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay
from scripts.score_wind_extremes import verified
from scripts.season72_prepare import analysis


def surface_history(root, index, t):
    name = t.strftime('%Y%m%dT%H.npz')
    if index['coverage'][name]['issue'] != t.isoformat():
        raise ValueError('Date mismatch in station window')
    raw = read_arrays(verified(local_path(root/'surface', name), index['files'][name]))
    x, m = raw['values'], raw['mask']
    if x.shape != (12, 241, 6) or m.shape != x.shape or m.dtype != bool:
        raise ValueError('Invalid station array')
    return x, m


def compare_station(x, mask, previous, *, revised=None):
    old, valid = previous
    shared = mask & valid
    different = shared & (x != old)
    mismatch = int(different.sum())
    if not shared.any() or (different if revised is None else different[:, ~revised]).any():
        raise ValueError('Inconsistent measurements in common station bins')
    return dict(overlap=int(shared.sum()), added=int((mask & ~valid).sum()),
                removed=int((~mask & valid).sum()), mismatched=mismatch)


@torch.no_grad()
def build(root, net, old, train, wp, add, surface, *, plan=PLAN, calendar=schedule, supplemental=None):
    if torch.cuda.is_available():
        raise ValueError('CPU-only preprocessing required')
    cfg, parent = read_json(plan), read_json(NET)
    dates, _ = calendar(cfg)
    held = set(parent['holdout']+validate_sites(net))
    stations = pinned(root/'surface/index.json', surface)
    if (stations['parent'] != MANIFEST or stations['historical_receipts'] is not False
            or held.intersection(stations['ordered_ids']) or stations['assumed_latency_minutes'] != 60
            or stations['quarantine_sha256'] != sha256(root/'surface/quarantine.ndjson')):
        raise ValueError('Changed station axis or QC')
    if supplemental is not None:
        from scripts.high72_calendar import PLAN as HIGH
        from scripts.high72_stations import extra_wind
        extension = pinned(root/'stations/index.json', supplemental)
        ids = {s['id'] for s in extension['stations']}
        if (plan != HIGH or ids & (held | set(stations['ordered_ids']))
                or extension['plan'] != sha256(HIGH) or not ids):
            raise ValueError('Invalid extension roster')
    out = root/'initial'
    out.mkdir()
    sources = restage(net, out, dates, parent)
    if len(sources) != 94 or held.intersection(sources):
        raise ValueError('Unexpected IGRA cohort')
    print('Input archives', len(sources), flush=True)
    ctx = checked_load(train, wp, add)
    model, data, climate, archive = ctx
    info = check_context(ctx, parent, net, old)
    if stations['ordered_ids'] != [s['id'] for s in data.surface.manifest['stations']]:
        raise ValueError('Wrong station order')
    replay = Replay(data, archive)
    revised = None
    if supplemental is not None:
        # The older replay and the refreshed annual files are distinct archive editions.
        parent_sources = {Path(r['path']).name: r['sha256'] for r in
                          pinned(add/'surface/dataset.json', MANIFEST)['sources']}
        if parent_sources.keys() != stations['sources'].keys():
            raise ValueError('Different original station roster')
        revised = np.array([stations['sources'].get(name) != parent_sources.get(name)
                            for site in stations['ordered_ids'] for name in [f'GHCNh_{site}_2026.psv']])
    cases = {}
    for t in dates:
        key = stamp(t, 'both')
        x, mask = surface_history(root, stations, t)
        agreement = compare_station(x, mask, replay.history.history(t), revised=revised) if t.month < 10 else None
        rows = extra(out, 'y2d', sources, t)
        unique(rows, held)
        inputs = admitted_profiles(rows, parent['max_inputs'], policy=model.physical_policy)
        validate_history(x, mask, inputs, t)
        a, updates = analysis(model, data, climate, t, x, mask, inputs)
        folder = out/key
        folder.mkdir()
        with (folder/'analysis.pt').open('xb') as f:
            torch.save(a, f)
        change = {}
        if supplemental is not None:
            extra_data = extra_wind(root, supplemental, t)
            wide, stats = analysis(model, data, climate, t, x, mask, inputs, wind_extra=extra_data)
            expected = extension['coverage'][t.isoformat()]['eligible']
            diff = wide['delta'] - a['delta']
            if (stats['stations'] != updates['stations'] + expected or not torch.isfinite(diff).all()
                    or diff[..., [0, 1, 4]].count_nonzero() or (not expected and diff.count_nonzero())
                    or not torch.equal(a['state'], wide['state'])):
                raise ValueError('Non-wind change or wrong station count')
            with (folder/'wide.pt').open('xb') as f:
                torch.save(wide, f)
            change.update(wide=sha256(folder/'wide.pt'), wide_updates=stats, added=expected,
                          max_change_ms=float(diff[..., 2:4].norm(dim=-1).max()))
        fields = [_climate_frame(model, t+i*HOUR) for i in range(0, 73, 3)]
        raw = np.stack([np.where(f.profile_variable_mask.numpy(), f.profiles.numpy(), np.nan) for f in fields])
        np.save(folder/'noaa.npy', raw, allow_pickle=False)
        cases[key] = dict(**change, **counts(inputs), updates=updates, innovations=a['counts'],
                          station_values=int(mask.sum()), station_agreement=agreement,
                          field=sha256(folder/'analysis.pt'), noaa=sha256(folder/'noaa.npy'))
        print(key, len(cases[key]['sites']), len(inputs), int(mask.sum()), agreement, flush=True)
    if supplemental is not None and not any(v['max_change_ms'] for v in cases.values()):
        raise ValueError('Supplemental stations have no effect on analysis')
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(out/'index.json', dict(plan=sha256(plan), commit=revision(), parent=info,
                **({} if supplemental is None else {'supplemental': supplemental}),
                surface=surface, pack=sha256(out/'pack-y2d/index.json'), cases=cases, test_read=False))
    print('Initial', sha256(out/'index.json'))


if __name__ == '__main__':

    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'net', 'old', 'train', 'wp', 'add'):
        parser.add_argument(key, type=Path)
    parser.add_argument('surface')
    parser.add_argument('--supplemental')
    args = vars(parser.parse_args())
    if args['supplemental'] is not None:
        from scripts import high72_calendar
        args.update(plan=high72_calendar.PLAN, calendar=high72_calendar.schedule)
    build(**args)
