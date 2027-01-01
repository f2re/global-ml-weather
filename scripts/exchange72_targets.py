"""EXCHANGE72. Add independent IGRA supervision to the sealed NET72 train windows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import fcntl
import gzip
import json
import math
from pathlib import Path
import shutil

import numpy as np

from global_weather.joint_forecast_physics import G0
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observations import utc
from global_weather.pipeline.io import local_path, read_json, sha256
from global_weather.profile_physics import _collocation, parse_policy
from global_weather.providers import igra
from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import FORMAT, HOUR
from scripts.net72_decode import COLUMNS, classify, extract
from scripts.net72_fetch import BLOCK, LIMITS, PLAN as NET, _batch
from scripts.net72_inputs import extra, CALENDAR
from scripts.net72_pressure import _days, extract as pressure_extract, filter_targets
from scripts.net72_train import validate_archive
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import PLAN as POLICY
from scripts.score_wind_extremes import verified
from scripts.season72_history import LEVELS
from scripts.strata72_panel import exclusions, seal

PLAN = NET.with_name('exchange72.json')
VARIABLES = ('u', 'v', 'geopotential')
LIMIT = 360


def select(stations, excluded):
    """Choose one fixed station per 15-degree cell before seeing any values."""
    cells = {}
    for x in sorted(stations, key=lambda r: r['id']):
        s, lat, lon = x['id'], x['latitude'], x['longitude']
        if (s in excluded or s[2] != 'M' or not 25 <= abs(lat) <= 65
                or x['first_year'] > 2005 or x['last_year'] < 2024):
            continue
        igra.station_url(s)
        cells.setdefault((math.floor(lat/15), min(11, math.floor(lon/15))), s)
    rng = np.random.default_rng(461)
    sides = [[s for (lat, _), s in sorted(cells.items()) if (lat < 0) == south]
             for south in (False, True)]
    for side in sides:
        rng.shuffle(side)
    chosen = []
    while any(sides) and len(chosen) < 32:
        for side in sides:
            if side and len(chosen) < 32:
                chosen.append(side.pop())
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError('Missing or duplicated IGRA selection')
    return chosen


def roster(net, upper, strata, cfg):
    old = pinned(strata/'fresh/roster.json', cfg['strata_roster'])
    if any(old[k] != v for k, v in exclusions(net).items()):
        raise ValueError('Altered prior exclusions')
    inventory = verified(upper/'igra2-station-list.txt', old['inventory'])
    blocked = set(old['excluded'] + old['ids'])
    chosen = select(igra.station_inventory(inventory), blocked)
    verified(inventory, old['inventory'])
    return dict(plan=sha256(PLAN), strata=cfg['strata_roster'], inventory=old['inventory'],
                excluded=sorted(blocked), ids=chosen)


def acquire(out, selection, limit):
    if type(limit) is not int or not 0 < limit <= 1_400_000_000 or shutil.disk_usage(out).free < limit+4*2**30:
        raise ValueError('Insufficient space or invalid history allowance')
    frozen = seal(out/'roster.json', selection)
    identity = dict(plan=selection['plan'], roster=frozen, limit=limit)
    journal = local_path(out, 'ledger.json')
    book = read_json(journal) if journal.exists() else dict(**identity, records={})
    sites = selection['ids']
    maximum = LIMITS['history']
    jobs = [(s+'.zip', s, igra.station_url(s), maximum) for s in sites]
    if (any(book[k] != v for k, v in identity.items())
            or set(book['records']) - {job[0] for job in jobs}
            or any(type(r['charged']) is not int or not 0 <= r['charged'] <= maximum+BLOCK
                   or ('pending' in r and r['charged'] != maximum+BLOCK)
                   for r in book['records'].values())):
        raise ValueError('Changed IGRA reservation')
    folder = local_path(out, 'history')
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        _batch(folder, jobs, book, journal, pool)
    sources, absent = {}, {}
    for s in sites:
        row = book['records'][s+'.zip']
        if 'receipt' in row:
            if row['charged'] != row['receipt']['bytes']:
                raise ValueError('Changed IGRA size')
            sources[s] = row['receipt']
        else:
            absent[s] = row['error']
    if not sources:
        raise ValueError('No additional history')
    return dict(**identity, ledger=sha256(journal), sources=sources, absent=absent,
                charged=sum(r['charged'] for r in book['records'].values()))


def decode(job):
    out, dates, s, receipt = job
    pack = extract(out, 'history', dates, s, receipt)
    _, pressure, counts = pressure_extract((s, out/'history'/(s+'.zip'), receipt['sha256'], _days(dates)))
    return s, pack, pressure, counts


def vectors(rows, issue):
    """Drop ambiguous components. Group by launch, exact time, pressure and position."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['variable'] not in VARIABLES or not r['valid']:
            continue
        key = _collocation(r)
        if key and issue+3*HOUR <= key[2] <= issue+72*HOUR and key[3] in LEVELS:
            groups[key][r['variable']].append(r)
    result = []
    for g in groups.values():
        if len(g['u']) == len(g['v']) == 1:
            result.append([g['u'][0], g['v'][0], *(g['geopotential'] if len(g['geopotential']) == 1 else [])])
    return sorted(result, key=lambda v: (utc(v[0]['observed_at']), v[0]['station_id'],
                                         v[0]['pressure_pa'], v[0]['observation_id']))


def sample(groups):
    # Never select on observed speed. Preserve the co-located vertical coordinate.
    if len(groups) <= LIMIT:
        return groups
    return [groups[i] for i in np.linspace(0, len(groups)-1, LIMIT, dtype=int)]


def counts(groups):
    n, events, high = len(groups), 0, 0
    for u, v, *z in groups:
        events += math.hypot(u['value'], v['value']) >= 30
        high += bool(z) and z[0]['value']/G0 > 25000
    return dict(vectors=n, events=events, above_25km=high)


def stage(out, net, selection, train, cfg):
    archive = pinned(net/'cache/manifest.json', cfg['cache'])
    validate_archive(archive, read_json(NET))
    if (archive['config'] != sha256(NET) or archive['calendar'] != CALENDAR or archive['test_read'] is not False):
        raise ValueError('Changed training archive')
    dates = [utc(w['issue']) for w in archive['windows'] if w['split'] == 'train']
    verified(net/'igra-format.txt', FORMAT)
    policy_sha = read_json(POLICY)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', policy_sha)['physical_policy'])
    info = acquire(out, selection, cfg['budget']['history_bytes'])
    print('History', len(info['sources']), 'charged', info['charged'], flush=True)
    store = local_path(out, 'targets')
    store.mkdir()
    local_path(out, 'pack-history').mkdir()
    packs, ps, audit = {}, {}, {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = [(out, dates, s, r) for s, r in info['sources'].items()]
        for s, pack, data, qc in pool.map(decode, jobs):
            if data.keys() & ps.keys():
                raise ValueError('Cross-station pressure collision')
            packs[s] = pack
            ps.update(data)
            audit[s] = dict(pressure=qc, decoding=pack['counts'])
            print('Decoded', s, pack['counts'].get('targets', 0), flush=True)
    windows, available, total = {}, Counter(), Counter()
    leads = {h: Counter() for h in range(3, 73, 3)}
    for t in dates:
        candidates = [r for r in extra(out, 'history', packs, t) if classify(t, r, True) == 'targets']
        retained, pressure_qc = filter_targets(candidates, ps)
        valid = admitted_profiles(retained, len(retained), policy=policy) if retained else []
        all_vectors = vectors(valid, t)
        groups = sample(all_vectors)
        available.update(counts(all_vectors))
        total.update(counts(groups))
        for v in groups:
            h = 3*math.ceil((utc(v[0]['observed_at'])-t)/(3*HOUR))
            leads[h].update(counts([v]))
        payload = [[*[r[k] for k in COLUMNS], ps[r['provider_message_id']]] for vec in groups for r in vec]
        file = store/t.strftime('%Y%m%dT%H.gz')
        with file.open('xb') as f:
            f.write(gzip.compress(json.dumps(payload, allow_nan=False).encode(), compresslevel=1, mtime=0))
        windows[t.isoformat()] = dict(sha256=sha256(file), coverage=counts(groups),
                                      available=counts(all_vectors), pressure_qc=pressure_qc)
    if not total['events']:
        raise ValueError('No additional measured extreme winds')
    index = dict(**info, format=FORMAT, columns=list(COLUMNS), cache=cfg['cache'], policy=policy_sha,
                 test_read=False, use='train_targets_only', available=dict(available), totals=dict(total),
                 by_lead={str(h): dict(counts([]), **n) for h, n in leads.items()}, windows=windows, audit=audit)
    return seal(out/'index.json', index)


def read_extra(root, digest):
    """Load train-only labels from the pinned manifest. No inputs or validation targets."""
    cfg = read_json(PLAN)
    out = local_path(root, 'extra')
    index = pinned(local_path(out, 'index.json'), digest)
    selection = pinned(local_path(out, 'roster.json'), index['roster'])
    sites = set(index['sources'])
    if (index['plan'] != sha256(PLAN) or selection['plan'] != index['plan']
            or selection['strata'] != cfg['strata_roster'] or index['cache'] != cfg['cache']
            or index['format'] != FORMAT or index['policy'] != read_json(POLICY)['config_sha256']
            or tuple(index['columns']) != COLUMNS or index['test_read'] is not False
            or index['use'] != 'train_targets_only' or sites & set(selection['excluded'])
            or not sites or sites & set(index['absent']) or sites | set(index['absent']) != set(selection['ids'])
            or index['charged'] > cfg['budget']['history_bytes']):
        raise ValueError('Invalid extra target manifest')
    result, totals = {}, Counter()
    for issue, meta in index['windows'].items():
        t = utc(issue)
        calendar_check(t, 'train', historical=True)
        path = local_path(out, 'targets/'+t.strftime('%Y%m%dT%H.gz'))
        with gzip.open(verified(path, meta['sha256'])) as f:
            values = json.load(f)
        rows = [dict(zip(COLUMNS, v[:-1], strict=True)) for v in values]
        pressure = [v[-1] for v in values]
        groups = vectors(rows, t)
        if (t in result or len(groups) > LIMIT or counts(groups) != meta['coverage']
                or [r for vec in groups for r in vec] != rows
                or len({r['observation_id'] for r in rows}) != len(rows)
                or any(r['station_id'] not in sites or not 0 < r['pressure_pa'] <= p <= 120000
                       or not r['provider_message_id'].startswith('IGRA2/'+r['station_id']+'/')
                       for r, p in zip(rows, pressure, strict=True))):
            raise ValueError('Invalid training labels')
        totals.update(counts(groups))
        result[t] = rows, pressure
    if len(result) != read_json(NET)['windows']['train'] or dict(totals) != index['totals']:
        raise ValueError('Incomplete additional targets')
    return result


def run(root, net, upper, strata, train, *, network):
    if not network:
        raise ValueError('Explicit --network required')
    cfg = read_json(PLAN)
    selection = roster(net, upper, strata, cfg)
    out = local_path(root, 'extra')
    out.mkdir(exist_ok=True)
    with local_path(out, 'lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = local_path(out, 'index.json')
        digest = sha256(file) if file.exists() else stage(out, net, selection, train, cfg)
        if read_json(local_path(out, 'roster.json')) != selection:
            raise ValueError('Changed training roster')
        read_extra(root, digest)
        print('Totals', read_json(file)['totals'])
        print('Targets', digest, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'upper', 'strata', 'train'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    run(**vars(parser.parse_args()))
