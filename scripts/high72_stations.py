"""Acquire independent WMO station reports for the HIGH72 wind analysis."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil

import numpy as np

from global_weather import observation_data as native
from global_weather import station_pressure_qc as pressure
from global_weather import station_variable_qc as scalars
from global_weather.observations import utc
from global_weather.pipeline.io import local_path, read_arrays, read_json, sha256, write_arrays
from global_weather.providers import ghcnh, igra
from global_weather.providers.http import download
from scripts.exchange72_panel import identity
from scripts.flow72_surface import HOUR, MANIFEST, WARMUP, history
from scripts.high72_calendar import PLAN, schedule
from scripts.net72_fetch import BLOCK, _batch
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_panel import seal

LIMIT = 2_500_000_000
PER_FILE = 25_000_000
TRAIN = (2023, 2024)
YEARS = (*TRAIN, 2026)
MIN_HOURS = 30


def checked(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('Unexpected link in station paths')
    return path


def select(rows, blocked):
    """One WMO identity per ten-degree cell, independent of measured weather."""
    cells = {}
    for row in sorted(rows, key=lambda x: x['id']):
        s, lat, lon = row['id'], row['latitude'], row['longitude']
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError('Invalid inventory coordinates')
        if (s in blocked or s[2] != 'M' or row['first_year'] >= 2005 or row['last_year'] != 2026):
            continue
        igra.station_url(s)
        cell = min(17, int((lat+90)//10)), min(35, int((lon+180)//10))
        cells.setdefault(cell, s)
    rng = np.random.default_rng(461)
    sides = [[s for (i, _), s in sorted(cells.items()) if (i < 9) == south] for south in (False, True)]
    for side in sides:
        rng.shuffle(side)
    ids = []
    while any(sides) and len(ids) < 100:
        for side in sides:
            if side and len(ids) < 100:
                ids.append(side.pop())
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Missing or ambiguous station roster')
    return ids


def roster(net, upper, exchange):
    historical = PLAN.parent/'exchange72'
    meta = identity(checked(net))
    blocked = set(meta['excluded'])
    parents = {}
    for remote, local in [('fresh/roster.json', 'roster.json'), ('extra/roster.json', 'extra_roster.json'),
                          ('surface/index.json', 'surface.json')]:
        parents[remote] = sha256(local_path(historical, local))
        parent = pinned(local_path(checked(exchange), remote), parents[remote])
        if local == 'surface.json':
            blocked.update(parent['ordered_ids'])
        elif parent['inventory'] == meta['inventory']:
            blocked.update(parent['excluded'] + parent['ids'])
        else:
            raise ValueError('Changed station inventory')
    catalog = verified(local_path(checked(upper), 'igra2-station-list.txt'), meta['inventory'])
    ids = select(igra.station_inventory(catalog), blocked)
    verified(catalog, meta['inventory'])
    return dict(ids=ids, excluded=sorted(blocked), inventory=meta['inventory'], parents=parents,
                plan=sha256(PLAN), years=list(YEARS))


def filename(site, year):
    return f'GHCNh_{site}_{year}.psv'


def requests(sites):
    return [(filename(s, y), None, ghcnh.station_url(s, y), PER_FILE) for s in sites for y in YEARS]


def charges(book, keys):
    total = 0
    for key, item in book['records'].items():
        n = item['charged']
        if (key not in keys or type(n) is not int or not 0 <= n <= PER_FILE + BLOCK
                or ('receipt' in item and n != item['receipt']['bytes'])
                or ('pending' in item and n != PER_FILE + BLOCK)
                or ('receipt' not in item and 'pending' not in item and 'error' not in item)):
            raise ValueError('Invalid GHCNh receipt or charge')
        total += n
    if total > LIMIT:
        raise ValueError('GHCNh budget exceeded')
    return total


def fetch(root, net, upper, exchange, *, network):
    if not network:
        raise ValueError('Network permission required')
    if read_json(PLAN)['budget']['station_bytes'] != LIMIT or shutil.disk_usage(root).free < LIMIT+2**30:
        raise ValueError('Wrong GHCNh budget or insufficient disk space')
    selection = roster(net, upper, exchange)
    folder = local_path(checked(root), 'stations')
    annual = local_path(folder, 'annual')
    annual.mkdir(parents=True, exist_ok=True)
    with local_path(folder, 'lock').open('a') as lock, ThreadPoolExecutor(max_workers=4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = dict(roster=seal(local_path(folder, 'roster.json'), selection),
                    plan=sha256(PLAN), limit=LIMIT, ceiling=PER_FILE)
        ledger = local_path(folder, 'ledger.json')
        book = read_json(ledger) if ledger.exists() else dict(**info, records={})
        if any(book[k] != v for k, v in info.items()):
            raise ValueError('Changed GHCNh reservation')
        jobs = requests(selection['ids'])
        keys = {job[0] for job in jobs}
        charges(book, keys)
        _batch(annual, jobs, book, ledger, pool)
        total = charges(book, keys)
        records = book['records']
        if (set(records) != keys or any('pending' in r for r in records.values())
                or not any('receipt' in r for r in records.values())):
            raise ValueError('No completed GHCNh batch')
        digest = seal(local_path(folder, 'downloads.json'), dict(**info, ledger=sha256(ledger), charged=total))
        print('Downloads', digest, flush=True)


def monthly(site, records):
    """Paired hourly GHCNh means from train only. Leave unsupported months masked."""
    start, stop = native.EXTENDED_START, native.EXTENDED_TRAIN_END
    hours = (stop-start)//HOUR
    coords, seen, pairs = None, set(), []
    for r in records:
        if r['variable'] not in ('u10', 'v10'):
            continue
        observed = utc(r['observed_at'])
        if not start <= observed < stop:
            raise ValueError('Station normal outside training years')
        valid = native._checked(r, start, hours)
        if valid is None:
            continue
        station, hour, channel, ready, _ = valid
        point = r['latitude'], r['longitude']
        if station != site or r['revision'] != 0 or ready-observed != HOUR:
            raise ValueError('Invalid training identity or latency')
        if not hour or ready >= stop:
            continue
        if coords is not None and point != coords:
            raise ValueError('Station identity or geometry changed')
        coords = point
        if r['observation_id'] in seen:
            raise ValueError('Conflicting GHCNh observation')
        seen.add(r['observation_id'])
        pairs.append((r, hour, channel-2))
    qc = Counter()
    quarantine = list(scalars.screen_station((r for r, _, _ in pairs), qc))
    rejected = {e['record']['observation_id'] for e in quarantine}
    sums = np.zeros((hours, 2))
    n = np.zeros_like(sums, dtype=np.int32)
    for r, hour, j in pairs:
        if r['observation_id'] not in rejected:
            sums[hour, j] += r['value']
            n[hour, j] += 1
    valid = np.flatnonzero((n > 0).all(1))
    months = [(start+int(i)*HOUR).month-1 for i in valid]
    means = np.zeros((12, 2))
    if len(valid):
        np.add.at(means, months, sums[valid] / n[valid])
    counts = np.bincount(np.asarray(months, dtype=np.int64), minlength=12)
    means /= np.maximum(counts[:, None], 1)
    return coords, means, counts, quarantine


def _one(job):
    site, files, dates = job
    start, stop = native.EXTENDED_START, native.EXTENDED_TRAIN_END
    records = (r for y in TRAIN if y in files for r in native._records(files[y], start, stop))
    try:
        coords, means, counts, rejected = monthly(site, records)
    except ValueError as e:
        if str(e) not in ('Station identity or geometry changed', 'Conflicting GHCNh observation',
                          'Противоречащие дубликаты GHCNh: требуется согласование источника.'):
            raise
        return None, [dict(station=site, period='train', reason=str(e))]
    if coords is None or counts.max() < MIN_HOURS:
        return None, [*rejected, dict(station=site, period='train', reason='Insufficient hourly pairs')]
    station = dict(id=site, latitude=coords[0], longitude=coords[1])
    raw = np.zeros((len(dates), 12, 6), dtype=np.float32)
    mask = np.zeros_like(raw, dtype=bool)
    for i, t in enumerate(dates):
        if 2026 not in files:
            continue
        try:
            rows = native._records(files[2026], t-(12+WARMUP)*HOUR, t-HOUR)
            x, m, _, entries = history(station, rows, t)
        except ValueError as e:
            if str(e) not in ('Station identity or geometry changed', 'Conflicting GHCNh observation',
                              'Противоречащие дубликаты GHCNh: требуется согласование источника.'):
                raise
            rejected.append(dict(station=site, issue=t.isoformat(), reason=str(e)))
            continue
        raw[i, :, 2:5] = x[:, 2:5]
        mask[i, :, 2:5] = m[:, 2:5]
        rejected.extend(dict(**e, issue=t.isoformat()) for e in entries)
    return (station, means, counts, raw, mask), rejected


def _original(folder, downloads, selection):
    reg = pinned(local_path(folder, 'downloads.json'), downloads)
    ledger = pinned(local_path(folder, 'ledger.json'), reg['ledger'])
    jobs = requests(selection['ids'])
    expected = dict(plan=sha256(PLAN), roster=sha256(local_path(folder, 'roster.json')),
                    limit=LIMIT, ceiling=PER_FILE)
    if (any(reg[k] != v or ledger[k] != v for k, v in expected.items())
            or pinned(folder/'roster.json', reg['roster']) != selection
            or set(ledger['records']) != {j[0] for j in jobs}
            or charges(ledger, {j[0] for j in jobs}) != reg['charged']):
        raise ValueError('Changed GHCNh acquisition')
    files = {s: {} for s in selection['ids']}
    for name, _, url, limit in jobs:
        r = ledger['records'][name]
        if 'pending' in r:
            raise ValueError('Unfinished GHCNh acquisition')
        if 'receipt' not in r:
            continue
        path = local_path(folder, 'annual/'+name)
        if download(url, path, network=False, max_bytes=limit) != r['receipt']:
            raise ValueError('Changed GHCNh receipt')
        _, site, year = path.stem.split('_')
        files[site][int(year)] = path
    return files


def retry_jobs(sites, records):
    """Only transient network failures that could yield a 2026 window plus training data."""
    def transient(r):
        message = r.get('error', '')
        return ('receipt' not in r and (message.startswith(('<urlopen error ', 'HTTP Error 429:',
                                                            'HTTP Error 500:', 'HTTP Error 502:',
                                                            'HTTP Error 503:', 'HTTP Error 504:'))
                                        or 'timed out' in message.lower()
                                        or 'Connection reset' in message))

    jobs = []
    for s in sites:
        options = {y: records[filename(s, y)] for y in YEARS}
        possible = {y for y, r in options.items() if 'receipt' in r or transient(r)}
        if 2026 not in possible or not possible.intersection(TRAIN):
            continue
        for job in requests([s]):
            if transient(records[job[0]]):
                jobs.append(job)
    return jobs


def _retry_manifest(folder, parent, selection):
    reg = pinned(local_path(folder, 'downloads.json'), parent)
    first = pinned(local_path(folder, 'ledger.json'), reg['ledger'])
    jobs = retry_jobs(selection['ids'], first['records'])
    return (dict(plan=sha256(PLAN), parent=parent, limit=LIMIT-reg['charged'],
                 requested=[j[0] for j in jobs], ceiling=PER_FILE), jobs)


def _reconcile(folder, info, jobs, ledger, files):
    keys = set(info['requested'])
    if set(ledger['records']) != keys or any(ledger[k] != v for k, v in info.items()):
        raise ValueError('Changed station retry ledger')
    spent = charges(ledger, keys)
    if spent > info['limit']:
        raise ValueError('Combined GHCNh budget exceeded')
    for name, _, url, ceiling in jobs:
        row = ledger['records'][name]
        if 'pending' in row:
            raise ValueError('Unfinished station retry')
        if 'receipt' in row:
            path = local_path(folder, 'retry/annual/'+name)
            _, site, year = path.stem.split('_')
            if (int(year) in files[site]
                    or download(url, path, network=False, max_bytes=ceiling) != row['receipt']):
                raise ValueError('Duplicate or altered station retry')
            files[site][int(year)] = path
    return dict(**info, ledger=sha256(local_path(folder, 'retry/ledger.json')),
                charged=LIMIT-info['limit']+spent, retry_charged=spent)


def retry(root, net, upper, exchange, parent, *, network):
    if not network:
        raise ValueError('Network permission required')
    selection = roster(net, upper, exchange)
    folder = local_path(checked(root), 'stations')
    with local_path(folder, 'lock').open('a') as lock, ThreadPoolExecutor(max_workers=2) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = _original(folder, parent, selection)
        info, jobs = _retry_manifest(folder, parent, selection)
        if shutil.disk_usage(folder).free < info['limit']+2**30:
            raise ValueError('Insufficient space for station retry')
        dest = local_path(folder, 'retry/annual')
        dest.mkdir(parents=True, exist_ok=True)
        journal = local_path(folder, 'retry/ledger.json')
        book = read_json(journal) if journal.exists() else dict(**info, records={})
        if (any(book[k] != v for k, v in info.items())
                or charges(book, set(info['requested'])) > info['limit']):
            raise ValueError('Unverified station retry reservation')
        if not jobs:
            print('Recovered', parent, flush=True)
            return
        _batch(dest, jobs.copy(), book, journal, pool)
        result = _reconcile(folder, info, jobs, book, files)
        digest = seal(local_path(folder, 'retry/downloads.json'), result)
        print('Charged', result['charged'], 'retry', result['retry_charged'], flush=True)
        print('Recovered', digest, flush=True)


def _verify_files(folder, downloads, selection):
    if sha256(local_path(folder, 'downloads.json')) == downloads:
        return _original(folder, downloads, selection)
    record = pinned(local_path(folder, 'retry/downloads.json'), downloads)
    files = _original(folder, record['parent'], selection)
    info, jobs = _retry_manifest(folder, record['parent'], selection)
    ledger = pinned(local_path(folder, 'retry/ledger.json'), record['ledger'])
    if _reconcile(folder, info, jobs, ledger, files) != record:
        raise ValueError('Changed retry accounting')
    return files


def _eligible(mask, count, t):
    month = [(t+(i-11)*HOUR).month-1 for i in range(12)]
    return (mask[..., 2:5].all(-1) & (count[month] >= MIN_HOURS)).any(0)


def _point(station):
    lat, lon = station['latitude'], station['longitude']
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError('Invalid station coordinates')
    return lat, (lon+180) % 360


def build(root, net, upper, exchange, downloads, add):
    """Build hourly wind inputs offline without changing the original station axis."""
    dates, _ = schedule(read_json(PLAN))
    selection = roster(net, upper, exchange)
    original = pinned(local_path(checked(add), 'surface/dataset.json'), MANIFEST)['stations']
    occupied = {_point(s) for s in original}
    if set(selection['ids']) & {s['id'] for s in original}:
        raise ValueError('Repeated GHCNh station')
    folder = local_path(checked(root), 'stations')
    with local_path(folder, 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = _verify_files(folder, downloads, selection)
        chosen, skipped = [], []
        jobs = [(s, paths, dates) for s, paths in files.items()]
        log = local_path(folder, 'quarantine.ndjson')
        with log.open('x') as out, ProcessPoolExecutor(max_workers=5) as pool:
            for (s, _, _), (data, rejects) in zip(jobs, pool.map(_one, jobs), strict=True):
                if data is not None and _point(data[0]) in occupied:
                    rejects.append(dict(station=s, reason='Duplicate station coordinates'))
                    data = None
                for row in rejects:
                    out.write(json.dumps(row, allow_nan=False)+'\n')
                if data is None:
                    skipped.append(s)
                else:
                    chosen.append(data)
                    occupied.add(_point(data[0]))
                print('Station', s, 'admitted', len(chosen), 'rejected', len(skipped), flush=True)
        if not chosen or _verify_files(folder, downloads, selection) != files:
            raise ValueError('No qualified stations or changed GHCNh archives')
        stations, means, counts, raw, masks = zip(*chosen, strict=True)
        n = np.stack(counts, axis=1)
        x, m = (np.stack(v, axis=2) for v in (raw, masks))
        coverage = {}
        for t, valid in zip(dates, m, strict=True):
            eligible = _eligible(valid, n, t)
            coverage[t.isoformat()] = dict(uv=int(valid[..., 2:4].all(-1).any(0).sum()),
                                           co_timed=int(valid[..., 2:5].all(-1).any(0).sum()),
                                           eligible=int(eligible.sum()),
                                           sites=[s['id'] for s, ok in zip(stations, eligible, strict=True) if ok])
        if not any(r['eligible'] for r in coverage.values()):
            raise ValueError('No co-timed wind and pressure with monthly support')
        data = local_path(folder, 'inputs.npz')
        write_arrays(data, means=np.stack(means, axis=1), counts=n, raw=x, mask=m)
        result = dict(plan=sha256(PLAN), downloads=downloads, input_sha256=sha256(data),
                      quarantine=sha256(log), stations=list(stations), skipped=skipped, coverage=coverage,
                      original=MANIFEST, pressure=pressure.POLICY, variable_qc=scalars.POLICY,
                      provider='NOAA GHCNh', assumed_latency_minutes=60, historical_receipts=False,
                      monthly_years=list(TRAIN), monthly_min_hours=MIN_HOURS, units=list(native.UNITS),
                      wind_norm='paired hourly mean in m s-1, only station analysis, no target or feedback',
                      test_targets_read=False, scientific_acceptance=False)
        print('Stations', seal(local_path(folder, 'index.json'), result), flush=True)


def extra_wind(root, digest, issue):
    """Return extra columns for a single combined station_wind_analysis.update call."""
    t = utc(issue)
    dates, _ = schedule(read_json(PLAN))
    i = dates.index(t)
    folder = local_path(checked(root), 'stations')
    record = pinned(local_path(folder, 'index.json'), digest)
    sites = record['stations']
    ids = [s['id'] for s in sites]
    if (record['plan'] != sha256(PLAN) or record['test_targets_read'] is not False
            or record['original'] != MANIFEST or record['monthly_years'] != list(TRAIN)
            or record['monthly_min_hours'] != MIN_HOURS or record['pressure'] != pressure.POLICY
            or record['variable_qc'] != scalars.POLICY or not sites or len(set(ids)) != len(ids)
            or len({_point(s) for s in sites}) != len(ids)):
        raise ValueError('Changed HIGH72 station analysis')
    data = read_arrays(verified(local_path(folder, 'inputs.npz'), record['input_sha256']))
    raw, mask, means, counts = (data[k] for k in ('raw', 'mask', 'means', 'counts'))
    if (raw.shape != (len(dates), 12, len(ids), 6) or mask.shape != raw.shape or mask.dtype != bool
            or counts.shape != (12, len(ids)) or means.shape != (*counts.shape, 2)
            or not np.isfinite(raw[mask]).all() or not np.isfinite(means).all() or (counts < 0).any()
            or mask[..., [0, 1, 5]].any()):
        raise ValueError('Invalid station analysis arrays')
    coords = np.array([(s['latitude'], s['longitude']) for s in sites])
    normal = np.zeros_like(raw[i], dtype=np.float64)
    supported = np.zeros_like(mask[i])
    month = [(t+(j-11)*HOUR).month-1 for j in range(12)]
    normal[..., 2:4] = means[month]
    supported[..., 2:4] = (counts[month] >= MIN_HOURS)[..., None]
    admitted = [s for s, ok in zip(ids, _eligible(mask[i], counts, t), strict=True) if ok]
    if admitted != record['coverage'][t.isoformat()]['sites']:
        raise ValueError('Invalid station coverage')
    return coords, raw[i], mask[i], normal, supported


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'upper', 'exchange'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--network', action='store_true')
    parser.add_argument('--fetch-only', action='store_true')
    parser.add_argument('--retry')
    parser.add_argument('--downloads')
    parser.add_argument('--add', type=Path)
    args = parser.parse_args()
    if args.fetch_only and not (args.downloads or args.add or args.retry):
        fetch(args.root, args.net, args.upper, args.exchange, network=args.network)
    elif args.retry and not (args.fetch_only or args.downloads or args.add):
        retry(args.root, args.net, args.upper, args.exchange, args.retry, network=args.network)
    elif not (args.network or args.fetch_only or args.retry) and args.downloads and args.add:
        build(args.root, args.net, args.upper, args.exchange, args.downloads, args.add)
    else:
        parser.error('Choose --network --fetch-only, --network --retry SHA, or --downloads SHA --add PATH')
