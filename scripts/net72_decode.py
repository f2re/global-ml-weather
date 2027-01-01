"""Prepare disjoint, checksum-bound observation slices as IGRA receipts arrive."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import sleep

from global_weather.observation_identity import observation_identity
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import _blocks, FORMAT, HOUR
from scripts.net72_calendar import PLAN
from scripts.net72_fetch import roster
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_history import LEVELS

COLUMNS = ('provider', 'profile_id', 'provider_message_id', 'observation_id', 'station_id',
           'latitude', 'longitude', 'pressure_pa', 'observed_at', 'available_at', 'variable',
           'units', 'value', 'valid', 'time_basis', 'sequence')


def sparse_records(block, meta):
    """Decode original QC and sequence, normalizing only measured levels on our pressure axis."""
    lines = block.splitlines()
    p, _ = igra._header(lines[0].decode('ascii'))
    if not (p['launch_time'] or p['nominal_time']):
        raise ValueError('No profile time')
    indices = []
    sequence = 0
    for raw in lines[1:]:
        x = igra._level(raw.decode('ascii'), p['launch_time'] is not None)
        if x is not None:
            if x['pressure_pa'] in LEVELS:
                p['levels'].append(x)
                indices.append(sequence)
            sequence += 1
    if not indices:
        return []
    rows = igra.normalized_records(p, acquired_at=meta['acquired_at'],
                                   archive_sha256=meta['sha256'], format_sha256=FORMAT)
    for r in rows:
        r['sequence'] = indices[r['sequence']]
        del r['observation_id']
        r['observation_id'] = observation_identity(r)
    return rows


def classify(t, r, training):
    when = utc(r['observed_at'])
    ready = utc(r['available_at'])
    if ready < when:
        raise ValueError('Invalid measurement latency')
    if t-12*HOUR < when <= ready <= t:
        return 'inputs'
    if training and t < when <= t+72*HOUR:
        return 'targets'
    return None


def extract(root, role, times, site, meta):
    src = verified(root/role/(site+'.zip'), meta['sha256'])
    out = root/('pack-'+role)/site
    out.mkdir(exist_ok=False)
    training = role == 'history'
    expected = igra.station_url(site) if training else igra.BASE+'data/data-y2d/'+site+'-data-beg2026.txt.zip'
    if meta['url'] != expected or src.stat().st_size != meta['bytes']:
        raise ValueError('Wrong measurement source')
    days = defaultdict(list)
    for t in times:
        for d in range(-2, 5 if training else 2):
            days[(t+d*24*HOUR).strftime('%Y %m %d').encode('ascii')].append(t)
    counts = Counter()
    packs = defaultdict(list)
    with igra._stream(src) as stream:
        for year, block in _blocks(stream, site):
            if (year == 2026) == training:
                continue
            options = days.get(block[13:23])
            if not options:
                continue
            try:
                p, _ = igra._header(block.split(b'\n', 1)[0].decode('ascii'))
                start = utc(p['launch_time'] or p['nominal_time'])
                candidates = [t for t in options if t-36*HOUR < start <= (t+72*HOUR if training else t)]
                if not candidates:
                    continue
                rows = sparse_records(block, meta)
            except (ValueError, TypeError) as exc:
                counts['quarantine '+str(exc)[:80]] += 1
                continue
            for r in rows:
                if r['valid']:
                    for t in candidates:
                        kind = classify(t, r, training)
                        if kind:
                            counts[kind] += 1
                            packs[t].append(tuple(r[k] for k in COLUMNS))
    hashes = {}
    for t, rows in packs.items():
        path = out/t.strftime('%Y%m%dT%H.gz')
        with path.open('xb') as file:
            file.write(gzip.compress(json.dumps(rows, separators=(',', ':')).encode(), 1, mtime=0))
        hashes[path.name] = sha256(path)
    verified(src, meta['sha256'])
    return dict(source=meta['sha256'], counts=dict(counts), files=hashes)


def run(root, lock, role):
    cfg = read_json(PLAN)
    cal = pinned(root/'calendar.json', lock)
    if cal['plan'] != sha256(PLAN):
        raise ValueError('Unregistered calendar')
    times = list(map(utc, cal['dates'] if role == 'history' else cal['issue']))
    sites, excluded = roster(cfg, [])
    out = root/('pack-'+role)
    out.mkdir(exist_ok=False)
    scheduled, done = {}, {}
    index = root/role/'index.json'
    with ProcessPoolExecutor(max_workers=6) as workers:
        while True:
            sealed = index.is_file()
            book = read_json(root/'igra-ledger.json')
            if book['plan'] != sha256(PLAN) or book['excluded'] != excluded:
                raise ValueError('Mismatched roster')
            for s in sites:
                r = book['records'].get(role+'/'+s+'.zip', {}).get('receipt')
                if r and s not in scheduled:
                    scheduled[s] = workers.submit(extract, root, role, times, s, r)
            for s, job in scheduled.items():
                if s not in done and job.done():
                    done[s] = job.result()
                    print(s, len(done), done[s]['counts'], flush=True)
            if sealed and len(done) == len(scheduled):
                break
            sleep(3)
    meta = read_json(index)
    if (not done or meta['format']['sha256'] != FORMAT or meta['plan'] != sha256(PLAN)
            or meta['excluded'] != excluded or set(done) != set(meta['sources'])
            or any(r['source'] != meta['sources'][s]['sha256'] for s, r in done.items())):
        raise ValueError('Source inventory differs from staged sites')
    atomic_json(out/'index.json', dict(plan=sha256(PLAN), calendar=lock, sources=sha256(index),
                                      columns=COLUMNS, sites=done))
    print('Packed', role, len(done), sha256(out/'index.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('lock')
    parser.add_argument('role', choices=['history', 'y2d'])
    run(**vars(parser.parse_args()))
