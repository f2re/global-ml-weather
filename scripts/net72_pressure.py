"""Measured IGRA surface pressure for NET72 development target masks only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import _blocks, FORMAT, HOUR
from scripts.net72_fetch import CANONICAL, PLAN, roster

CANONICAL_SHA = '05705e9ba2fcf69a8c5c4b6bc82299bf9388a86a8b33be094f3551772ce8eccb'
SURFACE = re.compile(rb'^[123]1[^\n]*', re.MULTILINE)


def _check(path, expected):
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f'Changed pressure source {path.name}')
    return path


def _admission(row, ps):
    key = row.get('provider_message_id')
    if not key or key not in ps:
        return 'missing'
    station = row.get('station_id')
    if station and not key.startswith(f'IGRA2/{station}/'):
        raise ValueError('Target and surface belong to different stations')
    if ps[key] is None:
        return 'conflict'
    pressure = row['pressure_pa']
    if not 0 < pressure <= 120000:
        raise ValueError('Invalid target pressure in Pa')
    return 'kept' if pressure <= ps[key] else 'below'


def target_allowed(row, ps):
    """Strict target-only branch. Unknown surface pressure cannot establish support."""
    return _admission(row, ps) == 'kept'


def filter_targets(rows, ps):
    kept = []
    counts = dict(missing=0, conflict=0, below=0, kept=0)
    for row in rows:
        state = _admission(row, ps)
        counts[state] += 1
        if state == 'kept':
            kept.append(row)
    return kept, counts


def _surface(block):
    # Pressure is a coordinate. Keep its PFLAG checks even when no other
    # scalar is present and igra._level would drop the whole measurement.
    for match in SURFACE.finditer(block):
        row = match.group()
        if len(row) < 51 or row[15:16] not in (b' ', b'A', b'B'):
            continue
        pressure = int(row[9:15])
        if 1 <= pressure <= 120000:
            yield pressure


def _days(times):
    days = defaultdict(list)
    for t in times:
        if not 2005 <= t.year <= 2025:
            raise ValueError('Non-development date')
        for offset in range(-2, 5):
            days[(t + offset*24*HOUR).strftime('%Y %m %d').encode('ascii')].append(t)
    return dict(days)


def extract(job):
    site, path, expected, days = job
    pressures = {}
    audit = Counter()
    with igra._stream(_check(path, expected)) as stream:
        for year, block in _blocks(stream, site):
            if not 2005 <= year <= 2025:
                continue
            times = days.get(block[13:23])
            if not times:
                continue
            try:
                profile, _ = igra._header(block.partition(b'\n')[0].decode('ascii'))
                when = profile['launch_time'] or profile['nominal_time']
                if not when:
                    audit['untimed'] += 1
                    continue
                start = utc(when)
                if not 2005 <= start.year <= 2025 or not any(t-36*HOUR < start <= t+72*HOUR for t in times):
                    continue
                values = set(_surface(block))
            except ValueError:
                audit['malformed'] += 1
                continue
            audit['in_window'] += 1
            if not values:
                audit['no_pressure'] += 1
                continue
            key = profile['provider_message_id']
            if key in pressures:
                values.add(pressures[key])
                audit['repeated'] += 1
            pressures[key] = values.pop() if len(values) == 1 else None
    _check(path, expected)
    audit['conflict'] = sum(value is None for value in pressures.values())
    audit['known'] = len(pressures) - audit['conflict']
    return site, pressures, dict(audit)


def sources(root, old, upper, history, cfg):
    ids, excluded = roster(cfg, [])
    if (history['plan'] != sha256(PLAN) or history['excluded'] != excluded
            or history['format']['sha256'] != FORMAT or not history['sources']
            or set(history['sources']) - set(ids)):
        raise ValueError('History roster or format changed')
    previous = read_json(_check(CANONICAL, CANONICAL_SHA))
    entries = {}
    for role, folder, suffix in [('cached', upper, '-data.txt.zip'),
                                  ('extra', old/'training_extra', '.zip'),
                                  ('history', root/'history', '.zip')]:
        rows = history['sources'] if role == 'history' else previous[role]
        for site, meta in sorted(rows.items()):
            url = igra.station_url(site)
            if site in entries or site in cfg['holdout']:
                raise ValueError('Held-out or duplicated source')
            path = local_path(folder, site + suffix)
            if role == 'history' and (meta['url'] != url or path.stat().st_size != meta['bytes']):
                raise ValueError('Unexpected development archive')
            expected = meta['sha256'] if role == 'history' else meta['source']
            entries[site] = (path, expected, role)
    return entries


def run(root, old, upper, calendar_hash, history_hash):
    output = local_path(root, 'pressure.json')
    if output.exists():
        raise FileExistsError(output)
    cfg = read_json(PLAN)
    cal = read_json(_check(local_path(root, 'calendar.json'), calendar_hash))
    times = list(map(utc, cal['dates']))
    if (cal['plan'] != sha256(PLAN) or len(times) != sum(cfg['windows'].values())
            or Counter(cal['dates'].values()) != cfg['windows'] or len(set(times)) != len(times)
            or any(split != ('validation' if t.year == 2025 else 'train')
                   for t, split in zip(times, cal['dates'].values()))):
        raise ValueError('Changed training dates')
    days = _days(times)
    history = read_json(_check(local_path(root, 'history/index.json'), history_hash))
    items = sources(root, old, upper, history, cfg)
    results = {}
    audit = {}
    tasks = ((site, path, expected, days) for site, (path, expected, _) in items.items())
    with ProcessPoolExecutor(max_workers=6) as pool:
        for site, values, counts in pool.map(extract, tasks):
            if results.keys() & values.keys():
                raise ValueError('Message ID collision across stations')
            results.update(values)
            audit[site] = dict(sha256=items[site][1], role=items[site][2], counts=counts)
            print(site, counts, flush=True)
    if not any(results.values()):
        raise ValueError('No observed development surface pressures')
    atomic_json(output, dict(plan=sha256(PLAN), calendar=calendar_hash, history=history_hash,
                             canonical=CANONICAL_SHA, format=FORMAT, sites=audit, units='Pa',
                             use='development-target-mask-only', pressure=results))
    print('Pressure', len(results), sha256(output), flush=True)


def load_map(root, digest):
    data = read_json(_check(local_path(root, 'pressure.json'), digest))
    if (data['plan'] != sha256(PLAN) or data['canonical'] != CANONICAL_SHA
            or data['format'] != FORMAT or data['units'] != 'Pa'
            or data['use'] != 'development-target-mask-only'):
        raise ValueError('Incompatible observed pressure map')
    _check(local_path(root, 'calendar.json'), data['calendar'])
    _check(local_path(root, 'history/index.json'), data['history'])
    return data['pressure']


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'upper'):
        parser.add_argument(name, type=Path)
    parser.add_argument('calendar_hash')
    parser.add_argument('history_hash')
    run(**vars(parser.parse_args()))
