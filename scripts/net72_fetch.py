"""Acquire NET72 IGRA inputs. No model, decoding of values or verification labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
from urllib.error import HTTPError
from zipfile import BadZipFile

from global_weather.pipeline.io import atomic_json, digest, local_path, read_json, sha256
from global_weather.providers import igra
from global_weather.providers.http import download
from scripts.aviation_archive import FORMAT
from scripts.season72_fetch import PLAN as PREVIOUS

PLAN = PREVIOUS.with_name('net72.json')
CANONICAL = PREVIOUS.with_suffix('') / 'canonical.json'
BLOCK = 256 * 1024  # The HTTP reader detects overflow after reading one block.
LIMITS = {'y2d': 10_000_000, 'history': igra.MAX_SOURCE}


def roster(cfg, extra):
    prior = read_json(PREVIOUS)
    canonical = read_json(CANONICAL)
    banned = set(prior['holdout'] + prior['training_extra']) | set(canonical['cached']) | set(canonical['extra'])
    for items in (extra, cfg.get('existing_sites', []), cfg.get('holdout', [])):
        if not isinstance(items, list):
            raise ValueError('Expected an array of excluded station IDs')
        for site in items:
            igra.station_url(site)
            banned.add(site)
    sites = cfg['new_sites']
    if not isinstance(sites, list) or not sites:
        raise ValueError('Missing new IGRA sites')
    for site in sites:
        igra.station_url(site)
    if len(set(sites)) != len(sites) or banned.intersection(sites):
        raise ValueError('Repeated, existing or held-out IGRA site')
    return sites, digest(sorted(banned))


def _fetch(job):
    path, site, url, limit = job
    try:
        receipt = download(url, path, network=True, max_bytes=limit, attempts=1)
    except ValueError as err:
        # The no-redirect downloader does not read HTTP error bodies.
        spent = 0 if isinstance(err.__cause__, HTTPError) else limit + BLOCK
        return dict(error=str(err.__cause__ or err), charged=spent)
    return _validate(path, site, receipt)


def _validate(path, site, receipt):
    if site:
        try:
            with igra._stream(path) as stream:
                if not stream.readline(129).startswith(('#' + site + ' ').encode('ascii')):
                    raise ValueError('Station mismatch')
        except (BadZipFile, ValueError, OSError, NotImplementedError) as exc:
            return dict(error=str(exc), charged=receipt['bytes'], quarantine=receipt)
    return dict(receipt=receipt, charged=receipt['bytes'])


def _batch(root, jobs, book, journal, pool):
    """Reserve one batch atomically before network I/O, settle successful reads by size."""
    records = book['records']
    while jobs:
        available = book['limit'] - sum(v['charged'] for v in records.values())
        if available < 0:
            raise ValueError('Invalid IGRA ledger')
        batch = {}
        while jobs and len(batch) < 4:
            key, site, url, limit = jobs[0]
            path = local_path(root, key)
            if key in records:
                row = records[key]
                if 'pending' in row:
                    if path.exists():
                        cached = download(url, path, network=False, max_bytes=limit)
                        row.update(_validate(path, site, cached))
                    else:
                        row['error'] = 'Interrupted, maximum reservation retained'
                    del row['pending']
                    atomic_json(journal, book)
                if 'receipt' in row and download(url, path, network=False, max_bytes=limit) != row['receipt']:
                    raise ValueError('Changed archived receipt')
            elif available >= limit + BLOCK:
                records[key] = dict(pending=True, charged=limit + BLOCK)
                batch[key] = path, site, url, limit
                available -= limit + BLOCK
            elif batch:
                break
            else:
                records[key] = dict(error='Insufficient remaining budget', charged=0)
            jobs.pop(0)
        atomic_json(journal, book)
        for key, row in zip(batch, pool.map(_fetch, batch.values())):
            records[key] = row
            atomic_json(journal, book)
            print(key, row.get('error', row['charged']), flush=True)


def acquire(root, *, network, roster_file=None):
    if not network:
        raise ValueError('Explicit --network required')
    cfg = read_json(PLAN)
    sites, excluded = roster(cfg, read_json(roster_file) if roster_file else [])
    limit = cfg['budget']['igra_bytes']
    if type(limit) is not int or limit <= 0:
        raise ValueError('Invalid IGRA budget')
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('No symlinks in acquisition path')
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < limit + 10 * 2**30:
        raise RuntimeError('Insufficient free space')
    journal = root / 'igra-ledger.json'
    identity = dict(plan=sha256(PLAN), excluded=excluded, limit=limit)
    with local_path(root, 'igra.lock').open('a') as lock, ThreadPoolExecutor(max_workers=4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        book = read_json(journal) if journal.exists() else dict(**identity, records={})
        if any(book[k] != v for k, v in identity.items()):
            raise ValueError('IGRA plan or exclusion roster changed')
        _batch(root, [('igra-format.txt', None, igra.FORMAT_URL, 200000)], book, journal, pool)
        fmt = book['records']['igra-format.txt'].get('receipt')
        if not fmt or fmt['sha256'] != FORMAT:
            raise ValueError('Unverified IGRA format')
        empty = []
        for role, ceiling in LIMITS.items():
            dest = local_path(root, role)
            dest.mkdir(exist_ok=True)
            if not (dest / 'format.txt').exists():
                (dest / 'format.txt').hardlink_to(root / 'igra-format.txt')
            if local_path(dest, 'format.txt').stat().st_size != fmt['bytes'] or sha256(dest / 'format.txt') != FORMAT:
                raise ValueError('Changed format snapshot')
            jobs = [(f'{role}/{s}.zip', s, igra.station_url(s) if role == 'history' else
                     igra.BASE + f'data/data-y2d/{s}-data-beg2026.txt.zip', ceiling) for s in sites]
            _batch(root, jobs, book, journal, pool)
            meta = dict(**identity, format=fmt, sources={}, absent={})
            for site in sites:
                rec = book['records'][f'{role}/{site}.zip']
                if 'receipt' in rec:
                    meta['sources'][site] = rec['receipt']
                else:
                    meta['absent'][site] = rec['error']
            index = dest / 'index.json'
            if index.exists() and read_json(index) != meta:
                raise ValueError('Sealed IGRA index changed')
            if not index.exists():
                atomic_json(index, meta)
            print(role, len(meta['sources']), sha256(index), flush=True)
            if not meta['sources']:
                empty.append(role)
        if empty:
            raise ValueError(f'No usable archives in {empty}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--roster', dest='roster_file', type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    acquire(**vars(parser.parse_args()))
