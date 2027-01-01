"""Reserve disjoint out-of-network soundings for geographic replication only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil

from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import FORMAT
from scripts.net72_calendar import PLAN
from scripts.net72_fetch import _batch, LIMITS, roster
from scripts.prepare_qc_retraining import pinned

PANEL = PLAN.with_name('net72-external.json')


def validate_sites(root):
    cfg = read_json(PLAN)
    plan = read_json(PANEL)
    listing = pinned(root/'independent-final.json', plan['roster_sha'])
    sites = plan['holdout']
    roster(dict(new_sites=sites), cfg['new_sites'])
    # The exclusion list also contains GHCNh-only IDs with hyphens, never URL inputs.
    if set(sites).intersection(listing['excluded']):
        raise ValueError('Station belongs to an earlier cohort')
    if (plan['parent'] != sha256(PLAN) or listing['plan'] != plan['parent']
            or listing['ids'] != sites or len(sites) != 48):
        raise ValueError('Unregistered external panel')
    return sites


def acquire(root):
    sites = validate_sites(root)
    previous = read_json(root/'igra-ledger.json')
    budget = read_json(PLAN)['budget']['igra_bytes']
    if (previous['plan'] != sha256(PLAN) or previous['limit'] != budget
            or not (root/'history/index.json').is_file()
            or any('pending' in r for r in previous['records'].values())
            or shutil.disk_usage(root).free < 20*2**30):
        raise ValueError('Unsealed inputs or insufficient space')
    left = budget - sum(r['charged'] for r in previous['records'].values())
    if left < 500000000:
        raise ValueError('Not enough remaining IGRA quota')
    parent = root/'external'
    folder = parent/'holdout'
    folder.mkdir(exist_ok=True, parents=True)
    lock = parent/'ledger.json'
    meta = dict(plan=sha256(PANEL), limit=500000000, inputs=sha256(root/'igra-ledger.json'))
    with (parent/'lock').open('a') as f, ThreadPoolExecutor(max_workers=4) as pool:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        book = read_json(lock) if lock.exists() else dict(**meta, records={})
        if any(book[k] != meta[k] for k in meta):
            raise ValueError('Changed external ledger')
        fmt = previous['records']['igra-format.txt']['receipt']
        if not (folder/'format.txt').exists():
            (folder/'format.txt').hardlink_to(root/'igra-format.txt')
        if sha256(folder/'format.txt') != FORMAT or fmt['sha256'] != FORMAT:
            raise ValueError('Invalid IGRA format snapshot')
        jobs = [(s+'.zip', s, igra.BASE+f'data/data-y2d/{s}-data-beg2026.txt.zip', LIMITS['y2d'])
                for s in sites]
        _batch(folder, jobs, book, lock, pool)
        index = dict(**meta, format=fmt, sources={}, absent={})
        for s in sites:
            r = book['records'][s+'.zip']
            if 'receipt' in r:
                index['sources'][s] = r['receipt']
            else:
                index['absent'][s] = r['error']
        if not index['sources']:
            raise ValueError('No geographic replication available')
        target = folder/'index.json'
        if target.exists() and read_json(target) != index:
            raise ValueError('Changed geographic inventory')
        if not target.exists():
            atomic_json(target, index)
        print('External', len(index['sources']), sha256(target))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    acquire(parser.parse_args().root)
