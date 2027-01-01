"""Freeze a third IGRA panel from inventory metadata before any Y2D requests."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil

import numpy as np

from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import FORMAT
from scripts.net72_external import PANEL, validate_sites as external_sites
from scripts import net72_fetch
from scripts.net72_fetch import BLOCK, LIMITS, PLAN as NET, _batch
from scripts.prepare_qc_retraining import pinned

PLAN = NET.with_name('strata72.json')
SIZE = 48


def exclusions(net):
    """Include non-IGRA identifiers in the exclusion set, never in a download URL."""
    prior = read_json(PANEL)
    listing = pinned(net/'independent-final.json', prior['roster_sha'])
    cache_sha = read_json(PLAN)['cache']
    cache = pinned(net/'cache/manifest.json', cache_sha)
    if cache['config'] != sha256(NET) or cache['test_read'] is not False:
        raise ValueError('Unexpected NET72 development manifest')
    cfg = read_json(NET)
    blocked = set(listing['excluded'] + listing['ids'] + cfg['holdout'] + cfg['new_sites'] + external_sites(net))
    for window in cache['windows']:
        blocked.update(window['input_sites'])
        blocked.update(window['target_sites'])
    return dict(plan=sha256(PLAN), inventory=listing['inventory'], previous=prior['roster_sha'],
                cache=cache_sha, excluded=sorted(blocked))


def select(stations, excluded):
    blocked = set(excluded)
    cells = {}
    for row in sorted(stations, key=lambda x: x['id']):
        site = row['id']
        if site in blocked or site[2] != 'M' or row['first_year'] > 2005 or row['last_year'] != 2026:
            continue
        igra.station_url(site)
        key = (min(11, int((row['latitude']+90)//15)), min(23, int((row['longitude']+180)//15)))
        cells.setdefault(key, site)
    ordered = [cells[k] for k in sorted(cells)]
    if len(ordered) < SIZE or len(set(ordered)) != len(ordered):
        raise ValueError('Insufficient distinct eligible IGRA cells')
    return dict(ids=[ordered[i] for i in np.linspace(0, len(ordered)-1, SIZE, dtype=int)],
                eligible_cells=len(ordered))


def validate_sites(root, net, *, recovered=False):
    """Recheck the roster identity, index binding and cohort exclusions offline."""
    parent = root/'fresh'
    index = read_json(parent/'holdout/index.json')
    frozen = pinned(parent/'roster.json', index['roster'])
    meta = exclusions(net)
    sites = frozen['ids']
    if (any(frozen[k] != v for k, v in meta.items()) or index['plan'] != meta['plan']
            or len(sites) != SIZE or len(set(sites)) != SIZE or set(sites).intersection(meta['excluded'])
            or set(index['sources']) & set(index['absent'])
            or set(index['sources']) | set(index['absent']) != set(sites)):
        raise ValueError('Mismatched STRATA72 panel')
    for site in sites:
        igra.station_url(site)
    if recovered:
        child = read_json(parent/'holdout/recovered.json')
        identity = _retry_identity(parent, index, child['parent'])
        book = read_json(parent/'retry-ledger.json')
        if child != _recovered(parent, index, book, identity):
            raise ValueError('Mismatched recovered panel')
    return sites


def seal(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError('Changed sealed panel metadata')
    else:
        atomic_json(path, data)
    return sha256(path)


def _url(site):
    igra.station_url(site)
    return igra.BASE+f'data/data-y2d/{site}-data-beg2026.txt.zip'


def _inventory(folder, sites, records, *, partial=False):
    """Check charges and archived receipts without decoding meteorological values."""
    keys = {s+'.zip' for s in sites}
    if not set(records) <= keys or (not partial and set(records) != keys):
        raise ValueError('Unexpected ledger sites')
    sources, absent = {}, {}
    for key, row in records.items():
        site = key[:-4]
        amount = row['charged']
        if type(amount) is not int or not 0 <= amount <= LIMITS['y2d'] + BLOCK:
            raise ValueError('Invalid IGRA charge')
        if 'receipt' in row:
            path = local_path(folder, key)
            receipt = net72_fetch.download(_url(site), path, network=False, max_bytes=LIMITS['y2d'])
            if row != dict(charged=receipt['bytes'], receipt=receipt):
                raise ValueError('Inconsistent IGRA receipt or charge')
            sources[site] = receipt
        elif 'pending' in row and partial:
            if row != dict(pending=True, charged=LIMITS['y2d']+BLOCK):
                raise ValueError('Invalid pending reservation')
        else:
            error = row.get('error')
            if (not isinstance(error, str) or set(row) != {'charged', 'error'}
                    or amount != (0 if error.startswith('HTTP Error ') or error == 'Insufficient remaining budget'
                                  else LIMITS['y2d']+BLOCK)):
                raise ValueError('Unsettled or quarantined IGRA archive')
            absent[site] = error
    return sources, absent


def _retry_identity(parent, index, expected):
    folder = parent/'holdout'
    if sha256(folder/'index.json') != expected or not index['absent']:
        raise ValueError('Changed original index or no missing sites')
    ledger = parent/'ledger.json'
    original = read_json(ledger)
    records = original['records']
    sites = set(index['sources']) | set(index['absent'])
    limit = read_json(PLAN)['budget']['igra_bytes']
    if (limit != 500_000_000 or index['limit'] != limit or index['format']['sha256'] != FORMAT
            or sha256(local_path(folder, 'format.txt')) != FORMAT
            or any(original[k] != index[k] for k in ('plan', 'roster', 'limit'))
            or _inventory(folder, sites, records) != (index['sources'], index['absent'])):
        raise ValueError('Original ledger does not match sealed index')
    spent = sum(r['charged'] for r in records.values())
    if spent >= limit:
        raise ValueError('No remaining IGRA quota')
    return dict(plan=index['plan'], roster=index['roster'], parent=expected, ledger=sha256(ledger),
                base_charged=spent, limit=limit-spent)


def _recovered(parent, index, book, identity):
    if (any(book[k] != v for k, v in identity.items())
            or sum(x['charged'] for x in book['records'].values()) > identity['limit']):
        raise ValueError('Invalid retry ledger')
    sources, absent = _inventory(parent/'holdout', index['absent'], book['records'])
    return dict(index, parent=identity['parent'], sources={**index['sources'], **sources}, absent=absent)


def _retry(root, net, selection, expected, pool):
    parent = root/'fresh'
    folder = parent/'holdout'
    original = pinned(folder/'index.json', expected)
    if read_json(parent/'roster.json') != selection or validate_sites(root, net) != selection['ids']:
        raise ValueError('Changed roster before retry')
    identity = _retry_identity(parent, original, expected)
    journal = local_path(parent, 'retry-ledger.json')
    target = local_path(folder, 'recovered.json')
    if target.exists():
        validate_sites(root, net, recovered=True)
        print('Recovered', sha256(target), flush=True)
        return
    book = read_json(journal) if journal.exists() else dict(**identity, records={})
    if any(book[k] != v for k, v in identity.items()):
        raise ValueError('Changed IGRA retry identity')
    missing = original['absent']
    _inventory(folder, missing, book['records'], partial=True)
    jobs = [(s+'.zip', s, _url(s), LIMITS['y2d']) for s in missing]
    _batch(folder, jobs, book, journal, pool)
    if identity != _retry_identity(parent, original, expected) or read_json(parent/'roster.json') != selection:
        raise ValueError('Original panel changed during retry')
    child = _recovered(parent, original, book, identity)
    digest = seal(target, child)
    spent = identity['base_charged'] + sum(x['charged'] for x in book['records'].values())
    print('Sources', len(child['sources']), 'absent', len(child['absent']), 'charged', spent)
    print('Recovered', digest, flush=True)


def acquire(root, net, upper, *, network, retry=None):
    if not network:
        raise ValueError('Explicit --network required')
    limit = read_json(PLAN)['budget']['igra_bytes']
    if type(limit) is not int or limit != 500_000_000:
        raise ValueError('Unregistered IGRA quota')
    if shutil.disk_usage(root).free < limit + 2**30:
        raise RuntimeError('Insufficient space for IGRA panel')
    meta = exclusions(net)
    inventory = local_path(upper, 'igra2-station-list.txt')
    if sha256(inventory) != meta['inventory']:
        raise ValueError('Changed IGRA inventory')
    chosen = select(igra.station_inventory(inventory), meta['excluded'])
    if sha256(inventory) != meta['inventory']:
        raise ValueError('IGRA inventory changed while reading')
    sites = chosen['ids']
    fmt = read_json(net/'igra-ledger.json')['records']['igra-format.txt']['receipt']
    source = local_path(net, 'igra-format.txt')
    if fmt['sha256'] != FORMAT or fmt['url'] != igra.FORMAT_URL or sha256(source) != FORMAT:
        raise ValueError('Unverified IGRA format')
    parent = local_path(root, 'fresh')
    parent.mkdir(exist_ok=True)
    folder = local_path(parent, 'holdout')
    folder.mkdir(exist_ok=True)
    with local_path(parent, 'lock').open('a') as lock, ThreadPoolExecutor(max_workers=4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if retry is not None:
            return _retry(root, net, dict(**meta, **chosen), retry, pool)
        frozen = seal(parent/'roster.json', dict(**meta, **chosen))
        print('Roster', frozen, 'cells', chosen['eligible_cells'], 'selected', len(sites), flush=True)
        identity = dict(plan=meta['plan'], roster=frozen, limit=limit)
        journal = local_path(parent, 'ledger.json')
        book = read_json(journal) if journal.exists() else dict(**identity, records={})
        if any(book[k] != v for k, v in identity.items()):
            raise ValueError('Changed panel ledger identity')
        records = book['records']
        if (set(records) - {s+'.zip' for s in sites}
                or any(type(r['charged']) is not int or not 0 <= r['charged'] <= LIMITS['y2d'] + BLOCK
                       for r in records.values())):
            raise ValueError('Invalid IGRA ledger')
        dest = local_path(folder, 'format.txt')
        if not dest.exists():
            dest.hardlink_to(source)
        if sha256(dest) != FORMAT or dest.stat().st_size != fmt['bytes']:
            raise ValueError('Changed format snapshot')
        jobs = [(s+'.zip', s, _url(s), LIMITS['y2d']) for s in sites]
        _batch(folder, jobs, book, journal, pool)
        sources, absent = {}, {}
        for site in sites:
            row = records[site+'.zip']
            if 'receipt' in row:
                sources[site] = row['receipt']
            else:
                absent[site] = row['error']
        if not sources:
            raise ValueError('No fresh IGRA archives available')
        index = dict(**identity, format=fmt, sources=sources, absent=absent)
        digest = seal(folder/'index.json', index)
        print('Sources', len(sources), 'absent', len(absent), 'charged', sum(r['charged'] for r in records.values()))
        print('Fresh', digest, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'upper'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--retry', metavar='ORIGINAL_INDEX_SHA256')
    parser.add_argument('--network', action='store_true', required=True)
    acquire(**vars(parser.parse_args()))
