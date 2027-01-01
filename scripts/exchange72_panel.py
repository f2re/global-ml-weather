"""Select an IGRA replication cohort disjoint from STRATA72 and extra training."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil

import numpy as np

from global_weather.pipeline.io import local_path, read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import FORMAT
from scripts.exchange72_calendar import PLAN
from scripts.net72_fetch import _batch, LIMITS
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_panel import _inventory, _recovered, _retry_identity, _url, exclusions, seal


def select(stations, blocked):
    cells = {}
    for row in sorted(stations, key=lambda x: x['id']):
        site = row['id']
        if site in blocked or site[2] != 'M' or row['first_year'] <= 2005 or row['last_year'] != 2026:
            continue
        igra.station_url(site)
        cell = min(11, int((row['latitude']+90)//15)), min(23, int((row['longitude']+180)//15))
        cells.setdefault(cell, site)
    ordered = [cells[k] for k in sorted(cells)]
    if not ordered:
        raise ValueError('No eligible sites')
    sites = [ordered[i] for i in np.linspace(0, len(ordered)-1, min(48, len(ordered)), dtype=int)]
    return dict(ids=sites, cells=len(ordered))


def identity(net, plan=PLAN):
    cfg = read_json(plan)
    old = pinned(PLAN.parent/'strata72/roster.json', cfg['strata_roster'])
    if any(old[k] != v for k, v in exclusions(net).items()):
        raise ValueError('STRATA72 exclusions changed')
    if plan != PLAN:
        from scripts.high72_calendar import PLAN as HIGH
        if plan != HIGH:
            raise ValueError('Unknown replication plan')
        prior = pinned(PLAN.parent/'exchange72/roster.json', cfg['exchange_roster'])
        extra = pinned(PLAN.parent/'exchange72/extra_roster.json',
                       pinned(PLAN.parent/'exchange72/extra.json', cfg['extra_index'])['roster'])
        if any(prior[k] != v for k, v in identity(net).items()):
            raise ValueError('EXCHANGE72 exclusions changed')
        return dict(plan=sha256(plan), previous=cfg['exchange_roster'], inventory=old['inventory'],
                    excluded=sorted(set(prior['ids'] + prior['excluded'] + extra['ids'])))
    return dict(plan=sha256(PLAN), previous=cfg['strata_roster'], inventory=old['inventory'],
                excluded=sorted(set(old['ids']+old['excluded'])))


def validate_sites(root, net, digest, plan=PLAN):
    parent = root/'fresh'
    index = pinned(parent/'holdout/index.json', digest)
    frozen = pinned(parent/'roster.json', index['roster'])
    meta = identity(net, plan)
    sites = frozen['ids']
    if (any(frozen[k] != v for k, v in meta.items()) or index['plan'] != meta['plan']
            or not sites or len(sites) != min(48, frozen['cells']) or len(set(sites)) != len(sites)
            or set(sites) & set(meta['excluded'])
            or set(index['sources']) | set(index['absent']) != set(sites)):
        raise ValueError('Changed withheld panel')
    return sites


def retry(root, net, plan, expected, *, network=False):
    """Recheck the immutable first attempt, charge only missing sites to the residual budget."""
    if not network:
        raise ValueError('Explicit network authorization required')
    parent = root/'fresh'
    folder = parent/'holdout'
    with (parent/'lock').open('a') as lock, ThreadPoolExecutor(max_workers=2) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = pinned(folder/'index.json', expected)
        validate_sites(root, net, expected, plan)
        meta = _retry_identity(parent, original, expected)
        if meta['limit'] + meta['base_charged'] != read_json(plan)['budget']['igra_bytes']:
            raise ValueError('Wrong retry budget')
        ledger = local_path(parent, 'retry-ledger.json')
        book = read_json(ledger) if ledger.exists() else dict(**meta, records={})
        if any(book[k] != v for k, v in meta.items()):
            raise ValueError('Changed retry limits')
        _inventory(folder, original['absent'], book['records'], partial=True)
        jobs = [(s+'.zip', s, _url(s), LIMITS['y2d']) for s in original['absent']]
        _batch(folder, jobs, book, ledger, pool)
        updated = _recovered(parent, original, book, meta)
        if _retry_identity(parent, original, expected) != meta:
            raise ValueError('Changed parent during download')
        print('Sources', len(updated['sources']), 'absent', len(updated['absent']), 'charged',
              meta['base_charged']+sum(r['charged'] for r in book['records'].values()))
        print('Recovered', seal(folder/'recovered.json', updated), flush=True)


def acquire(root, net, upper, *, network, plan=PLAN):
    if not network:
        raise ValueError('Network permission required')
    limit = read_json(plan)['budget']['igra_bytes']
    if limit != 500_000_000 or shutil.disk_usage(root).free < 2**30+limit:
        raise ValueError('Budget unavailable')
    meta = identity(net, plan)
    inventory = local_path(upper, 'igra2-station-list.txt')
    if sha256(inventory) != meta['inventory']:
        raise ValueError('Inventory changed')
    chosen = select(igra.station_inventory(inventory), set(meta['excluded']))
    parent = root/'fresh'
    folder = parent/'holdout'
    folder.mkdir(parents=True, exist_ok=True)
    with (parent/'lock').open('a') as lock, ThreadPoolExecutor(max_workers=4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roster = seal(parent/'roster.json', dict(**meta, **chosen))
        print('Roster', roster, 'cells', chosen['cells'], 'sites', len(chosen['ids']), flush=True)
        journal = parent/'ledger.json'
        info = dict(plan=meta['plan'], roster=roster, limit=limit)
        book = read_json(journal) if journal.exists() else dict(**info, records={})
        fmt = read_json(net/'igra-ledger.json')['records']['igra-format.txt']['receipt']
        src = net/'igra-format.txt'
        if (fmt['sha256'] != FORMAT or fmt['url'] != igra.FORMAT_URL or sha256(src) != FORMAT
                or any(book[k] != v for k, v in info.items()) or sha256(inventory) != meta['inventory']):
            raise ValueError('Changed acquisition identity')
        if not (folder/'format.txt').exists():
            (folder/'format.txt').hardlink_to(src)
        if sha256(folder/'format.txt') != FORMAT:
            raise ValueError('Unexpected IGRA format')
        sites = chosen['ids']
        _inventory(folder, sites, book['records'], partial=True)
        _batch(folder, [(s+'.zip', s, _url(s), LIMITS['y2d']) for s in sites], book, journal, pool)
        sources, absent = _inventory(folder, sites, book['records'])
        if not sources:
            raise ValueError('No archives')
        digest = seal(folder/'index.json', dict(**info, format=fmt, sources=sources, absent=absent))
        validate_sites(root, net, digest, plan)
        print('Sources', len(sources), 'absent', len(absent), 'charged', sum(x['charged'] for x in book['records'].values()))
        print('Fresh', digest)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'net', 'upper'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    parser.add_argument('--high72', action='store_true')
    parser.add_argument('--retry')
    args = vars(parser.parse_args())
    expected = args.pop('retry')
    if args.pop('high72'):
        from scripts.high72_calendar import PLAN as HIGH
        args['plan'] = HIGH
    if expected:
        retry(args['root'], args['net'], args.get('plan', PLAN), expected, network=args['network'])
    else:
        acquire(**args)
