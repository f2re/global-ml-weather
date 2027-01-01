"""Download disjoint IGRA development and verification cohorts and positive-lead GFS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import read_json, atomic_json, sha256
from global_weather.providers.http import download
from global_weather.providers.igra import BASE, FORMAT_URL, station_url
from scripts.aviation_archive import FORMAT
from scripts.gfs_subset import main as gfs

PLAN = Path('experiments/measured-profile-scale/season72.json')


def calendar(plan):
    dates = list(map(utc, plan['issues']))
    if (len(dates) != 8 or any((b-a).total_seconds() < 84*3600 for a,b in zip(dates, dates[1:]))
            or any(t.year != 2026 or t.hour not in (0, 12) for t in dates)):
        raise ValueError('Invalid cycle dates')
    return dates


def acquire(root, upper, role):
    plan = read_json(PLAN)
    if shutil.disk_usage(root).free < 45*2**30:
        raise RuntimeError('Insufficient storage')
    if role == 'gfs':
        return gfs(root/'gfs', plan=PLAN, cycles=calendar(plan))
    ids = plan['holdout'] + plan['training_extra']
    if len(ids)!=len(set(ids)) or any((upper/(s+'-data.txt.zip')).exists() for s in ids):
        raise ValueError('Station overlap')
    dest = root/role
    dest.mkdir(exist_ok=False)
    fmt = download(FORMAT_URL, dest/'format.txt', network=True, max_bytes=200000, attempts=1)
    if fmt['sha256'] != FORMAT:
        raise ValueError('IGRA format changed')

    def fetch(site):
        training = role == 'training_extra'
        url = station_url(site) if training else BASE+'data/data-y2d/'+site+'-data-beg2026.txt.zip'
        try:
            r = download(url, dest/(site+'.zip'), network=True,
                         max_bytes=180000000 if training else 10000000, attempts=1)
        except ValueError as e:
            return site, {'error':str(e.__cause__ or e)}
        return site, r

    meta = dict(sources={}, absent={}, format=fmt, plan=sha256(PLAN))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for site, item in pool.map(fetch, plan[role]):
            meta['absent' if 'error' in item else 'sources'][site] = item
            print(site,item.get('bytes', item.get('error')),flush=True)
    atomic_json(dest/'index.json',meta)
    if not meta['sources']:
        raise ValueError('No usable IGRA archive')
    print('Index', sha256(dest/'index.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('upper',type=Path)
    p.add_argument('role',choices=['gfs','training_extra','holdout'])
    p.add_argument('--network',action='store_true',required=True)
    args = p.parse_args()
    acquire(args.root,args.upper,args.role)
