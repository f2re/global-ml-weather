"""Stage fixed 2005–22 development windows only. No access to verification labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import json
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256, write_arrays
from global_weather.providers import igra
from global_weather.providers.http import download
from global_weather.vertical import PRESSURE_HPA
from scripts.aviation_archive import FORMAT, HOUR, _blocks
from scripts.aviation_archive_station import decode_year
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN

STATIONS = 'a3887bb5ff101aef56372196f89a423721260c332d8a57167ff478dac85c2d72'
SURFACE = '8300baad481d94ae3a8f1ab36b319914430392bce4691e75e4f921cdd2932a91'
LEVELS = frozenset(int(x)*100 for x in PRESSURE_HPA)


def times():
    cfg = read_json(PLAN)
    start, end = cfg['history_years']
    return [utc(f'{year}-{day}T06:00:00Z') for year in range(start,end+1) for day in cfg['train_days']]


def surface(root, axis, inventory):
    stations = pinned(axis/'dataset.json',STATIONS)['stations']
    sources = pinned(inventory/'surface.json',SURFACE)['surface']
    out = root/'historic-surface'
    out.mkdir(exist_ok=False)
    manifests = {}
    for year in sorted({t.year for t in times()}):
        start = utc(f'{year}-01-01T00:00:00Z')
        ids = [i for i,s in enumerate(stations) if f"GHCNh_{s['id']}_{year}.psv" in sources]
        x, m, ready, qc = decode_year([stations[i] for i in ids],sources,year,workers=6)
        rows = {}
        for t in times():
            if t.year != year:
                continue
            h = (t-start)//HOUR
            hours = np.r_[h-11:h+1, h+3:h+73:3]
            values = np.zeros((36,len(stations),6),np.float32)
            valid = np.zeros(values.shape,bool)
            values[:,ids] = x[hours,:,:6]
            valid[:,ids] = m[hours,:,:6]
            valid[:12,ids] &= ready[hours[:12],:,:6] <= 3600*h
            if not valid[:12].any() or not valid[12:].any():
                raise ValueError(f'Missing measured stations at {t}')
            path = out/t.strftime('%Y%m%d.npz')
            write_arrays(path, values=np.where(valid,values,0.),mask=valid)
            rows[path.name] = dict(sha256=sha256(path), inputs=int(valid[:12].sum()),
                                   targets=int(valid[12:].sum()), stations=int(valid[:12].any((0,2)).sum()))
        manifests[str(year)] = dict(files=rows, qc=qc, sites=len(ids))
        print(year,len(ids),sum(s['targets'] for s in rows.values()),flush=True)
    atomic_json(out/'index.json',dict(axis=STATIONS,surface=SURFACE,years=manifests,plan=sha256(PLAN)))
    print('Sealed',sha256(out/'index.json'))


def process(job):
    site,path,out = job
    receipt = download(igra.station_url(site),path,network=False,max_bytes=igra.MAX_SOURCE)
    # Select complete original blocks before decoding. Keep sequence numbers unchanged.
    selected = {}
    for t in times():
        for d in range(-1,4):
            selected[(t+24*d*HOUR).strftime('%Y %m %d').encode('ascii')] = t
    counts = Counter()
    target = out/(site+'.jsonl.gz')
    with (igra._stream(path) as stream, target.open('xb') as raw,
          gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=2) as gz,
          io.TextIOWrapper(gz, encoding='utf-8', newline='\n') as dest):
        for year, block in _blocks(stream,site):
            t = selected.get(block[13:23])
            if t is None:
                continue
            lines = block.splitlines()
            p,_ = igra._header(lines[0].decode('ascii'))
            if not (p['launch_time'] or p['nominal_time']):
                counts['unknown_time'] += 1
                continue
            for line in lines[1:]:
                s = line.decode('ascii')
                if igra._unlocated_surface_wind(s):
                    counts['unlocated'] += 1
                    continue
                level = igra._level(s,p['launch_time'] is not None)
                if level is not None:
                    p['levels'].append(level)
            if not p['levels']:
                continue
            try:
                records = igra.normalized_records(p,acquired_at=receipt['acquired_at'],
                                                 archive_sha256=receipt['sha256'],format_sha256=FORMAT)
            except ValueError as e:
                counts['excluded '+str(e)[:90]] += 1
                continue
            pack = []
            for r in records:
                if not r['valid'] or r['pressure_pa'] not in LEVELS:
                    continue
                obs = utc(r['observed_at'])
                if t-12*HOUR < obs <= t and utc(r['available_at']) <= t:
                    counts['input'] += 1
                elif t < obs <= t+72*HOUR:
                    counts['target'] += 1
                else:
                    continue
                pack.append({k:r[k] for k in ('provider','profile_id','provider_message_id','observation_id',
                    'station_id','latitude','longitude','pressure_pa','observed_at','available_at','variable',
                    'units','value','valid')})
            if pack:
                dest.write(json.dumps([t.isoformat(),pack],separators=(',',':'))+'\n')
    return site,dict(source=receipt, sha256=sha256(target),counts=dict(counts))


def upper(root, cache, role):
    plan = read_json(PLAN)
    if role == 'cached':
        paths = {p.name[:11]:p for p in cache.glob('*-data.txt.zip')}
        if len(paths)!=63 or sha256(cache/'igra2-data-format.txt') != FORMAT:
            raise ValueError('Changed IGRA inventory')
    else:
        folder = root/'training_extra'
        meta = read_json(folder/'index.json')
        if meta['plan']!=sha256(PLAN) or meta['format']['sha256']!=FORMAT:
            raise ValueError('Unregistered extra data')
        paths = {s:folder/(s+'.zip') for s,r in meta['sources'].items() if r['bytes']<=igra.MAX_SOURCE}
        if not paths or not set(paths).issubset(plan['training_extra']):
            raise ValueError('No extra station within the reader limit')
    if set(paths).intersection(plan['holdout']):
        raise ValueError('Holdout leakage')
    out = root/role
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = {}
        for s,info in pool.map(process,[(s,p,out) for s,p in sorted(paths.items())]):
            results[s]=info
            print(s,info['counts'],flush=True)
    atomic_json(out/'index.json',dict(sites=results,plan=sha256(PLAN)))
    print('Sealed',sha256(out/'index.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    sub = p.add_subparsers(dest='role',required=True)
    a = sub.add_parser('surface')
    a.add_argument('axis',type=Path)
    a.add_argument('inventory',type=Path)
    for name in ('cached','extra'):
        sub.add_parser(name).add_argument('cache',type=Path)
    args = p.parse_args()
    if args.role=='surface':
        surface(args.root,args.axis,args.inventory)
    else:
        upper(args.root,args.cache,args.role)
