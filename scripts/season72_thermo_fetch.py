"""Supplement the wind comparison with other variables from the very same GRIB objects."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil

from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from scripts.energy_issuance import stamp
from scripts.gfs_match import _inventory
from scripts.gfs_subset import LEVELS, ORIGIN, fetch
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN, calendar


def spans(raw, t, lead):
    rows = [line.split(':') for line in raw.decode('ascii').splitlines()]
    levels = {f'{p} mb' for p in LEVELS}
    wanted = {(x,p) for p in levels for x in ('HGT','TMP')}
    wanted.update(('SPFH',f'{p} mb') for p in LEVELS if p>=300)
    found, ranges = set(), []
    for row,after in zip(rows,rows[1:]):
        key = row[3],row[4]
        if key not in wanted:
            continue
        if key in found or row[2]!=t.strftime('d=%Y%m%d%H') or row[5]!=f'{lead} hour fcst':
            raise ValueError('Invalid scalar inventory')
        found.add(key)
        start,stop = int(row[1]),int(after[1])
        if start>=stop or (ranges and start<ranges[-1][1]):
            raise ValueError('Invalid GRIB boundaries')
        if ranges and start==ranges[-1][1]:
            ranges[-1]=(ranges[-1][0],stop)
        else:
            ranges.append((start,stop))
    if found!=wanted:
        raise ValueError('Incomplete scalar file')
    return ranges


def acquire(folder,t,h,wind,ledger):
    key = stamp(t,'both')
    url = ORIGIN+t.strftime('/gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.1p00')+f'.f{h:03d}'
    if url!=wind['url']:
        raise ValueError('Unexpected reference URL')
    path = folder/key/f'f{h:03d}.grib2'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        r = read_json(receipt)
        if r['url']!=url or r['etag']!=wind['etag'] or r['sha256']!=sha256(path):
            raise ValueError('Changed scalar files')
        return key,r
    raw,_,_ = fetch(url+'.idx',ledger)
    if hashlib.sha256(raw).hexdigest()!=wind['index_sha256']:
        raise ValueError('Index has changed')
    ranges = spans(raw,t,h)
    chunks = []
    for span in ranges:
        part,modified,etag = fetch(url,ledger,span)
        if (modified!=wind['last_modified'] or etag!=wind['etag'] or not part.startswith(b'GRIB')
                or not part.endswith(b'7777')):
            raise ValueError('Mixed file versions or invalid messages')
        chunks.append(part)
    if shutil.disk_usage(folder).free < 10*2**30:
        raise RuntimeError('Insufficient disk space')
    blob = b''.join(chunks)
    with path.open('xb') as f:
        f.write(blob)
    r = dict(wind,sha256=sha256(path),bytes=len(blob),ranges=ranges,
             retrieved=datetime.now(timezone.utc).isoformat())
    atomic_json(receipt,r)
    return key,r


def run(root, parent, *, plan=PLAN, cycles=None):
    cfg = read_json(plan)
    data = root/'gfs'
    ref = pinned(data/'index.json',parent)
    folder = root/'thermo'
    folder.mkdir(exist_ok=True)
    if (folder/'index.json').exists():
        raise FileExistsError('Already sealed')
    budget = cfg['budget']['gfs_bytes']-2**20
    for file in (data/'reserved.txt',folder/'reserved.txt'):
        if file.exists():
            budget -= sum(map(int,file.read_text().split()))
    ledger = dict(path=folder/'reserved.txt',remaining=budget)
    dates = list(calendar(cfg) if cycles is None else cycles)
    if not dates or len(dates) != len(ref) or {stamp(t,'both') for t in dates} != set(ref):
        raise ValueError('Missing or unexpected GFS cycles')
    cycles = {}
    for t in dates:
        key = stamp(t,'both')
        m = ref[key]
        rows = pinned(local_path(data,m['path']),m['sha256'])
        cycles[t] = _inventory(rows,t)
        (folder/key).mkdir(exist_ok=True)
    blocks = {k:[] for k in ref}
    with ThreadPoolExecutor(max_workers=20) as pool:
        jobs = [pool.submit(acquire,folder,t,h,entries[h],ledger)
                for h in range(3,73,3) for t,entries in cycles.items()]
        try:
            for i,f in enumerate(as_completed(jobs)):
                key,r = f.result()
                blocks[key].append(r)
                if i%12==0:
                    print(i+1,key,r['lead_hours'],ledger['remaining'],flush=True)
        except BaseException:
            for f in jobs:
                f.cancel()
            raise
    index = {}
    for t in cycles:
        key = stamp(t,'both')
        if sorted(r['lead_hours'] for r in blocks[key]) != list(range(3,73,3)):
            raise ValueError('Incomplete GFS cycle')
        path = folder/key/'manifest.json'
        atomic_json(path,dict(product='GFS',issue=t.strftime('%Y-%m-%dT%H:00:00Z'),
                              files=sorted(blocks[key],key=lambda x:x['lead_hours'])))
        index[key] = dict(path=str(path.relative_to(folder)),sha256=sha256(path))
    atomic_json(folder/'index.json',index)
    print('Sealed',sha256(folder/'index.json'),sum(r['bytes'] for group in blocks.values() for r in group))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('parent')
    parser.add_argument('--network',action='store_true',required=True)
    args = parser.parse_args()
    run(args.root,args.parent)
