"""Fetch a fixed archive-only subset of NCEP GFS using validated HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import sys
import threading
import time

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.prepare_wind_tail import calendar

ORIGIN = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
LEVELS = [10,15,20,30,40,50,70,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,925,950,975,1000]
PLAN = Path('experiments/measured-profile-scale/gs5.json')
LOCAL = threading.local()
LOCK = threading.Lock()


def ranges(raw,t,h):
    rows = [line.split(':') for line in raw.decode('ascii').splitlines()]
    offsets = [int(row[1]) for row in rows]
    if any(a>=b for a,b in zip(offsets, offsets[1:])) or offsets[0]!=0:
        raise ValueError('Bad index offsets')
    lookup = {}
    for i,r in enumerate(rows[:-1]):
        if r[3] not in ('UGRD','VGRD','PRES'):
            continue
        key = r[3],r[4]
        if key in lookup or r[2]!=t.strftime('d=%Y%m%d%H') or r[5]!=f'{h} hour fcst':
            if r[4] in {f'{p} mb' for p in LEVELS} or key==('PRES','surface'):
                raise ValueError('Index time or uniqueness failure')
            continue
        lookup[key]=(offsets[i],offsets[i+1])
    result=[]
    for p in LEVELS:
        a,b=lookup['UGRD',f'{p} mb']
        c,d=lookup['VGRD',f'{p} mb']
        if c!=b:
            raise ValueError('Non-adjacent winds')
        result.append((a,d))
    return result+[lookup['PRES','surface']]


def fetch(url,ledger,span=None):
    import requests
    if not hasattr(LOCAL,'session'):
        LOCAL.session=requests.Session()
    maximum=128000 if span is None else span[1]-span[0]
    if not 0<maximum<=4000000:
        raise ValueError('Range outside budget')
    headers={'Accept-Encoding':'identity'}
    if span:
        headers['Range']=f'bytes={span[0]}-{span[1]-1}'
    for attempt in range(5):
        with LOCK:
            if ledger['remaining']<maximum:
                raise RuntimeError('GFS transfer ceiling')
            ledger['remaining']-=maximum
            with ledger['path'].open('a') as out:
                print(maximum,file=out)
        try:
            with LOCAL.session.get(url,headers=headers,timeout=(15,30),stream=True,allow_redirects=False) as r:
                r.raise_for_status()
                size=int(r.headers['Content-Length'])
                if span:
                    if (r.status_code!=206 or size!=maximum or
                            not r.headers['Content-Range'].startswith(headers['Range'].replace('=', ' ')+'/')):
                        raise ValueError('Response disagrees with requested range')
                elif size>maximum or r.status_code!=200:
                    raise ValueError('Oversize index')
                data=r.content
                if len(data)!=size:
                    raise IOError('Short GFS response')
                return data,r.headers['Last-Modified'],r.headers['ETag']
        except (requests.RequestException, IOError):
            if attempt==4:
                raise
            time.sleep(1+attempt)


def acquire(folder,t,h,ledger,*,hourly=False):
    key=t.strftime('%Y%m%dT%H_both')
    dst=folder/key
    dst.mkdir(exist_ok=True)
    path=dst/f'f{h:03d}.grib2'
    meta=path.with_suffix('.json')
    url=ORIGIN+t.strftime('/gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.1p00')+f'.f{h:03d}'
    if hourly:
        url=url.replace('1p00','0p25')
    if meta.exists():
        entry=read_json(meta)
        if entry['url']!=url or entry['sha256']!=sha256(path):
            raise ValueError('Partial archive altered')
        return key,entry
    raw,_,_=fetch(url+'.idx',ledger)
    spans=ranges(raw,t,h)
    chunks=[]
    identity=set()
    for span in spans:
        blob,modified,etag=fetch(url,ledger,span)
        identity.add((modified,etag))
        if len(identity)!=1 or not blob.startswith(b'GRIB') or not blob.endswith(b'7777'):
            raise ValueError('Changed source or invalid GRIB boundary')
        chunks.append(blob)
    if shutil.disk_usage(folder).free < 5*2**30:
        raise RuntimeError('Low disk space')
    content=b''.join(chunks)
    if path.exists():
        if path.read_bytes()!=content:
            raise ValueError('Ambiguous prior partial file')
    else:
        with path.open('xb') as stream:
            stream.write(content)
    entry=dict(path=path.name,sha256=sha256(path),lead_hours=h,url=url,etag=etag,last_modified=modified,
               index_sha256=hashlib.sha256(raw).hexdigest(),ranges=spans,bytes=len(content),
               retrieved=datetime.now(timezone.utc).isoformat())
    atomic_json(meta,entry)
    return key,entry


def main(folder, *, plan=PLAN, cycles=None):
    folder.mkdir(exist_ok=True)
    if (folder/'index.json').exists():
        raise FileExistsError('Sealed GFS archive')
    ledger=folder/'reserved.txt'
    used=sum(map(int,ledger.read_text().split())) if ledger.exists() else 0
    budget=dict(path=ledger,remaining=read_json(plan)['budget']['gfs_bytes']-used-2**20)
    dates={t.strftime('%Y%m%dT%H_both'):t for t in (calendar() if cycles is None else cycles)}
    by_cycle={k:[] for k in dates}
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures=[pool.submit(acquire,folder,t,h,budget) for h in range(3,73,3) for t in dates.values()]
        try:
            for i,f in enumerate(as_completed(futures)):
                key,record=f.result()
                by_cycle[key].append(record)
                if i%12==0:
                    print(datetime.now(timezone.utc),i+1,key,record['lead_hours'],budget['remaining'],flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    index={}
    for k,rows in by_cycle.items():
        path=folder/k/'manifest.json'
        atomic_json(path,dict(product='GFS',issue=dates[k].strftime('%Y-%m-%dT%H:00:00Z'),
                              files=sorted(rows,key=lambda x:x['lead_hours'])))
        index[k]=dict(path=str(path.relative_to(folder)),sha256=sha256(path))
    atomic_json(folder/'index.json',index)
    print('Sealed',sha256(folder/'index.json'),sum(x['bytes'] for L in by_cycle.values() for x in L))


if __name__=='__main__':
    main(Path(sys.argv[1]))
