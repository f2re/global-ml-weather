"""Separate sensitivity check for the otherwise empty first GFS interval."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import read
from scripts.energy_issuance import stamp
from scripts.gfs_match import _frame
from scripts.gfs_subset import PLAN, acquire, calendar
from scripts.gs5_score import forecast, pinned, stats


def windows(previous):
    spec=read_json(PLAN)
    b,_=read(previous,spec['test'])
    t=b['coords'][:,3]
    return b,(t>=1)&(t<=2)&(b['lead']==3)


def collect(previous,root):
    folder=root/'hourly'
    folder.mkdir(exist_ok=False)
    path=folder/'reserved.txt'
    spent=sum(map(int,(root/'gfs/reserved.txt').read_text().split()))
    remaining=read_json(PLAN)['budget']['gfs_bytes']-spent-2**20
    ledger=dict(path=path,remaining=min(remaining,512*2**20))
    b,early=windows(previous)
    todo=[]
    for t in calendar():
        h=b['coords'][early & (b['issue']==stamp(t,'both')),3]
        if len(h):
            todo.extend((t,k) for k in (1,2) if np.any(abs(h-k)<1))
    if len(todo)!=3:
        raise ValueError('Changed first-bin support')
    index={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        work=[pool.submit(acquire,folder,t,h,ledger,hourly=True) for t,h in todo]
        for job in work:
            key,r=job.result()
            index.setdefault(key,[]).append(r)
    atomic_json(folder/'index.json',index)
    print('Hourly',sha256(folder/'index.json'))


def score(previous,root,index_sha,selected):
    import eccodes as ec
    b,early=windows(previous)
    folder=root/'hourly'
    index=pinned(folder/'index.json',index_sha)
    lock=pinned(root/'training/selected.json',selected)
    if lock['plan']!=sha256(PLAN) or lock['test_opened'] is not False:
        raise ValueError('Invalid selection')
    alerts=forecast(pinned(root/'training/weights.json',lock['weights']),b)
    b['gfs']=np.full_like(b['uv'],np.nan)
    ec.codes_grib_multi_support_on()
    try:
        for t in calendar():
            key=stamp(t,'both')
            mask=early & (b['issue']==key)
            if not mask.any():
                continue
            coords=b['coords'][mask]
            blend=np.zeros((len(coords),3))
            weight=np.zeros(len(coords))
            for item in index[key]:
                h=item['lead_hours']
                path=folder/key/f'f{h:03d}.grib2'
                if h not in (1,2) or sha256(path)!=item['sha256']:
                    raise ValueError('Changed hourly source')
                values,grid=_frame(ec,path,t,h,coords)
                if grid!=(1440,721):
                    raise ValueError('Unexpected GFS hourly grid')
                w=1-np.abs(coords[:,3]-h)
                blend+=w[:,None]*values
                weight+=w
            if not np.allclose(weight,1):
                raise ValueError('Missing time bracket')
            use=np.isfinite(blend).all(1)&(coords[:,2]<=blend[:,2])
            b['gfs'][mask]=np.where(use[:,None],blend[:,:2],np.nan)
    finally:
        ec.codes_grib_multi_support_off()
    keep=np.isfinite(b['gfs']).all(1)
    out=stats(b,alerts,keep,lock['primary'],'gfs')
    out.update(index=index_sha,selection=selected,available=int(early.sum()),diagnostic_only=True)
    dest=folder/'first.json'
    if dest.exists():
        raise FileExistsError(dest)
    atomic_json(dest,out)
    print('First',sha256(dest))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('previous',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('--score',nargs=2)
    args=parser.parse_args()
    if args.score:
        score(args.previous,args.root,*args.score)
    else:
        collect(args.previous,args.root)
