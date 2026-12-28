"""Paired warning, vector and uncertainty diagnostics on frozen issue blocks."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, sha256
from global_weather.wind_probability import LEADS, predict
from scripts.alert_season import PLAN, FEATURES, inputs
from scripts.energy_issuance import stamp
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import calendar

SEASONS = dict(DJF=[12,1,2], MAM=[3,4,5], JJA=[6,7,8], SON=[9,10,11])


def counts(truth, alerts):
    a, n, hits = int(alerts.sum()), int(truth.sum()), int((truth & alerts).sum())
    return dict(alerts=a, hits=hits, false=a-hits, misses=n-hits,
                far=(a-hits)/a if a else None, pod=hits/n if n else None)


def contrast(old, new):
    if any(x[k] is None for x in (old,new) for k in ('far','pod')):
        return dict(status='undefined', far_reduction_pp=None, pod_change_pp=None)
    a,b = old['alerts'],new['alerts']
    gain = new['hits']*a-old['hits']*b
    ok = 50*gain>=a*b and new['hits']>=old['hits']
    return dict(status='pass' if ok else 'fail',far_reduction_pp=100*gain/(a*b),
                pod_change_pp=100*(new['pod']-old['pod']))


def score(batch, mask, extra=None):
    obs = batch['obs'][mask]
    y = np.linalg.norm(obs,axis=1)>=30
    out = dict(pairs=len(obs),events=int(y.sum()),issues=len(np.unique(batch['issue'][mask])))
    for k,label in [('uv','interface'),('noaa','noaa')]+([(extra,extra)] if extra else []):
        uv = batch[k][mask]
        if not np.isfinite(uv).all():
            raise ValueError('Unpaired vectors')
        out[label] = counts(y,np.linalg.norm(uv,axis=1)>=30)
        if len(y):
            delta=uv-obs
            out[label].update(rmse=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
                              bias=delta.mean(0).tolist(),mae=np.abs(delta).mean(0).tolist())
    out['new'] = counts(y,batch['alert'][mask])
    if len(y):
        out['new']['brier'] = float(np.mean((batch['p'][mask]-y)**2))
    out.update(contrast(out['interface'],out['new']))
    return out


def panel(batch, mask, extra=None):
    return dict(all=score(batch,mask,extra), upper=score(batch,mask & batch['upper'],extra),
                by_lead={str(h):score(batch,mask & (batch['lead']==h),extra) for h in LEADS})


def bootstrap(rows):
    # Reuse the same UTC issues in both arms. Heights are not independent trials.
    rows = [r for r in rows if r['pairs']>0]
    if len(rows)<2:
        return None
    rng = np.random.default_rng(461)
    draw = rng.integers(0,len(rows),(2000,len(rows)))
    def sums(k,metric):
        return np.asarray([r[k][metric] for r in rows])[draw].sum(1)
    events = np.asarray([r['events'] for r in rows])[draw].sum(1)
    a,b = sums('interface','alerts'),sums('new','alerts')
    keep = (a*b*events)>0
    if not keep.any():
        return None
    h,g = sums('interface','hits')[keep],sums('new','hits')[keep]
    return dict(draws=int(keep.sum()),far_reduction_pp=np.percentile(100*(g/b[keep]-h/a[keep]),[2.5,97.5]).tolist(),
                pod_change_pp=np.percentile(100*(g-h)/events[keep],[2.5,97.5]).tolist())


def read(root, digest):
    receipt = pinned(root/'test/matched.json',digest)
    forecasts = pinned(root/'test/issued.json',receipt['issued'])
    lock = pinned(root/'test/locked.json',receipt['locked'])
    spec = pinned(root/'fit/selected.json',receipt['selection'])
    keys = [stamp(t,'both') for t in calendar()]
    if (spec['features']!=FEATURES or spec['test_opened'] is not False or
            any(x['plan']!=sha256(PLAN) for x in (spec,forecasts,receipt))
            or forecasts['targets_read'] is not False or lock != dict(selection=receipt['selection'],issued=receipt['issued'],targets_read=False)
            or [x['path'] for x in forecasts['windows']]!=[k+'.npz' for k in keys]):
        raise ValueError('Unexpected forecast or plan')
    if sha256(root/'test/pairs.npz')!=receipt['pairs']:
        raise ValueError('Unsealed verification pairs')
    with np.load(root/'test/pairs.npz',allow_pickle=False) as f:
        b=dict(f)
    if set(b['issue'])!=set(keys) or len(b['issue'])!=sum(r['pairs'] for r in receipt['windows']):
        raise ValueError('Incomplete archive')
    p,a=predict(spec['classifier'],*inputs(b))
    if not np.array_equal(a,b['alert']) or not np.allclose(p,b['p'],atol=1e-12,rtol=0):
        raise ValueError('Changed probability or alert')
    return b,receipt


def manifest_path(index, name):
    entry = Path(name)
    if entry.is_absolute() or '..' in entry.parts or not entry.parts:
        raise ValueError('Unsafe GFS manifest name')
    path = index.parent/entry
    if not path.resolve().is_relative_to(index.parent.resolve()):
        raise ValueError('GFS manifest outside index')
    return path


def run(root, digest, output, gfs=None, gfs_digest=None):
    output.mkdir(exist_ok=False)
    b,receipt=read(root,digest)
    mask = np.ones(len(b['issue']),bool)
    extra=None
    if gfs is not None:
        from scripts.alert_gfs import predict as sample
        index=pinned(gfs,gfs_digest)
        b['gfs']=np.full_like(b['uv'],np.nan)
        for t in calendar():
            key=stamp(t,'both')
            if key in index:
                m=b['issue']==key
                entry=index[key]
                b['gfs'][m]=sample(manifest_path(gfs,entry['path']),entry['sha256'],t,b['coords'][m])
        mask=np.isfinite(b['gfs']).all(1)
        if not mask.any():
            raise ValueError('No same-cycle GFS support')
        extra='gfs'
    out=panel(b,mask,extra)
    out['by_issue']={k:score(b,mask & (b['issue']==k),extra) for k in np.unique(b['issue'])}
    out['uncertainty']=bootstrap(list(out['by_issue'].values()))
    out['seasons']={s:panel(b,mask & np.isin(b['month'],months),extra) for s,months in SEASONS.items()}
    out['persistence']=score(b,mask & np.isfinite(b['previous']).all(1),'previous')
    out.update(receipt=digest,scientific_acceptance=False,independent=False, gfs_index=gfs_digest,
               unfiltered_pairs=len(mask),raw_pairs=sum(x['total'] for x in receipt['windows']))
    atomic_json(output/'summary.json',out)
    with (output/'leads.csv').open('x',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        names=['interface','noaa','new']+([extra] if extra else [])
        fields=['hits','false','misses','far','pod']
        writer.writerow(['season','lead_h','issues','n','events']+[k+'_'+v for k in names for v in fields]+
                        ['far_reduction_pp','pod_change_pp','status'])
        for season, group in [('all',out),*out['seasons'].items()]:
            for lead,row in group['by_lead'].items():
                writer.writerow([season,lead,row['issues'],row['pairs'],row['events']]+
                                [row[k][v] for k in names for v in fields]+
                                [row['far_reduction_pp'],row['pod_change_pp'],row['status']])
    print('Results',sha256(output/'summary.json'),sha256(output/'leads.csv'))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('digest')
    parser.add_argument('output',type=Path)
    parser.add_argument('--gfs',type=Path)
    parser.add_argument('--gfs-digest')
    run(**vars(parser.parse_args()))
