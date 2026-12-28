"""Replay externally sealed weather and alert forecasts on the two masks."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather import wind_hard, wind_strata
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS, bootstrap, counts, read
from scripts.alert_season import inputs
from scripts.gs5_prepare import SPEC
from scripts.prepare_qc_retraining import pinned


def gate(old, new):
    a,b=old['alerts'],new['alerts']
    if not a or not b or old['pod'] is None or new['pod'] is None:
        return dict(status='undefined',reduction=None,change=None)
    gap = new['hits']*a-old['hits']*b
    passed = 20*gap>=a*b and new['hits']>=old['hits']
    return dict(status='pass' if passed else 'fail',reduction=100*gap/(a*b),
                change=100*(new['pod']-old['pod']))


def forecast(policies, b):
    x,speed,h=inputs(b)
    alerts = {'previous':(b['p'],b['alert'])}
    for key,arm in policies['arms'].items():
        p=wind_hard.predict(policies['models'][arm['classifier']], x, speed, h)
        alerts[key]=wind_strata.predict(arm['rule'], p, speed, h, b['month'], b['coords'][:,2])
    return alerts


def stats(b, alerts, keep, primary, reference):
    obs=b['obs'][keep]
    y=np.linalg.norm(obs,axis=1)>=30
    row=dict(n=len(obs), events=int(y.sum()), issues=len(np.unique(b['issue'][keep])))
    for key in ['interface','noaa']+([reference] if reference else []):
        uv=b['uv' if key=='interface' else key][keep]
        if not np.isfinite(uv).all():
            raise ValueError('Incompatible mask')
        row[key]=counts(y,np.linalg.norm(uv,axis=1)>=30)
        if len(y):
            err=uv-obs
            row[key].update(rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),
                            bias=err.mean(0).tolist(),mae=np.abs(err).mean(0).tolist())
    for key,(p,a) in alerts.items():
        c=counts(y,a[keep])
        c.update(gate(row['interface'],c))
        c['brier']=float(np.mean((p[keep]-y)**2)) if len(y) else None
        row[key]=c
    row['vs']={k:gate(row[k],row[primary]) for k in ['previous','noaa']+([reference] if reference else [])}
    return row


def panel(b, alerts, keep, primary, ref):
    def score(mask):
        return stats(b,alerts,mask,primary,ref)
    by_issue={key:score(keep & (b['issue']==key)) for key in np.unique(b['issue'])}
    blocks=[dict(pairs=v['n'],events=v['events'],interface=v['interface'],new=v[primary])
            for v in by_issue.values()]
    leads={str(h):score(keep & (b['lead']==h)) for h in range(3,73,3)}
    seasons={}
    for label,months in SEASONS.items():
        season=keep & np.isin(b['month'],months)
        seasons[label]=dict(total=score(season),by_lead={
            str(h):score(season & (b['lead']==h)) for h in range(3,73,3)})
    return dict(total=score(keep),upper=score(keep & b['upper']),by_lead=leads,seasons=seasons,
                passes={key:[h for h,r in leads.items() if r[key]['status']=='pass'] for key in alerts},
                bootstrap=bootstrap(blocks),by_issue=by_issue)


def report(previous, root, selected, gfs):
    dest=root/'results'
    dest.mkdir(exist_ok=False)
    spec=read_json(SPEC)
    lock=pinned(root/'training/selected.json',selected)
    if lock['test_opened'] is not False or lock['plan']!=sha256(SPEC) or lock['primary']!=spec['primary']:
        raise ValueError('Different alert candidate')
    primary=spec['primary']
    policies=pinned(root/'training/weights.json',lock['weights'])
    if list(policies['arms'])!=spec['arms']:
        raise ValueError('Unexpected ablations')
    match=pinned(root/'gfs-match.json',gfs)
    if (match['matched']!=spec['test'] or sha256(root/'gfs-wind.npz')!=match['sha256'] or
            len(match['by_issue'])!=24 or any(x['grid']!=[360,181] or not x['valid']
                                              for x in match['by_issue'].values())):
        raise ValueError('GFS inventory mismatch')
    b,cohort=read(previous,spec['test'])
    alerts=forecast(policies,b)
    b["previous_uv"]=b["previous"]
    with np.load(root/'gfs-wind.npz',allow_pickle=False) as f:
        b['gfs']=f['uv']
    common=np.isfinite(b['gfs']).all(1)
    if (match['pairs']!=cohort['pairs'] or common.sum()!=match['valid'] or b['uv'].shape!=b['gfs'].shape):
        raise ValueError('GFS coverage mismatch')
    result=dict(archive=spec['test'],selected=selected,gfs_match=gfs,primary=primary,
                scientific_acceptance=False,independent=False,
                full=panel(b,alerts,np.ones_like(common),primary,None),
                common=panel(b,alerts,common,primary,'gfs'),
                persistence=stats(b,alerts,np.isfinite(b['previous']).all(1),primary,'previous_uv'))
    atomic_json(dest/'summary.json',result)
    with (dest/'leads.csv').open('x',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        names=['interface','previous',primary,'noaa','gfs']
        fields=['hits','false','misses','far','pod']
        w.writerow(['mask','season','lead','n','events']+[k+'_'+f for k in names for f in fields]+
                   ['reduction_pp','pod_change_pp','status'])
        for mask in ('full','common'):
            group=result[mask]
            for season,sub in [('all',group),*group['seasons'].items()]:
                for h,r in sub['by_lead'].items():
                    w.writerow([mask,season,h,r['n'],r['events']]+
                               [r.get(k,{}).get(f) for k in names for f in fields]+
                               [r[primary][k] for k in ('reduction','change','status')])
    print('Summary',sha256(dest/'summary.json'),sha256(dest/'leads.csv'))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('previous',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('selected')
    parser.add_argument('gfs')
    report(**vars(parser.parse_args()))
