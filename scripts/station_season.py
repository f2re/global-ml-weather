"""Additional fixed-checkpoint replay of both station heads on the wind calendar."""
import argparse
from pathlib import Path

import numpy as np
import torch

from global_weather.anomaly_core import AnomalyCore
from global_weather.pipeline.io import atomic_json, read_arrays, sha256, write_arrays
from global_weather.surface_recovery import recover_surface
from scripts.alert_metrics import SEASONS
from scripts.anomaly_prepare import encode
from scripts.anomaly_train import load, restore
from scripts.aviation_assimilation import station_scores
from scripts.energy_issuance import LEADS, checked_load, forecast, inputs_for, stamp
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay, calendar
from scripts.score_wind_extremes import verified
from scripts.station_long import EXPERIMENT, MANIFEST, SELECTION, features, predict


def pool(cases, ref='full', lead=None):
    if not cases:
        raise ValueError('No cases')
    result = {}
    for var in cases[0]:
        items = [c[var] if lead is None else c[var]['by_lead'][str(lead)] for c in cases]
        bins = [r[ref] for r in items if ref in r]
        if bins:
            n = sum(r['n'] for r in bins)
            result[var] = dict(n=n, issues=len(bins), rmse={
                k:float(np.sqrt(sum(r['n']*r['rmse'][k]**2 for r in bins)/n)) for k in bins[0]['rmse']})
    return result


@torch.no_grad()
def run(training,wp,additional,previous,root,digest):
    folder=root/'station-extra'
    folder.mkdir(exist_ok=False)
    source=root/'station'
    selection=pinned(source/'selected.json',digest)
    identity=selection['identity']
    if (selection['targets_read_test'] is not False or identity['cache']!=MANIFEST
            or identity['source']!=SELECTION or identity['plan']!=sha256(EXPERIMENT)):
        raise ValueError('Changed station parent')
    history=pinned(source/'history.json',selection['history'])
    if min(history,key=lambda x:x['validation'])!=selection['selected'] or history[0]['epoch']!=0:
        raise ValueError('Changed station selection')
    model,data,climate,archive=checked_load(training,wp,additional)
    meta=pinned(previous/'cache/manifest.json',MANIFEST)
    shared=load(previous/'cache/shared.pt',meta['shared'])
    nets={}
    for name,row in [('free',history[0]),('long',selection['selected'])]:
        ckpt=load(source/row['file'],row['sha256'])
        if ckpt['identity']!=identity or ckpt['epoch']!=row['epoch']:
            raise ValueError('Wrong weights')
        net=AnomalyCore(model.grid,shared,False)
        restore(net,ckpt['parameters'])
        nets[name]=net.to(model.xyz.device).eval()
    for k,v in nets['free'].named_parameters():
        if not (k.startswith('surface.') or k=='log_station_tau') and not torch.equal(v,nets['long'].get_parameter(k)):
            raise ValueError('Dynamics changed')
    replay=Replay(data,archive)
    files={}
    for t in calendar():
        h=inputs_for(wp,model,replay,t,'both')
        _,native,_=forecast(model,climate,h,t,'base')
        fields=dict(analysis=recover_surface(native,*h[:2],climate,t,mode='analysis'))
        state=encode(model,climate,t,*h)
        cache=features(nets['free'],state)
        for name,net in nets.items():
            x=predict(net,cache)
            if not torch.isfinite(x).all():
                raise ValueError('Nonfinite stations')
            fields[name]=np.where(state['covered'].numpy(),x.cpu().numpy(),np.nan)
        path=folder/(stamp(t,'both')+'.npz')
        write_arrays(path,**fields,surface=h[0],surface_mask=h[1])
        files[path.name]=sha256(path)
        print('Issued',t,flush=True)
    replay.history.verify()
    atomic_json(folder/'issued.json',dict(selection=digest,targets_read=False,files=files))
    receipt=sha256(folder/'issued.json')
    print('Sealed',receipt,flush=True)
    cases={}
    for t in calendar():
        name=stamp(t,'both')+'.npz'
        a=read_arrays(verified(folder/name,files[name]))
        inputs={k:a.pop(k) for k in ('surface','surface_mask')}
        cases[t]=station_scores(archive,a,inputs,climate,expected_arms=tuple(a),issue=t)
    data.verify()
    model.climatology.verify_sources()
    rows=list(cases.values())
    result=dict(issued=receipt,selection=digest,independent=False,pooled=pool(rows),
                climate=pool(rows,'climate'),persistence=pool(rows,'persistence'),
                by_lead={str(h):pool(rows,lead=h) for h in LEADS[1:]},
                by_issue={t.isoformat():pool([c]) for t,c in cases.items()},
                seasons={s:pool([c for t,c in cases.items() if t.month in ms]) for s,ms in SEASONS.items()})
    atomic_json(folder/'summary.json',result)
    print('Final',sha256(folder/'summary.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('training','wp','additional','previous','root'):
        parser.add_argument(name,type=Path)
    parser.add_argument('digest')
    run(**vars(parser.parse_args()))
