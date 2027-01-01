"""Causal initial states and validation-locked forecasts. No verification-site records."""
import argparse
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from global_weather.anomaly_core import AnomalyCore
from global_weather.grid import build_grid
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_prepare import encode
from scripts.anomaly_replay import selected_models
from scripts.anomaly_train import load, restore
from scripts.energy_issuance import HOUR, LEADS, checked_load, inputs_for, stamp
from scripts.meteo_issue import fields
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN, calendar
from scripts.season72_prepare import analysis, SOURCES
from scripts.station_long import MANIFEST, SELECTION

ARMS = ('new','cold','stations','sondes','ablation')


@torch.no_grad()
def initial(train,wp,add,prior,root):
    cfg = read_json(PLAN)
    model,data,climate,archive = checked_load(train,wp,add)
    meta = pinned(prior/'cache/manifest.json',MANIFEST)
    if (data.fingerprint!=meta['data'] or model.static_fingerprint!=meta['terrain']
            or model.climatology.fingerprint!=meta['climate'] or model.grid.fingerprint!=meta['grid']
            or model.frozen_checkpoint_sha256!=cfg['frozen_encoder']):
        raise ValueError('Changed model or observations')
    out = root/'initial'
    out.mkdir(exist_ok=False)
    cases = {}
    replay = Replay(data,archive)
    for t in calendar(cfg):
        key = stamp(t,'both')
        folder = out/key
        folder.mkdir()
        raw,mask,rows = inputs_for(wp,model,replay,t,'both')
        ids = sorted({r['station_id'] for r in rows})
        if not ids or set(ids).intersection(cfg['holdout']):
            raise ValueError('Unexpected input sites')
        case = dict(input_sites=ids,inputs=len(rows),station_values=int(mask.sum()),states={},updates={})
        ref = [_climate_frame(model,t+int(h)*HOUR) for h in LEADS]
        path = folder/'noaa.npy'
        np.save(path,np.stack([np.where(f.profile_variable_mask.numpy(), f.profiles.numpy(), np.nan)
                              for f in ref]),allow_pickle=False)
        case['noaa'] = sha256(path)
        for arm in ARMS:
            if arm=='ablation':
                a = encode(model,climate,t,raw,mask,rows)
            else:
                a,stats = analysis(model,data,climate,t,raw,mask,rows,'both' if arm=='new' else arm)
                case['updates'][arm] = stats
            state = folder/(arm+'.pt')
            torch.save(a,state)
            case['states'][arm]=sha256(state)
        cases[key] = case
        print(key,len(ids),len(rows),case['updates']['new'],flush=True)
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(out/'index.json',dict(test_read=False,grid=meta['grid'],parent=MANIFEST,
                plan=sha256(PLAN),cases=cases,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print('Initial',sha256(out/'index.json'))


def selected(trained,digest,device,grid,shared,cache):
    cfg = read_json(PLAN)
    lock = pinned(trained/'selected.json',digest)
    ident = lock['identity']
    row = lock['selected']['expanded']
    history = read_json(trained/'expanded/history.json')
    if (ident['plan']!=sha256(PLAN) or ident['device']!=device.type or ident['torch']!=str(torch.__version__)
            or ident['manifest']!=cache or lock['test_targets_read'] is not False
            or [r['epoch'] for r in history] != list(range(1,cfg['epochs']+1))
            or row!=min(history,key=lambda r:r['validation']['objective'])
            or row['file']!=f"epoch-{row['epoch']:03d}.pt"):
        raise ValueError('Invalid validation choice')
    ckpt = load(trained/'expanded'/row['file'],row['sha256'])
    if ckpt['identity']!=ident or ckpt['variant']!='expanded' or ckpt['epoch']!=row['epoch']:
        raise ValueError('Inconsistent weights')
    net = AnomalyCore(grid,shared,True)
    restore(net,ckpt['parameters'])
    return net.to(device).eval()


@torch.no_grad()
def issue(prior,root,initial_sha,cache_sha,selection):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    grid = build_grid(4)
    prev = pinned(prior/'cache/manifest.json',MANIFEST)
    shared = load(prior/'cache/shared.pt',prev['shared'])
    meta = pinned(root/'cache/manifest.json',cache_sha)
    start = pinned(root/'initial/index.json',initial_sha)
    cfg = read_json(PLAN)
    if (start['test_read'] is not False or start['plan']!=sha256(PLAN) or start['grid']!=grid.fingerprint
            or start['parent']!=MANIFEST or meta['parent']!=MANIFEST or meta['sources']!=SOURCES
            or meta['config']!=start['plan'] or meta['grid']!=start['grid']):
        raise ValueError('Incompatible states')
    net = selected(root/'fit',selection,device,grid,shared,cache_sha)
    base = selected_models(grid,shared,device,prior/'train',SELECTION,MANIFEST)['tail']
    model = SimpleNamespace(xyz=torch.as_tensor(grid.xyz,device=device),grid=grid,
                            terrain_elevation_m=shared['terrain'])
    out = root/'issued'
    out.mkdir(exist_ok=False)
    cases = {}
    for t in calendar(cfg):
        key = stamp(t,'both')
        data = start['cases'][key]
        folder = out/key
        folder.mkdir()
        source = root/'initial'/key
        files = {}
        ref = verified(source/'noaa.npy',data['noaa'])
        (folder/'noaa.npy').hardlink_to(ref)
        files['noaa']=data['noaa']
        for arm in (*ARMS,'base'):
            name = arm if arm!='base' else 'ablation'
            a = load(source/(name+'.pt'),data['states'][name])
            if a['issue']!=t.isoformat():
                raise ValueError('Misaligned history')
            raw, stats = fields(base if arm=='base' else net,a,model,arm=='new')
            if arm=='new':
                physics = stats
            target = folder/(arm+'.npy')
            with target.open('xb') as f:
                np.save(f,raw,allow_pickle=False)
            files[arm]=sha256(target)
        cases[key]=dict(files=files,input_sites=data['input_sites'],physics=physics)
        print(key,physics['wind_peak'],physics['max_abs_omega'],flush=True)
    atomic_json(out/'issued.json',dict(plan=sha256(PLAN),cases=cases,test_read=False,selection=selection,
                grid=grid.fingerprint,initial=initial_sha,cache=cache_sha,control=SELECTION,
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print('Issued',sha256(out/'issued.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='action',required=True)
    for method,keys in [('initial',['train','wp','add','prior','root']), ('issue',['prior','root'])]:
        parser = sub.add_parser(method)
        for key in keys:
            parser.add_argument(key,type=Path)
        if method=='issue':
            for digest in ('initial_sha','cache_sha','selection'):
                parser.add_argument(digest)
    args = vars(p.parse_args())
    fn = initial if args.pop('action')=='initial' else issue
    fn(**args)
