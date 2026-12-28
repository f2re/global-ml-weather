from datetime import datetime, timezone

import numpy as np
import pytest
import torch
from torch import nn

from global_weather.anomaly_core import AnomalyCore, project
from global_weather.grid import build_grid, latlon
from global_weather.profile_physics import RD
from scripts.anomaly_train import PRESSURE, calendar_check, params, restore, segments, window


def example():
    grid = build_grid(0)
    n, h = grid.n_cells, 4
    pressure = torch.tensor(PRESSURE, dtype=torch.float32)
    phi = RD*260.*torch.log(pressure[0]/pressure)
    bg = torch.zeros(n,37,5)
    bg[..., 0] = 260.
    bg[..., 1] = .001
    bg[..., 4] = phi+100
    shared = dict(pressure=pressure, terrain=torch.zeros(n), std=torch.ones(37,5), surface_std=torch.ones(6),
                  xyz=torch.ones(2,3), cells=torch.tensor([0,1]),
                  dynamic=nn.Linear(4*h,h).state_dict(),
                  surface=nn.Sequential(nn.Linear(2*h+3,h),nn.GELU(),nn.Linear(h,6)).state_dict(),
                  tendency=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.Tanh()).state_dict())
    model = AnomalyCore(grid, shared, True)
    t = datetime(2023,2,3,tzinfo=timezone.utc)
    a = dict(state=torch.randn(n,37,h), delta=.02*torch.randn(n,37,5), tau=torch.full((37,5),20.),
             forcing=torch.zeros(n,37,h), age=torch.zeros(2,6), latest=torch.zeros(2,6),
             background=bg.expand(25,-1,-1,-1), monthly=torch.ones(25,2,6)*10,
             covered=torch.ones(25,2,6,dtype=torch.bool), issue=t.isoformat())
    lat,lon = latlon(grid.xyz)[0]
    rows = [dict(variable=v, value=35., observed_at='2023-02-03T03:00:00Z', profile_id='launch',
                 latitude=float(lat),longitude=float(lon),pressure_pa=50000.,units='m s-1') for v in ('u','v')]
    b = dict(y=torch.ones(24,2,6), mask=torch.ones(24,2,6,dtype=torch.bool),rows=rows,scales=torch.ones(2))
    return model, grid, (a,b,segments(grid,t,b,4))


def test_controlled_rollout_and_gradient():
    net, grid, item = example()
    obj,_ = window(net,grid,item,.2)
    assert np.isfinite(obj).all() and tuple(obj[-2:]) == (1,1)
    assert net.dynamic.weight.grad.norm() > 0 and net.tendency[1].weight.grad.norm() > 0
    with torch.no_grad():
        outputs = list(net.rollout(item[0]))
        energy = torch.stack([row[2] for row in outputs])
        assert len(outputs) == 25 and (energy[1:] <= energy[:-1]*(1+1.e-6)).all()


def test_sparse_projection_matches_requested_columns():
    net, _, (a,_,_) = example()
    x = a['background'][0]
    p = project(x, net.pressure, net.std, net.terrain)
    ix = torch.tensor([1,3])
    s = net.decode(a['state'], torch.zeros_like(x), a, 0, ix)[0]
    torch.testing.assert_close(s[ix,:,:5], p[ix])


def test_checkpoint_and_split_guards():
    net, _, _ = example()
    state = params(net)
    restore(net, state)
    del state['dynamic.weight']
    with pytest.raises(ValueError):
        restore(net,state)
    for split in ('train','test','validation'):
        with pytest.raises(ValueError):
            calendar_check(datetime(2025,1,1,tzinfo=timezone.utc),split)


def test_restart_after_optimizer_step_is_exact(tmp_path):
    from scripts.anomaly_train import load
    from global_weather.pipeline.io import sha256
    net, grid, item = example()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)

    def update(model, opt):
        opt.zero_grad(set_to_none=True)
        window(model,grid,item,.2)
        opt.step()

    update(net,optimizer)
    dest = tmp_path/'state.pt'
    torch.save((params(net),optimizer.state_dict()), dest)
    digest = sha256(dest)
    update(net,optimizer)
    resumed, _, _ = example()
    state, optim_state = load(dest,digest)
    restore(resumed,state)
    opt = torch.optim.AdamW(resumed.parameters())
    opt.load_state_dict(optim_state)
    update(resumed,opt)
    for k,v in params(net).items():
        assert torch.equal(params(resumed)[k],v)
    with dest.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError):
        load(dest,digest)


def test_cold_withdraws_only_after_source_validation():
    from scripts.anomaly_prepare import admitted_arm
    t = datetime(2026,1,20,6,tzinfo=timezone.utc)
    raw = np.ones((12,2,6))
    mask = np.ones_like(raw,dtype=bool)
    rows = [dict(observed_at=t.isoformat(),available_at=t.isoformat())]
    x,m,r = admitted_arm(raw,mask,rows,t,'cold')
    assert not x.any() and not m.any() and not r
    assert raw.all() and mask.all() and rows
    with pytest.raises(ValueError):
        admitted_arm(x,m,r,t,'cold')
    with pytest.raises(ValueError):
        admitted_arm(raw,mask,[dict(rows[0],available_at='2026-01-20T07:00:00Z')],t,'cold')
