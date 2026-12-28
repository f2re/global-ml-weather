from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.io import netcdf_file

from global_weather.aviation_forecast import (
    AirportDecoder, LEADS, accumulation_mask, expand, fit_norm, history, lead_support, loss, physical,
)
from scripts.score_aviation import export, metrics
from scripts.stage_aviation import START, HOUR, checked_hours


def test_report_cutoff_history_and_normalization():
    x = np.arange(18, dtype=np.float32)[:,None,None]
    mask = np.ones_like(x,dtype=bool)
    ready = (x.astype(int)+1)*3600
    month = np.zeros(len(x),dtype=int)
    tr = np.arange(len(x))<12
    norm = fit_norm(x,mask,month,tr)
    baseline = history(x,mask,ready,month,12,norm,(6,))
    assert baseline[0][0,:,1].sum()==6
    assert baseline[1].item()==11
    x[12:] = 1000
    frozen = fit_norm(x,mask,month,tr)
    assert all(np.array_equal(a,b) for a,b in zip(frozen,norm))
    np.testing.assert_equal(history(x,mask,ready,month,12,frozen,(6,))[0],baseline[0])
    with pytest.raises(ValueError):
        checked_hours([START+53*HOUR],"train")


def test_accumulations_only_after_issue():
    h = LEADS+100
    a = np.broadcast_to((h+1)[:,None,None]*3600,(len(h),1,16)).copy()
    allowed = accumulation_mask(a,h,LEADS)
    np.testing.assert_equal(allowed[:6,0], LEADS[:6,None]>=np.array([1,3,6]))
    late = accumulation_mask(a-240,h,LEADS)
    np.testing.assert_equal(late[:6,0], LEADS[:6,None]>np.array([1,3,6]))


def test_untrained_classes_and_derived_event_masks():
    a = np.zeros((3,2,1,16),np.float32)
    a[1,0,0,8] = 1
    a[0,0,0,3] = 2
    ok = np.ones_like(a,bool)
    ok[0,0,0,3] = False
    y,m = expand(a,ok)
    assert not m[0,0,0,-1]
    active = lead_support(y,m)
    assert active[0,8] and not active[1,8]
    assert not active[:,-1].any()


def test_decoder_and_gradient():
    model = AirportDecoder(12,3,19)
    z = model(torch.ones(4,12,12),torch.ones(4,8))
    normal = torch.full_like(z,.2)
    std = torch.ones(19)
    y = torch.ones_like(z)
    keep = torch.ones_like(y,dtype=torch.bool)
    keep[...,1] = False
    cost = loss(z,y,keep,normal,std)
    cost.backward()
    assert model.encoder.weight_ih_l0.grad.abs().sum()>0
    assert not model.decoder[-1].bias.grad.view(-1,19)[:,1].any()
    result = physical(z,normal,std)
    assert (result >= 0).all() and (result[...,8:] <= 1).all()
    assert result.shape==(4,len(LEADS),19)


def test_undefined_alarms_and_export(tmp_path):
    a = metrics(np.array([1,0]),np.array([.1,.3]),True)
    assert a["far"] is None and a["pod"]==0 and a["fn"]==1
    assert a["n"]==sum(row["n"] for row in a["calibration"])
    inputs = SimpleNamespace(issues=[START.isoformat()],latlon=np.array([[40.,30.]]))
    meta = {"channels":["ceiling_m"],"units":["m"],"stations":["USM00012345"]}
    v = np.full((1,len(LEADS),1),600,dtype=np.float32)
    v[0,0] = np.nan
    path = tmp_path/"airport.nc"
    export(path,meta,inputs,"six",v,"0"*64)
    with netcdf_file(path,"r",mmap=False) as f:
        assert f.variables["ceiling_m_mask"][0,0,0] == 0
        assert f.variables["ceiling_m"][0,1,0] == 600
