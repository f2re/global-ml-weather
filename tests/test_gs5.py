from datetime import datetime, timezone

import numpy as np
import pytest

from scripts.alert_metrics import counts
from scripts.gfs_subset import LEVELS, ranges
from scripts.gs5_score import gate, stats


def test_exact_five_points_and_pod():
    y=np.arange(22)<19
    base=counts(y,np.arange(22)<20)
    assert gate(base,counts(y,y))['status']=='pass'
    assert gate(base,counts(y,np.arange(22)<18))['status']=='fail'
    assert gate(base,counts(y,np.zeros(22,bool)))['status']=='undefined'
    y=np.arange(22)<20
    assert gate(counts(y,np.arange(22)<21),counts(y,y))['status']=='fail'


def test_same_mask_including_gfs():
    v=np.array([[31.,0.],[12.,3.],[0.,30.]])
    b=dict(uv=v,noaa=v,obs=v,gfs=v.copy(),issue=np.array(['a','b','c']))
    b['gfs'][1]=np.nan
    flags=np.array([True,True,False])
    alerts={k:(flags.astype(float),flags) for k in ('previous','candidate')}
    with pytest.raises(ValueError):
        stats(b,alerts,np.ones(3,bool),'candidate','gfs')
    s=stats(b,alerts,np.array([True,False,True]),'candidate','gfs')
    assert s['n']==s['events']==s['gfs']['hits']==s['interface']['hits']==2
    assert s['candidate']['hits']==1 and s['candidate']['false']==0


def test_ranges_validate_cycle_pairing_and_offsets():
    t=datetime(2026,1,5,tzinfo=timezone.utc)
    vars=[f'{k}:{p} mb' for p in LEVELS for k in ('UGRD','VGRD')]
    vars+=['PRES:surface','TMP:surface']
    raw=''.join(f'{i+1}:{20*i}:d=2026010500:{k}:3 hour fcst:\n' for i,k in enumerate(vars)).encode()
    assert ranges(raw,t,3)==[(40*i,40*(i+1)) for i in range(28)]+[(1120,1140)]
    for bad in (raw.replace(b'UGRD',b'VGRD',1),raw.replace(b'2:20:',b'2:0:'),raw.replace(b'3 hour',b'6 hour')):
        with pytest.raises(ValueError):
            ranges(bad,t,3)
