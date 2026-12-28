import numpy as np
import pytest
from scripts.alert_metrics import contrast, counts, score
from scripts.station_season import pool


def test_absolute_points_and_unchanged_hits():
    truth=np.arange(100)<49
    a=counts(truth,np.arange(100)<100)
    b=counts(truth,np.arange(100)<50)
    assert contrast(a,b)['status']=='pass'
    assert contrast(a,counts(truth,np.arange(100)<48))['status']=='fail'
    assert contrast(a,counts(truth,np.zeros(100,bool)))['status']=='undefined'
    assert contrast(a,a)['status']=='fail'
    assert contrast(dict(hits=49,alerts=50,far=.02,pod=1),dict(hits=49,alerts=49,far=0,pod=1))['status']=='pass'


def test_common_event_mask():
    uv=np.array([[30.,0.],[29.,0.],[1.,0.]])
    b=dict(uv=uv,noaa=uv,obs=uv,p=np.array([.7,.3,.1]),alert=np.array([True,True,False]),
           issue=np.array(['a','b','c']))
    r=score(b,np.array([True,False,True]))
    assert r['new']['hits']==r['events']==1
    assert r['new']['false']==0 and r['pairs']==2
    assert r['new']['brier']==pytest.approx(.05)


def test_weighted_rmse():
    items=[dict(u=dict(full=dict(n=n,rmse=dict(a=x)))) for n,x in [(1,0.),(3,2.)]]
    assert pool(items)['u']['rmse']['a']==pytest.approx(np.sqrt(3))
    with pytest.raises(ValueError):
        pool([])


def test_exclude_empty_gfs_blocks_and_reject_path_escape(tmp_path):
    from scripts.alert_metrics import bootstrap, manifest_path
    assert bootstrap([{'pairs':0},{'pairs':1}]) is None
    index=tmp_path/'index.json'
    assert manifest_path(index,'case/data.json')==tmp_path/'case/data.json'
    for name in ('/file','../file',''):
        with pytest.raises(ValueError):
            manifest_path(index,name)
