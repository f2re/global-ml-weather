import gzip
import hashlib

import numpy as np
import pytest

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import calendar_check
from scripts.season72_fetch import PLAN, calendar
from scripts.season72_history import times
from scripts.season72_prepare import historical, robust_increment, verified_sites
from scripts.season72_thermo_fetch import spans
from scripts.gfs_subset import LEVELS


def test_vector_cap_preserves_direction_and_other_state():
    x = np.ones((3,37,5))
    y = x.copy()
    y[0,0,2:4] += [30.,40.]
    y[...,1] *= 7
    z = robust_increment(x,y)
    d = z-x
    assert np.linalg.norm(d[0,0]) == pytest.approx(50/np.sqrt(1+12.5**2))
    assert d[0,0,2]/d[0,0,3] == pytest.approx(.75)
    assert not d[..., [0,1,4]].any() and not d[1:].any()
    with pytest.raises(ValueError):
        robust_increment(x,y,limit=0.)


def test_guards_and_independent_rosters():
    plan = read_json(PLAN)
    assert len(calendar(plan)) == 8
    assert len(set(times())) == 72
    assert not set(plan['training_extra']) & set(plan['holdout'])
    for t in times():
        calendar_check(t,'train',historical=True)
        with pytest.raises(ValueError):
            calendar_check(t,'train')
    for split,when in [('train','2024-12-31'),('validation','2025-01-01'),('train','2025-02-01'),
                       ('test','2026-01-11')]:
        with pytest.raises(ValueError):
            calendar_check(utc(when+'T00:00:00Z'),split,historical=True)


def test_history_rejects_late_and_repeated_input():
    t = times()[0]
    row = dict(observation_id='x',valid=True,observed_at='2005-01-15T04:00:00Z',
               available_at='2005-01-15T06:01:00Z')
    with pytest.raises(ValueError,match='Causality'):
        historical({},[row],t,None)
    row['available_at'] = '2005-01-15T06:00:00Z'
    with pytest.raises(ValueError,match='Repeated'):
        historical({},[row,row],t,None)


def test_recompression_cannot_change_measurements(tmp_path):
    ref = {'A':dict(source='a',counts={},observations=hashlib.sha256(b'abc').hexdigest())}
    for i,data in enumerate((b'abc', b'abc', b'abd')):
        path = tmp_path/'A.jsonl.gz'
        path.write_bytes(gzip.compress(data,mtime=i))
        meta = dict(plan=sha256(PLAN),sites={'A':dict(source={'sha256':'a'},counts={},sha256=sha256(path))})
        atomic_json(tmp_path/'index.json',meta)
        if i<2:
            assert verified_sites(tmp_path,'cached',ref)==meta
        else:
            with pytest.raises(ValueError,match='payload'):
                verified_sites(tmp_path,'cached',ref)


def test_thermo_ranges_and_wrong_cycle():
    names = [(k,p) for p in LEVELS for k in ['HGT','TMP','RH','SPFH']]
    idx = ''.join(f'{i}:{10*i}:d=2026011100:{k}:{p} mb:3 hour fcst:\n'
                  for i,(k,p) in enumerate(names+[('OTHER',0)])).encode()
    t = calendar(read_json(PLAN))[0]
    assert sum(b-a for a,b in spans(idx,t,3))==10*(2*len(LEVELS)+sum(p>=300 for p in LEVELS))
    with pytest.raises(ValueError):
        spans(idx,t,6)
    with pytest.raises(ValueError):
        spans(idx.replace(b'TMP',b'BAD',1),t,3)
