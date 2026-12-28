from datetime import datetime
import numpy as np

from scripts.aviation_panel_inputs import calendar
import pytest

from scripts.stage_aviation_panel import rain_quarantine, sample


def test_reporting_only_wet_hours_is_not_an_all_hour_sample():
    x = np.full((120, 3, 22), 250., np.float32)
    ready = np.ones_like(x, dtype=int)
    ready[:, 2, 9] = 0
    x[10, 0, 9] = 0
    x[51, 1, 9] = 0
    before = x.copy()
    assert list(rain_quarantine(x, ready, 2020).values()) == [28]
    assert not ready[:, 0, 9].any() and not ready[:, 2, 9].any()
    assert ready[:, 1, 9].all() and ready[:, :, 10].all()
    np.testing.assert_equal(before, x)
    with pytest.raises(ValueError):
        rain_quarantine(x, ready, 2025)


def test_guard_at_each_panel_boundary():
    for year in range(2005,2027):
        start,h = calendar(year)
        assert h[0]>=54 and set(h%24)<={11,23}
        end = datetime(year+1,1,1,tzinfo=start.tzinfo) if year<2026 else datetime(2026,10,1,tzinfo=start.tzinfo)
        assert start.timestamp()+3600*(h[-1]+114)<end.timestamp()
        if year>=2025:
            assert (np.diff(h)>84).all()


def test_panel_uses_no_future_rows_and_preserves_order():
    x = np.ones((60,3,22),np.float32)
    r = np.broadcast_to(3600*(np.arange(60)+1)[:,None,None],x.shape)
    month = np.zeros(60,int)
    norm = np.zeros((12,3,25)),np.ones(25),np.ones((12,3,25))
    a,b = sample(x,r,month,49,norm)
    x[49:] = -1000
    c,d = sample(x,r,month,49,norm)
    assert a.shape==(3,12,44) and b.shape==(3,19)
    np.testing.assert_equal(a,c)
    np.testing.assert_equal(b,d)
    assert not a[:,-1].any()


def test_shuffled_cycles_have_identical_draw_count():
    import torch
    from scripts.train_aviation_panel import matched

    idx = torch.tensor([1,3,5,7])
    one = matched(idx,10,torch.Generator().manual_seed(13))
    two = matched(idx,10,torch.Generator().manual_seed(13))
    assert one.tolist()==two.tolist() and len(one)==10
    for start in (0,4):
        assert sorted(one[start:start+4].tolist())==idx.tolist()
