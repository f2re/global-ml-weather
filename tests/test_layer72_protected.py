import numpy as np
import pytest

from scripts.layer72_confirm import confirmation, independent
from scripts.layer72_protected import compare, protect
from scripts.rank72_loss import LEADS
from scripts.season72_history import times


def test_confirmation_calendar_and_exclusion():
    dates = confirmation()
    assert len(independent(dates, times())) == 72
    assert {d.month for d in dates} == {3, 6, 9, 12}
    with pytest.raises(ValueError):
        independent(dates, times()+[dates[0]])
    with pytest.raises(ValueError):
        independent(dates[:-1], times())


def test_protect_only_extends_and_preserves_input():
    old = np.array([True, False, False, True])
    new = np.array([False, True, False, True])
    assert protect(old, new).tolist() == [True, True, False, True]
    assert old.tolist() == [True, False, False, True]
    for broken in (old[:-1], old.astype(int), np.ma.array(old, mask=new)):
        with pytest.raises(ValueError):
            protect(old, broken)


def test_unchanged_score_and_all_original_hits_and_false_alerts_kept(tmp_path):
    n = len(LEADS)*4
    base = np.arange(n) % 2 == 0
    data = dict(lead=np.repeat(LEADS, 4), pa=np.tile([5000., 20000., 50000., 95000.], len(LEADS)),
                month=np.tile([3, 6, 9, 12], len(LEADS)), issue=np.arange(n) % 4,
                event=np.arange(n) % 4 < 2, base=base, alerts={'layer_near': ~base},
                layer_near=np.where(base, .1, .9), exact3=np.zeros(n, bool))
    results = compare(tmp_path/'report', data)
    row = results['models']['protected']['total']
    assert row['lost'] == 0 and row['gained'] == n//4 and row['false'] == n//2
    assert row['brier'] == results['models']['layer_near']['total']['brier']
    assert not results['target_met']
