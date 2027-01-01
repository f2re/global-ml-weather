from collections import Counter

import pytest

from scripts.layer72_calendar import calendar, times
from scripts.season72_history import times as prior


def test_frozen_windows_and_history_guard():
    val, test = times('validation'), times('test')
    assert len(val) == 72 and len(test) == 144 and not set(val).intersection(test)
    assert len(calendar(sorted(val+test), prior())) == 216
    for split, n in [(val, 6), (test, 12)]:
        assert Counter(t.month for t in split) == {i: n for i in range(1, 13)}
        assert Counter(t.hour for t in split) == {h: n*3 for h in (0, 9, 12, 21)}
    with pytest.raises(ValueError, match='Overlapping'):
        calendar(times(), prior()+val[:1])
    with pytest.raises(ValueError, match='incomplete'):
        calendar(test, prior())
