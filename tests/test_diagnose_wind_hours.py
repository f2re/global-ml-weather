from collections import Counter

from scripts.diagnose_wind_hours import HOUR, START, STOP, shifted


def test_balanced_causal_train_windows():
    windows = shifted()
    assert len(windows) == 1448
    assert Counter(t.hour for t in windows) == {h:362 for h in (0, 6, 12, 18)}
    assert windows == sorted(set(windows))
    assert START+54*HOUR <= windows[0] < windows[-1] < START+(STOP-114)*HOUR
