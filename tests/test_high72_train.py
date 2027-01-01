from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pytest

from scripts.high72_train import order


def test_equal_exposure_and_no_invented_windows():
    dates = [datetime(y, m, d, tzinfo=timezone.utc) for y in range(2005, 2025)
             for m in (2, 5, 8, 11) for d in range(1, 22 if y > 2022 else 2)]
    perm = order(dates, np.random.default_rng(461), True)
    assert len(perm) == 240 and len(set(perm)) == 96
    assert set(Counter((dates[i].year, dates[i].month) for i in perm).values()) == {3}
    assert np.array_equal(perm, order(dates, np.random.default_rng(461), True))
    assert len(set(order(dates, np.random.default_rng(461), False))) == 240
    for t in (dates[0], dates[0].replace(year=2025)):
        with pytest.raises(ValueError):
            order([*dates[:-1], t], np.random.default_rng(461), True)
