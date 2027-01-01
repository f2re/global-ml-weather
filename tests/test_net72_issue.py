import numpy as np
import pytest

from global_weather.pipeline.io import read_json
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_issue import same_initial


def test_calibration_cannot_reuse_an_old_holdout_date():
    cfg = read_json(PLAN)
    assert len(calendar(cfg)) == 8
    cfg['issues'][0] = '2026-01-31T18:00:00Z'
    with pytest.raises(ValueError):
        calendar(cfg)


def test_core_experiment_matches_initial_field_and_mask():
    a = np.zeros((2, 1, 37, 6))
    a[0, :, 0] = np.nan
    b = a.copy()
    b[1, :, 1, 3] = 2.
    same_initial(a, b)
    b[0, :, 1, 3] = 0.001
    with pytest.raises(ValueError):
        same_initial(a, b)
    b = a.copy()
    b[0, :, 0, 2] = 1.
    with pytest.raises(ValueError):
        same_initial(a, b)
