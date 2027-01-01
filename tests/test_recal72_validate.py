import numpy as np
import pytest

from scripts.recal72_calendar import candidates
from scripts.recal72_issue import check_field
from scripts.recal72_validate import threshold


def test_no_disjoint_archive_windows():
    assert candidates() == {}


def test_cut_is_optimal_with_season_lead_and_tie_constraints():
    y = np.array([True, True, False, True, True, False, False])
    season = np.array([1, 1, 1, 2, 2, 2, 2])
    lead = np.array([6, 9, 9, 6, 9, 6, 6])
    old = np.array([True, False, True, True, False, False, True])
    flow = np.array([True, True, False, False, True, False, True])
    p = np.array([.8, .3, .4, .5, .4, .2, .2])
    assert threshold(y, p, old, flow, season, lead) == .3
    assert threshold(y, p, old, old, season, lead) == .5
    with pytest.raises(ValueError):
        threshold(y, p*np.nan, old, flow, season, lead)


def test_shifted_initial_mask_and_temperature_rejected():
    ref = np.ones((3, 2, 2, 6))
    wind = ref.copy()
    wind[1:, ..., 2] += 1.
    check_field(wind, ref)
    for t, channel, value in [(0, 2, 0.), (1, 2, np.nan), (1, 0, 0.)]:
        changed = wind.copy()
        changed[t, 0, 0, channel] = value
        with pytest.raises(ValueError):
            check_field(changed, ref)
