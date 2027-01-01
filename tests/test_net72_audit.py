from copy import deepcopy

import pytest

from scripts.net72_audit import HOUR, check_network, check_time_filter, origins, overlaps, profile_slice


def test_timed_comparison_must_account_for_every_excluded_scalar():
    row = dict(raw=10, by_site={'site': {'scalars': 11}}, measured_ps={'missing': 1}, humidity_excluded=0)
    base = {'issue': row}
    check_time_filter(base, {'issue': dict(row, unknown_level_time=0)})
    check_time_filter(base, {'issue': dict(row, raw=8, unknown_level_time=2)})
    for wrong in (base, {}, {'issue': dict(row, unknown_level_time=1)},
                  {'issue': dict(row, unknown_level_time=0, humidity_excluded=1)}):
        with pytest.raises(ValueError):
            check_time_filter(base, wrong)


def test_dates_reflect_entire_history_and_horizon():
    t = origins()[0]
    dates = [t-84*HOUR, t+85*HOUR]
    assert list(overlaps(dates, [t]).values()) == [84, 85]


def test_require_actual_new_sites_and_no_leakage():
    stats = {k: dict(sites=sites) for k, sites in
             [('base', ['a']), ('dense', ['a']), ('wide', ['a', 'b']), ('cold', [])]}
    assert check_network(stats, {'c'}, {'b'})['wide'] == 2
    for held, added in [({'c'}, {'d'}), ({'b'}, {'b'})]:
        with pytest.raises(ValueError):
            check_network(stats, held, added)
    changed = deepcopy(stats)
    changed['wide']['sites'] = ['b']
    with pytest.raises(ValueError):
        check_network(changed, set(), {'b'})


def test_joint_gain_requires_both_components_and_observations():
    rows = {k: dict(n=2, rmse=dict(base=3, dense=2, wide=1))
            for k in ('u', 'v', 'height', 'temperature', 'specific_humidity')}
    assert profile_slice({'s': rows}, 's')['both_improved']
    rows['v']['rmse']['wide'] = 2
    assert not profile_slice({'s': rows}, 's')['both_improved']
    rows['v']['n'] = 0
    with pytest.raises(ValueError):
        profile_slice({'s': rows}, 's')
    rows['u']['n'] = 0
    assert profile_slice({'s': rows}, 's')['both_improved'] is None
