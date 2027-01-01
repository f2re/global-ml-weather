import numpy as np
import pytest

from global_weather.observations import utc
from scripts.grid72_report import ALL, resample, score, stack


def test_check_all_leads_and_separate_validation_veto():
    dates = [utc(f'2026-{m:02d}-01T12:00:00Z') for m in (1, 2, 3, 4, 6, 7, 9, 10)]
    data = dict(issue=np.repeat(np.arange(8), 2), panel=np.full(16, 'main'),
                coords=np.tile([0., 0., 50000., 10.], (16, 1)), z=np.ones(16))
    for name in ('base', 'stable', 'gfs', 'noaa', 'persistence', 'obs'):
        data[name] = np.tile([[30., 0.], [0., 0.]], (8, 1))
    data.update({k: np.tile([.9, .1], 8) for k in ALL})
    data['stable_map'] = np.tile([.8, .6], 8)
    fit = dict(selected='grid_mixed', models={k: dict(threshold=.5) for k in ALL}, validation_guard=False)
    result = score(data, fit, dates, False)
    assert result['total']['events'] == 8 and result['by_lead']['12']['n'] == 16
    assert result['by_lead']['3']['grid_bce']['far'] is None
    assert result['decision']['warning_guard'] and result['decision']['brier']
    assert not result['decision']['joint'] and not result['decision']['strict_flow']
    assert result['paired_95']['far'] == [-.5, -.5]
    data['obs'][0, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        score(data, fit, dates, False)


def test_dropped_release_or_panel_column():
    with pytest.raises(ValueError, match='release'):
        resample([{}]*5, 'grid_mixed', True)
    with pytest.raises(ValueError, match='panels'):
        stack([dict(coords=[]), dict(obs=[])])
