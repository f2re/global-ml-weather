from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.pipeline.io import read_json, sha256
from scripts import net72_initial as ni
from scripts.net72_external import PANEL
from scripts.net72_report import compare, PLAN
from scripts.net72_issue import METHODS


def test_release_resampling_counts_squared_error_before_pooling():
    blocks = [dict(n=1, rmse={'new': 0., 'wide': 1.}),
              dict(n=3, rmse={'new': 2., 'wide': 1.}),
              dict(n=0, rmse={'new': None, 'wide': None})]
    r = compare(blocks, 'new', 'wide')
    assert r['n'] == 4 and r['wins'] == 1 and r['releases'] == 2
    assert r['delta'] == pytest.approx(3**.5-1)
    assert r['interval95'] == [-1., 1.]
    assert compare(blocks[2:], 'new', 'wide') is None


def test_extra_panel_rejects_improper_site_or_receipt():
    cfg = read_json(PLAN)
    panel = read_json(PANEL)
    assert panel['parent'] == sha256(PLAN)
    assert not set(panel['holdout']).intersection(cfg['holdout']+cfg['new_sites'])
    cfg['holdout'] = panel['holdout']
    dates = list(map(ni.utc, cfg['issues']))
    seal = dict(cases={ni.stamp(t, 'both'): dict(input_sites=[], files=dict.fromkeys(METHODS))
                       for t in dates}, plan=sha256(PLAN), grid='grid', test_read=False)
    hold = dict(sources=dict.fromkeys(panel['holdout']), absent={}, format={'sha256': ni.FORMAT},
                plan=sha256(PANEL))
    args = cfg, dates, seal, hold, SimpleNamespace(fingerprint='grid')
    ni.validate(*args, panel=PANEL)
    with pytest.raises(ValueError):
        ni.validate(*args)
    next(iter(seal['cases'].values()))['input_sites'].append(panel['holdout'][0])
    with pytest.raises(ValueError, match='leakage'):
        ni.validate(*args, panel=PANEL)


def test_separate_exact_and_asynchronous_levels_with_measured_surface():
    t = datetime(2026, 1, 25, 6, tzinfo=timezone.utc)
    coords = np.array([[50, 0, 70000, age, known, 3000] for age, known in [(0, 1), (0, 0), (.25, 1), (4, 1)]])
    data = np.ones((4, 1+len(ni.METHODS), 5))
    tables = ni.summarize(coords, data, np.zeros(4, int), [t])
    assert tables['exact_t0']['u']['n'] == 2
    assert tables['exact_with_surface']['u']['n'] == 1
    assert tables['within_30min_with_surface']['u']['n'] == 2
