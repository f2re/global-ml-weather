import numpy as np
import pytest

from global_weather.pipeline.io import read_json, sha256
from scripts.flow72_issue import PLAN, IDENTITY, check_inputs, save, schedule, stamp


@pytest.mark.parametrize('bad', ['calendar', 'normalization', 'leak', 'empty'])
def test_analysis_identity(bad):
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    meta = dict.fromkeys(IDENTITY, 'digest')
    cases = {stamp(t, 'both'): dict(sites=['site'], station_values=2) for t in dates}
    row = dict(cases=cases, test_read=False, plan=sha256(PLAN), parent=meta.copy())
    assert check_inputs(cfg, row, meta) == dates
    if bad == 'calendar':
        cases.popitem()
    elif bad == 'leak':
        row['test_read'] = True
    elif bad == 'empty':
        next(iter(cases.values()))['sites'] = []
    else:
        row['parent']['norms'] = 'changed'
    with pytest.raises(ValueError):
        check_inputs(cfg, row, meta)


def test_exact_persistence(tmp_path):
    x = np.array([[0., 2., np.nan]])
    digest = save(tmp_path, 'persistence', np.broadcast_to(x, (25, 3)))
    path = tmp_path/'persistence.npy'
    assert digest == sha256(path)
    np.testing.assert_equal(np.load(path), np.repeat(x, 25, 0))
    with pytest.raises(FileExistsError):
        save(tmp_path, 'persistence', x)
