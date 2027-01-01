from datetime import date

import numpy as np
import pytest

from scripts import rank72_data as data
from scripts.rank72_issue import fresh, old_query, retrospective


@pytest.mark.parametrize('name', ['fresh.npz', 'fresh.json', 'exchange.npz', 'high.npz', 'late.npz', 'forecasts.json'])
def test_replay_refuses_partial_output_before_opening_inputs(tmp_path, name):
    path = tmp_path/name
    if name.endswith('.json'):
        path.symlink_to(tmp_path/'missing')
    else:
        path.write_bytes(b'previous')
    with pytest.raises(FileExistsError, match=name):
        if name.startswith('fresh'):
            fresh(tmp_path, *([None]*6))
        else:
            retrospective(tmp_path, *([None]*10))


def test_longitude_used_for_collocation_but_not_saved(monkeypatch):
    def predict(grid, sites, a, field, query):
        assert query['lon'].tolist() == [42]
        return {**query, **{str(i): query['lat'] for i in range(22)}}

    monkeypatch.setattr(data, 'predictors', predict)
    rows = {k: np.array([42, 23]) for k in data.FIELDS}
    rows.update(event=np.array([True, False]), base=np.array([False, True]))
    x = data.block_from_archive(None, None, None, None, rows, 42, dict(pairs=1, events=1))
    assert len(x) == 32 and 'lon' not in x and x['event'].tolist() == [True]


def test_retrospective_collocation_preserves_vectors_and_time():
    batch = dict(coords=np.array([[53., -13., 30000., 3.1]]))
    x = dict(lat=np.array([53.]), pressure=np.array([300.]), lead=np.array([6]))
    for i, (name, prefix) in enumerate([('obs', ''), ('base', 'flow_'), ('stable', 'stable_')]):
        batch[name] = np.array([[i, -i]])
        x[prefix+'u'], x[prefix+'v'] = batch[name].T.copy()
    result = old_query(date(2026, 2, 4), 1, x, batch)
    assert result['hours'].item() == 3.1 and result['v'].item() == -2
    batch['stable'][0, 1] += 1
    with pytest.raises(ValueError, match='Changed order'):
        old_query(date(2026, 2, 4), 1, x, batch)
