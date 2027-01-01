"""Guard the off-hour diagnostic from accidental use of forecast frames or new dates."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import net72_sync as sync


def test_synoptic_origins_are_bound_to_registered_releases():
    dates = sync.origins()
    assert len(dates) == 8 and {t.hour for t in dates} == {0, 12}
    assert [t+6*sync.HOUR for t in dates] == sync.calendar(sync.read_json(sync.PLAN))


def test_decode_at_issue_only_and_mask_underground():
    raw = torch.ones(2, 37, 6)

    def decode(state, delta, a, step):
        assert step == 0
        return raw.clone(), None

    net = SimpleNamespace(decode=decode, terrain=torch.tensor([-1., 1.]))
    a = {'state': None, 'delta': None}
    x = sync.frame(net, a)
    assert np.isfinite(x[0]).all() and np.isnan(x[1]).all()
    raw[0, 0, 1] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        sync.frame(net, a)


def test_no_forecast_or_changed_alias(tmp_path):
    grid = SimpleNamespace(n_cells=2)
    path = tmp_path/'wide.npy'

    def current():
        return {'files': dict(wide=sync.sha256(path), new=sync.sha256(path))}

    np.save(path, np.ones((1, 2, 37, 6)))
    case = current()
    assert sync.read_frames(tmp_path, case, grid, ['wide'])['wide'].shape[0] == 1
    case['files']['new'] = '0'*64
    with pytest.raises(ValueError, match='fields differ'):
        sync.read_frames(tmp_path, case, grid, ['wide'])
    np.save(path, np.ones((25, 2, 37, 6)))
    with pytest.raises(ValueError, match='one synoptic'):
        sync.read_frames(tmp_path, current(), grid, ['wide'])
