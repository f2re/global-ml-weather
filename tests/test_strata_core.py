import numpy as np
import pytest
import torch

from global_weather.flow_core import prepare_flow
from global_weather.pipeline.io import read_json, sha256
from global_weather.strata_extremes import prepare_pairs
from scripts.strata72_train import PLAN, choose, model, optimizer, params, restore_epoch, window
from test_anomaly_core import example


def sample(**flags):
    torch.manual_seed(461)
    parent, grid, item = example()
    shared = {k: getattr(parent, k) for k in ('std', 'terrain', 'surface_std', 'pressure', 'cells', 'xyz')}
    for k in ('dynamic', 'surface', 'tendency'):
        shared[k] = getattr(parent, k).state_dict()
    return model(grid, shared, read_json(PLAN), parent, **flags), grid, item


def test_knot_response_and_wind_refresh_without_future():
    core, grid, (a, _, _) = sample()
    response = core.amplitudes()
    assert response.shape == (37, 2)
    assert response[0].tolist() == [.125, .0625]
    assert response[-1].tolist() == [.5, .03125]
    a['background'] = a['background'].clone()
    a['background'][1:, ..., 2:4] = torch.nan
    dynamic = core.step(a['state'], a['delta'], a, 0)
    frozen, _, _ = sample(moving=False)
    prepared = prepare_flow(grid, a, frozen.terrain)
    fixed = frozen.step(a['state'], a['delta'], prepared, 0)
    torch.testing.assert_close(dynamic[1], fixed[1])
    a['background'][1, ..., 2:4] = 90
    assert not torch.equal(dynamic[1], core.step(a['state'], a['delta'], a, 1)[1])
    with pytest.raises(ValueError):
        core.step(a['state'], a['delta'], a, 24)


def test_resume_after_segmented_window_and_identity(tmp_path):
    core, grid, item = sample()
    pairs = {k: prepare_pairs(r, item[0]['issue']) for k, _, r, _, _ in item[2]}
    rng = np.random.default_rng(461)
    opt = optimizer(core, read_json(PLAN))

    def step(net, optim):
        optim.zero_grad(set_to_none=True)
        v, _, n = window(net, grid, item, .2, strata=(.05, pairs))
        assert np.isfinite(v).all() and n[:, 1].sum() == 1
        assert net.adjustment.grad.norm() > 0
        optim.step()

    step(core, opt)
    path = tmp_path/'epoch-001.pt'
    torch.save(dict(parameters=params(core), optimizer=opt.state_dict(), identity={'seed':461},
                    epoch=1, variant='new', rng=rng.bit_generator.state), path)
    row = dict(epoch=1, file=path.name, sha256=sha256(path))
    other, _, _ = sample()
    second = optimizer(other, read_json(PLAN))
    generator = np.random.default_rng(0)
    restore_epoch(other, tmp_path, row, {'seed':461}, 'new', second, generator)
    assert rng.random() == generator.random()
    step(core, opt)
    step(other, second)
    for k, p in params(core).items():
        assert torch.equal(p, params(other)[k])
    with pytest.raises(ValueError):
        restore_epoch(other, tmp_path, row, {'seed':462}, 'new')


def test_epoch_selection_first_minimum():
    items = [dict(epoch=i, validation=dict(objective=.2)) for i in [1, 2]]
    assert choose(items, 2)['epoch'] == 1
    with pytest.raises(ValueError):
        choose(items, 3)
