import numpy as np
import pytest
import torch

from global_weather.pipeline.io import atomic_json, digest, sha256
from scripts.high72_issue import EXTENDED, ORIGINAL, PLAN, issue_group, risk_receipt
from scripts.high72_train import model
from test_exchange72_train import fixture


@torch.no_grad()
def test_output_keeps_thermal_control_and_recomputes_omega(tmp_path):
    grid, shared, parent, a, _ = fixture()
    nets = {k: model(grid, shared, parent, 0. if k == 'base' else .04,
                     None if k in ('base', 'full') else 100)
            for k in ('base', 'full', 'upper', 'standard', 'new')}
    for names in (ORIGINAL, EXTENDED):
        files, diag = issue_group(names, a, nets, grid, parent.terrain.numpy(), tmp_path)
        assert set(names) <= files.keys()
        for k in names:
            if k not in ('base', 'full'):
                assert diag[k]['exchange']['closed_level_max_change_ms'] == 0
            field = np.load(tmp_path/(k+'.npy'))
            assert np.isfinite(field[1:, ..., 5]).any()
            ref = np.load(tmp_path/'base.npy')
            np.testing.assert_equal(field[..., [0, 1, 4]], ref[..., [0, 1, 4]])
    assert (tmp_path/'persistence.npy').is_file()


def test_refuse_changed_probability_or_choice(tmp_path):
    f = tmp_path/'probability.json'
    params = {'threshold': .4}
    record = dict(model=params, plan=sha256(PLAN), risk_model=digest(params), choice='fixed', test_read=False)
    atomic_json(f, record)
    assert risk_receipt(tmp_path, sha256(f), 'fixed') == record
    with pytest.raises(ValueError):
        risk_receipt(tmp_path, sha256(f), 'different')
    atomic_json(f, dict(record, model={'threshold': .45}))
    with pytest.raises(ValueError):
        risk_receipt(tmp_path, sha256(f), 'fixed')


def test_inactive_extra_stations_preserve_original_precision_and_increment():
    from global_weather.grid import build_grid
    from global_weather.station_wind_analysis import update
    from scripts.season72_prepare import extend_wind

    grid = build_grid(2)
    pressure = np.array([95000., 90000.])
    above = np.ones((grid.n_cells, 2), bool)
    delta = np.zeros((*above.shape, 5), dtype=np.float32)
    raw = np.zeros((12, 1, 6), dtype=np.float32)
    raw[-1, 0, 2:5] = [10.1, .7, 95000.]
    valid = np.ones_like(raw, dtype=bool)
    orig = (np.array([[1.031, .75]], dtype=np.float32), raw, valid, raw*.0123, valid)
    extra = (np.zeros((1, 2)), raw, ~valid, raw.astype(float), valid)
    expanded = extend_wind(orig, extra)
    assert all(x.dtype == y.dtype for x, y in zip(orig, expanded, strict=True))
    before = update(grid, orig[0], pressure, above, delta, *orig[1:])
    after = update(grid, expanded[0], pressure, above, delta, *expanded[1:])
    assert before[1] == after[1] and before[0].any()
    np.testing.assert_array_equal(before[0], after[0])


def test_allow_changed_measurements_only_in_revised_archives():
    from scripts.flow72_inputs import compare_station

    x = np.zeros((12, 2, 6))
    m = np.ones_like(x, dtype=bool)
    y = x.copy()
    y[-1, 1, 2] = 1
    assert compare_station(x, m, (y, m), revised=np.array([False, True]))['mismatched'] == 1
    with pytest.raises(ValueError):
        compare_station(x, m, (y, m), revised=np.array([True, False]))
