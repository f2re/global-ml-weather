import numpy as np
import pytest

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.pipeline.io import read_json
from scripts.loss72_export import probabilities
from scripts.recal72_calibrate import apply
from scripts.recal72_pairs import PLAN, one


def test_recal72_pair_rotation_clock_and_map_tampering():
    t = utc('2026-05-22T12:00:00Z')
    grid = build_grid(1)
    centres = latlon(grid.xyz)
    field = np.zeros((25, grid.n_cells, 37, 6), dtype=np.float32)
    field[..., 2] = 10.
    field[..., 3] = -5.
    old = field.copy()
    field[1:, ..., 2] += np.arange(1, 25)[:, None, None]
    coords = np.array([[*centres[2], 50000., 3.], [*centres[4], 25500., 4.5]])
    vectors = np.array([[10., -5.], [10., -5.]])
    batch = dict(coords=coords, obs=vectors, stable=vectors)
    head = read_json(PLAN.parent/'stable72/probability.json')['model']
    cal = {'global': [0., 1.], 'seasonal': [0., 1., .2, 0., 0., 0.]}
    risk = apply(probabilities(field, centres, t, head), t, cal['seasonal'])
    out, diag = one(grid, t, batch, field, old, risk, head, cal, .5)
    np.testing.assert_allclose(out['new_u'], [11., 11.5], atol=2.e-6)
    np.testing.assert_array_equal(out['lead'], [3, 6])
    assert diag['map_max_abs'] < 1.e-12
    with pytest.raises(ValueError, match='probability map'):
        one(grid, t, batch, field, old, 1.-risk, head, cal, .5)
