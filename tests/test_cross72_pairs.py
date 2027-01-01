from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.grid import build_grid
from global_weather.pipeline.io import read_json
from scripts.cross72_pairs import PLAN, maps, seal


def test_cross_map_support_and_frozen_core():
    grid = build_grid(1)
    uv = np.zeros((25, grid.n_cells, 37, 6), dtype=np.float32)
    uv[2, 1, 5, 2] = np.nan
    saved = uv.copy()
    t = datetime(2026, 1, 3, tzinfo=timezone.utc)
    model = read_json(PLAN.parent/'stable72/probability.json')['model']
    cal = read_json(PLAN.parent/'recal72/calibration.json')
    result = maps(uv, grid, t, model, cal)
    np.testing.assert_array_equal(saved, uv)
    assert not np.isclose(result['global'][1, 0, 0], result['seasonal'][1, 0, 0], atol=1e-15)
    for values in result.values():
        assert np.isnan(values[0]).all() and np.isnan(values[2, 1, 5])


def test_existing_issuance_is_never_overwritten(tmp_path):
    (tmp_path/'issued.json').write_text('{}')
    with pytest.raises(FileExistsError):
        seal(tmp_path, tmp_path, tmp_path, tmp_path)
