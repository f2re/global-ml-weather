"""Synthetic geometry and units only. These are not weather scores."""
import numpy as np
import pytest
from scipy.io import netcdf_file

from global_weather.grid import build_grid
from global_weather.profile_physics import RD
from scripts.issue_real_fields import LEADS, PRESSURE, derived, write_fields


def test_ideal_density_speed_and_separate_support():
    fields = np.zeros((1, 1, 37, 6), np.float32)
    fields[..., 0] = 300.
    fields[..., 2:4] = [3., -4.]
    fields[..., 1, 1] = .01
    valid = np.ones_like(fields, bool)
    valid[..., 2, 1] = False
    valid[..., 3, 2] = False
    result = derived(fields, valid)
    rho, thermal, *_ = result["air_density"]
    speed, wind, *_ = result["wind_speed"]
    assert rho[0, 0, 0] == pytest.approx(100000/(RD*300))
    assert rho[0, 0, 1] < 97500/(RD*300)
    assert np.isnan(rho[0, 0, 2]) and not thermal[0, 0, 2] and wind[0, 0, 2]
    assert not wind[0, 0, 3] and thermal[0, 0, 3]
    assert np.all(speed[wind] == 5)
    fields[..., 1] = 1
    with pytest.raises(ValueError, match="thermodynamic"):
        derived(fields, valid)


def test_native_grid_roundtrip_station_offsets_and_analysis(tmp_path):
    grid = build_grid(0)
    fields = np.zeros((25, grid.n_cells, 37, 6), np.float32)
    fields[..., 0] = 270.
    fields[..., 5] = -.25
    masks = np.ones_like(fields, bool)
    masks[0, 1, 0] = False
    stations = np.asarray([[66., 16.], [51., -20.]])
    native = np.broadcast_to([270., 260., 1., 2., 99500., 100000.], (25, 2, 6)).copy()
    counts = np.ones_like(native, int)
    counts[:, 0, 4] = 0
    trained = np.ones((37, 5), bool)
    trained[-1, 1] = False
    params = dict(grid=grid, stations=stations, ids=["STA1", "B"],
                  static=dict(elevation_m=np.zeros(grid.n_cells), land_mask=np.zeros(grid.n_cells, bool)),
                  fields=fields, masks=masks, trained=trained, native=native, monthly_counts=counts,
                  checkpoint="0"*64, revision="1"*40)
    path = tmp_path/"fields.nc"
    info = write_fields(path, **params)
    assert info["air_density"]["valid"] == fields[..., 0].size-1
    assert info["station_pressure"]["valid"] == 25
    with netcdf_file(path, "r", mmap=False) as nc:
        v = nc.variables
        assert np.array_equal(v["time"][:], LEADS)
        assert np.array_equal(v["pressure"][:], PRESSURE)
        assert np.array_equal(v["is_analysis"][:], LEADS == 0)
        assert v["temperature"].dimensions == ("time", "cell", "pressure")
        assert v["station_id"][0].tobytes() == b"STA1"
        assert v["omega"].units == b"Pa s-1"
        assert v["omega"][1, 1, 0] == -.25
        assert v["specific_humidity_training_support"][-1] == 0
        assert np.isnan(v["station_pressure"][:, 0]).all()
        assert np.isfinite(v["station_pressure"][:, 1]).all()
        assert np.isnan(v["temperature"][0, 1, 0])
        assert not v["wind_speed_mask"][0, 1, 0]
    native[:, 0, 1] = 271.
    with pytest.raises(ValueError, match="Invalid station"):
        write_fields(tmp_path/"invalid.nc", **params)
