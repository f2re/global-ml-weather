import numpy as np
import pytest

from global_weather.grid import build_grid, latlon
from global_weather.providers.upper_air import G0
from global_weather.seasonal_climatology import _enu
from global_weather.vertical import PRESSURE_HPA
from scripts.aviation_wind_height import LEADS, LONG, height_bins, issued, observations, project, summarize


def test_exact_height_boundaries():
    z = np.array([-1, 0, 1999, 2000, 5000, 10000, 16000, 25000, 25001, np.nan])
    assert height_bins((z*G0).astype(np.float32)).tolist() == [-1, 0, 0, 1, 2, 3, 4, 4, 5, -1]


def test_height_does_not_require_initial_phi_or_use_forecast_phi():
    raw = np.full((1, 37, 5), np.nan)
    raw[0, 30, 2:4] = (1., 2.)
    x = dict(time=np.array([0]), coord=np.array([[32., -18.]]), x=raw)
    y = raw.copy()
    y[0, 30, 4] = 26000*G0
    target = dict(time=np.array([43200]), coord=x["coord"], ps=np.array([100000]),
                  offset=np.zeros((1, 37)), y=y)
    long = dict(time=np.array([39600]), leads=LEADS, coord=x["coord"], pred=np.zeros((1, 4, 37, 5)))
    recent = dict(long)
    sample = observations(x, target, long, recent)
    assert sample["lead"].tolist() == [12]
    assert height_bins(sample["phi"]).tolist() == [5]
    recent["time"] = np.array([39601])
    with pytest.raises(ValueError, match="Wrong forecast time"):
        observations(x, target, long, recent)


def test_noaa_no_extrapolation_and_vector_support():
    grid = build_grid(0)
    coord = latlon(grid.xyz)
    basis = np.stack(_enu(*coord.T), axis=1)
    wind = np.zeros((grid.n_cells, 37, 5))
    wind[0, :, 2:4] = (5., -8.)
    mask = np.ones_like(wind, bool)
    levels = np.array([PRESSURE_HPA.index(p) for p in (30, 20, 10, 7, 1)])
    mask[0, levels[0], 3] = False
    actual = project(grid, basis, np.repeat(coord[:1], len(levels), axis=0), levels, wind, mask)
    assert np.isnan(actual[0]).all()
    assert actual[1] == pytest.approx([5., -8.])
    assert actual[2] == pytest.approx([5., -8.])
    assert np.isnan(actual[3:]).all()


def test_common_support_and_empty_samples():
    zeros = np.zeros((3, 2))
    data = dict(truth=zeros, recent=zeros, long=np.array([[3., 4.], [0., 0.], [0., 0.]]),
                persistence=zeros, offset=np.zeros(3), noaa=np.array([[1., 1.], [np.nan, 1.], [1., 1.]]))
    a = summarize(data, np.array([True, True, False]))
    assert a["all"]["n"] == 2
    assert a["all"]["u"]["long"] == pytest.approx(3/np.sqrt(2))
    assert a["with_noaa"]["v"]["long"] == 4.
    assert a["without_noaa"]["n"] == 1
    assert "noaa" not in a["without_noaa"]["v"]
    assert summarize(data, np.zeros(3, bool))["all"] == {"n": 0}


def test_reject_unpinned_issued(tmp_path):
    (tmp_path/"issued.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed archive"):
        issued(tmp_path, LONG)
