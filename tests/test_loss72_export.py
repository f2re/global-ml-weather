"""LOSS72 NetCDF round trips with distinct synthetic sources for wind and alerts."""
import numpy as np
import pytest
from scipy.io import netcdf_file

from global_weather.grid import build_grid
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, read_json, sha256
from scripts import loss72_export as exporter
from scripts.loss72_risk import EXPANDED_SCHEMA


ISSUE = utc("2026-01-27T06:00:00Z")


def sample(grid):
    stable = np.empty((25, grid.n_cells, 37, 6), dtype=np.float32)
    stable[:] = [270., .001, 45., 0., 500., -.02]
    stable[1, 0, 0, 3] = np.nan
    damp = stable.copy()
    damp[1:, ..., 2] = 15.
    # Only the normalized speed coefficient is active.
    model = dict(schema=EXPANDED_SCHEMA, coefficients=[0., 1.] + [0.]*47,
                 calibration=dict(slope=1., offset=0.), threshold=.61234567891234)
    return stable, damp, model


def test_pinned_export_and_independent_probability(tmp_path, monkeypatch):
    grid = build_grid(0)
    stable, damp, model = sample(grid)
    key = exporter.stamp(ISSUE, "both")
    run, parent = tmp_path/"run", tmp_path/"parent"
    for folder, name, field in [(run, "damp", damp), (parent, "new", stable)]:
        (folder/"issued"/key).mkdir(parents=True)
        np.save(folder/"issued"/key/(name+".npy"), field, allow_pickle=False)
    a, b = sha256(run/"issued"/key/"damp.npy"), sha256(parent/"issued"/key/"new.npy")
    monkeypatch.setattr(exporter, "build_grid", lambda level: grid)
    monkeypatch.setattr(exporter, "schedule", lambda cfg: ([ISSUE], {}))
    monkeypatch.setattr(exporter, "PLAN", tmp_path/"plan.json")
    monkeypatch.setattr(exporter, "PARENT", tmp_path/"stable.json")
    atomic_json(exporter.PARENT, dict(issues=[ISSUE.isoformat()]))
    record = parent/"issued/issued.json"
    atomic_json(record, dict(plan=sha256(exporter.PARENT), choice="a"*64,
                             grid=grid.fingerprint, test_read=False, cases={key: dict(files=dict(new=b))}))
    atomic_json(exporter.PLAN, dict(stable_plan=sha256(exporter.PARENT), issued=sha256(record), choice="a"*64))
    plan = sha256(exporter.PLAN)
    atomic_json(run/"heads.json", dict(plan=plan, test_read=False, vector={"strength": .5},
                                       risk=dict.fromkeys(exporter.VARIANTS, model), selected="expanded"))
    heads = sha256(run/"heads.json")
    path = run/"issued/issued.json"
    atomic_json(path, dict(plan=plan, heads=heads, parent=sha256(record), grid=grid.fingerprint,
                           test_read=False, cases={key: dict(files=dict(damp=a))}))
    exporter.export(run, parent, sha256(path))
    folder = run/"netcdf"
    index = read_json(folder/"index.json")
    out = folder/(key+".nc")
    assert index["files"] == {out.name: sha256(out)}
    assert index["risk_model_sha256"] == digest(model)
    assert index["scientific_acceptance"] is False
    with netcdf_file(out, "r", mmap=False) as nc:
        assert nc.heads_sha256 == heads.encode()
        assert nc.source_sha256 == a.encode()
        assert nc.probability_source_sha256 == b.encode()
        assert nc.alert_probability_threshold == model["threshold"]
        assert nc.variables["u"][1, 0, 1] == 15.
        assert nc.variables["u_mask"][1, 0, 0] == 1
        assert nc.variables["v_mask"][1, 0, 0] == 0
        p = nc.variables[exporter.RISK][:]
        assert np.isnan(p[0]).all() and np.isnan(p[1, 0, 0])
        assert p[1, 0, 1] == pytest.approx(1./(1. + np.exp(-1.)), abs=1.e-13)
        np.testing.assert_array_equal(nc.variables[exporter.RISK+"_mask"][:], np.isfinite(p))
    with pytest.raises(FileExistsError):
        exporter.export(run, parent, sha256(path))
    with pytest.raises(ValueError, match="Changed input"):
        exporter.export(run, parent, "0"*64)


def test_reject_changed_mask_and_threshold(tmp_path):
    grid = build_grid(0)
    stable, damp, model = sample(grid)
    path = tmp_path/"case.nc"
    with pytest.raises(ValueError, match="threshold"):
        exporter.write(path, grid, ISSUE, damp, stable, dict(model, threshold=np.nan), {})
    damp[1, 0, 0, 3] = 0.
    with pytest.raises(ValueError, match="support"):
        exporter.write(path, grid, ISSUE, damp, stable, model, {})
    assert not path.exists()
