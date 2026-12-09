from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pytest

from global_weather import forecast_depiction as depiction
from global_weather.grid import build_grid
from global_weather.pipeline.io import sha256
from global_weather.vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES

ISSUE = datetime(2025, 12, 31, 12, tzinfo=timezone.utc)
LEVEL = PRESSURE_HPA.index(500)
LEADS = list(range(0, 73, 3))


def write_joint_forecast(directory, *, future_targets_read=False, mask_dtype=bool,
                         nonfinite=False, reorder=False):
    grid = build_grid(0)
    pressure_pa = np.asarray(PRESSURE_HPA) * 100
    shape = (len(LEADS), grid.n_cells, len(pressure_pa), len(PROFILE_VARIABLES))
    values = np.full(shape, np.nan, dtype=np.float32)
    mask = np.zeros(shape, dtype=mask_dtype)

    values[8, 0, LEVEL, 0] = np.nan if nonfinite else 246.0
    values[8, 1, LEVEL, 0] = 9999.0  # Masked sentinel must never control the colour range.
    values[16, :, LEVEL, 0] = 250.0
    mask[8, 0, LEVEL, 0] = True
    mask[16, :, LEVEL, 0] = True
    values[:, :, LEVEL, 1] = 0.001
    mask[:, :, LEVEL, 1] = True

    forecast = directory / "forecast.npz"
    coordinates = grid.xyz[::-1] if reorder else grid.xyz
    np.savez_compressed(forecast, profiles=values, profile_variable_mask=mask, xyz=coordinates,
                        lead_hours=np.asarray(LEADS), pressure_pa=pressure_pa)
    metadata = {
        "schema": "joint-observation-research-forecast-1", "issue_time": ISSUE.isoformat(),
        "lead_hours": LEADS, "valid_times": [(ISSUE + timedelta(hours=lead)).isoformat() for lead in LEADS],
        "profile_variables": list(PROFILE_VARIABLES), "profile_units": list(PROFILE_UNITS),
        "pressure_pa": pressure_pa.tolist(), "mesh_level": grid.level,
        "grid_cells": grid.n_cells, "grid_fingerprint": grid.fingerprint,
        "forecast_npz_sha256": sha256(forecast), "checkpoint_sha256": "c" * 64,
        "future_targets_read": future_targets_read,
    }
    (directory / "forecast.json").write_text(json.dumps(metadata))
    return forecast


def test_joint_preview_retains_per_variable_masks_and_valid_utc(tmp_path):
    source = write_joint_forecast(tmp_path)
    values, report = depiction.read_forecast_maps(tmp_path, ISSUE.isoformat())
    assert values.shape == (3, 36, 72)
    assert values[0].count() > 0 and values[0].count() < values[0].size
    np.testing.assert_array_equal(values[0].compressed(), 246.0)
    assert not np.ma.getmaskarray(values[1]).any()
    np.testing.assert_array_equal(values[1].compressed(), 250.0)
    assert values[2].count() == 0
    assert report["unit"] == "K"
    assert report["forecast_sha256"] == sha256(source)
    assert report["leads"][0]["valid_time"] == "2026-01-01T12:00:00+00:00"
    assert report["leads"][2]["valid_time"] == "2026-01-03T12:00:00+00:00"
    assert report["leads"][2]["minimum"] is None and report["leads"][2]["maximum"] is None


@pytest.mark.parametrize(("options", "message"), [
    ({"future_targets_read": True}, "no target reads"),
    ({"mask_dtype": np.uint8}, "layout, shape or dtype differs"),
    ({"nonfinite": True}, "nonfinite on declared forecast support"),
    ({"reorder": True}, "coordinates or ordering differ"),
])
def test_reject_inconsistent_forecast_archive(tmp_path, options, message):
    write_joint_forecast(tmp_path, **options)
    with pytest.raises(ValueError, match=message):
        depiction.read_forecast_maps(tmp_path, ISSUE.isoformat())


def test_reject_hash_mismatch_before_opening_forecast(tmp_path):
    archive = write_joint_forecast(tmp_path)
    archive.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Изменён исходный файл"):
        depiction.read_forecast_maps(tmp_path, ISSUE.isoformat())


def test_snapshot_preserves_model_support_classification(tmp_path):
    grid = build_grid(4)
    shape = (len(LEADS), grid.n_cells, len(PRESSURE_HPA), len(PROFILE_VARIABLES))
    values = np.zeros(shape, dtype=np.float32)
    values[:, :, LEVEL, 0] = 265
    mask = np.zeros(shape, dtype=bool)
    mask[16, :, LEVEL, 0] = True
    archive = tmp_path / ISSUE.strftime("%Y%m%dT%H%M%SZ.npz")
    np.savez_compressed(archive, profiles=values, profile_norm_mask=mask)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "architecture": "joint-measured-coupled-trend-v1", "checkpoint_sha256": "e" * 64,
        "grid_fingerprint": grid.fingerprint, "horizon_hours": 72, "future_targets_read": False,
        "windows": [{"issue": ISSUE.isoformat(), "filename": archive.name, "forecast_sha256": sha256(archive)}],
    }))

    fields, report = depiction.read_forecast_maps(tmp_path, ISSUE.isoformat())
    assert fields[0].count() == fields[2].count() == 0
    np.testing.assert_array_equal(fields[1].compressed(), 265)
    assert report["source_contract"] == "joint-measured-coupled-trend-v1"
    assert report["mask_source"] == "profile_norm_mask"
    assert report["scientific_acceptance"] is False


def test_cli_records_figure_hash_and_refuses_to_overwrite(tmp_path, monkeypatch):
    write_joint_forecast(tmp_path)
    output = tmp_path / "depiction"
    binary = b"test stub for PNG writer"
    monkeypatch.setattr(depiction, "render_maps", lambda fields, report, path: path.write_bytes(binary))
    args = ["--source", str(tmp_path), "--issue", ISSUE.isoformat(), "--output", str(output)]
    assert depiction.main(args) == 0
    assert (output / "forecast.png").read_bytes() == binary
    metadata = json.loads((output / "depiction.json").read_text())
    assert metadata["figure"]["sha256"] == sha256(output / "forecast.png")
    with pytest.raises(FileExistsError):
        depiction.main(args)


def test_manifest_validation_happens_before_reading_a_nonregular_path(tmp_path):
    import os

    os.mkfifo(tmp_path / "forecast.json")
    with pytest.raises(ValueError, match="bounded regular file"):
        depiction.read_forecast_maps(tmp_path, ISSUE.isoformat())


def test_render_failure_leaves_the_requested_destination_free(tmp_path, monkeypatch):
    write_joint_forecast(tmp_path)
    output = tmp_path / "depiction"

    def interrupted_render(fields, report, path):
        path.write_bytes(b"partial")
        raise OSError("render failed")

    monkeypatch.setattr(depiction, "render_maps", interrupted_render)
    with pytest.raises(OSError, match="render failed"):
        depiction.depict_forecast(tmp_path, ISSUE.isoformat(), output)
    assert not output.exists()
