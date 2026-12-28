"""Compare sealed 72 h BOTH rollouts on the same retrospective WP measurements."""
from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np

from global_weather.joint_observation_data import admitted_profiles
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_physics import _collocation
from global_weather.providers.upper_air import G0
from global_weather.station_climatology import StationClimatology
from scripts.aviation_assimilation import WP, profile_scores, station_scores, wind_growth
from scripts.issue_real_fields import ISSUE, LEADS
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_extremes import load
from scripts.score_wind_extremes import verified


def inventory(issued, checkpoint, matrix=None):
    if (utc(issued["issue"]) != ISSUE or issued["hours"] != 72 or issued["wp_sha256"] != WP
            or issued["checkpoint_sha256"] != checkpoint or issued["target_windows_read"] is not False):
        raise ValueError("Different forecast issue, horizon, inputs or checkpoint")
    if matrix is not None:
        expected = {arm + "_" + mode + ".npz" for arm in ("cold", "both") for mode in matrix}
        if ("base" not in matrix or len(matrix) < 2 or len(set(matrix)) != len(matrix)
                or not all(re.fullmatch(r"[A-Za-z0-9_]+", name) for name in matrix)
                or set(issued["files"]) != expected):
            raise ValueError("Incomplete cold and joint matrix")
        return issued["files"]
    files = {}
    for name, digest in issued["files"].items():
        if name.startswith("both_"):
            if not re.fullmatch(r"both_[A-Za-z0-9_-]+\.npz", name):
                raise ValueError("Invalid BOTH forecast name")
            files[name] = digest
    if "both_base.npz" not in files or len(files) < 2:
        raise ValueError("Need both_base and at least one comparison")
    return files


def wind_bands(rows):
    """Require a unique measured geopotential at the wind sample's launch, time and level."""
    heights = {}
    for row in rows:
        if row["variable"] == "geopotential" and (key := _collocation(row)) is not None:
            heights[key] = np.nan if key in heights else row["value"]
    limits = (2000, 5000, 10000, 15000, 20000, 25000)
    bands = {str(top): [] for top in limits}
    bands["gt25"] = []
    for row in rows:
        if row["variable"] not in ("u", "v"):
            continue
        phi = heights.get(_collocation(row), np.nan)
        if np.isfinite(phi):
            band = next((str(top) for top in limits if phi <= top * G0), "gt25")
            bands[band].append(row)
    return bands


def upper_wind(rows):
    return wind_bands(rows)["gt25"]


def run(training, wp, additional, folder, output, receipt, *, loaded=None, matrix=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest = pinned(wp / "manifest.json", WP)
    if utc(manifest["issue"]) != ISSUE or manifest["future_targets_read"] is not False:
        raise ValueError("Unexpected WP reference")
    issued = pinned(folder / "issued.json", receipt)
    files = inventory(issued, manifest["checkpoint_sha256"], matrix)
    arms = tuple(Path(name).stem for name in files)
    fields, station = {}, {}
    for name, arm in zip(files, arms, strict=True):
        arrays = read_arrays(verified(folder / name, files[name]))
        fields[arm], station[arm] = arrays["profiles"], arrays["stations"]

    inputs = read_arrays(verified(wp / "inputs.npz", manifest["files"]["inputs.npz"]))
    profiles = read_json(verified(wp / "profile_inputs.json", manifest["files"]["profile_inputs.json"]))
    model, data = load(training) if loaded is None else loaded
    ident = model.frozen_metadata["identity"]
    if (model.frozen_checkpoint_sha256 != manifest["checkpoint_sha256"]
            or model.grid.fingerprint != manifest["grid_fingerprint"]
            or model.climatology.fingerprint != manifest["climate_sha256"]
            or data.profile.manifest_sha256 != manifest["profile_data_sha256"]
            or ident["station_climatology_sha256"] != manifest["station_norm_sha256"]
            or ident["norm_sha256"] != manifest["profile_norm_sha256"]
            or model.static_fingerprint != manifest["static_sha256"]):
        raise ValueError("Incompatible verification inputs")
    climate = StationClimatology.load(ident["station_climatology_path"])
    pinned(additional / "surface/dataset.json", manifest["station_data"]["dataset_sha256"])
    archive = ObservationDataset(additional / "surface")
    if (not np.array_equal(inputs["station_latlon"], archive.latlon)
            or not np.array_equal(data.surface.latlon, archive.latlon)
            or archive.manifest["hourly_sha256"] != manifest["station_data"]["hourly_sha256"]):
        raise ValueError("Different additional station archive")
    for arm in arms:
        if (fields[arm].shape != (len(LEADS), model.grid.n_cells, 37, 6)
                or station[arm].shape != (len(LEADS), len(archive.latlon), 6)
                or np.isinf(fields[arm]).any() or np.isinf(station[arm]).any()):
            raise ValueError(f"Incompatible issued arrays for {arm}")
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    raw = data.profile.records(ISSUE, ISSUE + 72 * HOUR, split="test")
    rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
    stratified = {}
    for band, winds in wind_bands(rows).items():
        stats = profile_scores(model, fields, common, profiles, winds, expected_arms=arms) if winds else {}
        stratified[band] = {k: stats.get(k, {"targets": 0, "n": 0}) for k in ("u", "v")}
    summary = dict(
        issued_sha256=receipt, files=files, issue=ISSUE.isoformat(), forecast_hours=LEADS.tolist(),
        retrospective=True, independent_issues=1, scientific_acceptance=False, model_selection=False,
        support=("All BOTH forecasts" if matrix is None else "All cold and both forecasts")
        + ", common geometry before IGRA sampling. P1 unqualified.",
        climate="Profiles: NOAA on covered pairs. Stations: train station-month means.",
        height="Measured IGRA geopotential > 25000 m * g0. U and V scored separately.",
        wind=wind_growth(fields, common),
        profiles=profile_scores(model, fields, common, profiles, rows, expected_arms=arms),
        stations=station_scores(archive, station, inputs, climate, expected_arms=arms),
        height_bands_upper_inclusive_m=stratified, gt25=stratified["gt25"],
    )
    data.verify()
    model.climatology.verify_sources()
    verified(folder / "issued.json", receipt)
    atomic_json(output, summary)
    print("complete", sha256(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("training", "wp", "additional", "folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--receipt", required=True, help="SHA256 logged before opening observations")
    parser.add_argument("--matrix", nargs="+")
    run(**vars(parser.parse_args()))
