"""Read-only WIND-500 pressure audit on the three previously scored releases.

Use pinned train data for all normalizations. Use the replay archive only to
audit the existing test pairs. No optimization, height correction or refit.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from global_weather.grid import EARTH_RADIUS_M, build_grid, unit_xyz
from global_weather.joint_monthly_verification import persistence_surface
from global_weather.joint_observation_inference import ReplaySurfaceHistory, timed_forecast, validate_history
from global_weather.joint_observation_training import _build, _frozen_source_matches, _state, normalized_history
from global_weather.joint_static import land_at_points, load_static
from global_weather.observation_data import campaign_bounds
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_normalization import load_normalization
from global_weather.providers.ghcnh import qc_good
from global_weather.station_climatology import StationClimatology
from global_weather.terrain import dem_samples
from scripts.score_wind_campaign_fields import ISSUES, checked, station_data

COMPARISON = "97280910c8923b5276e78398635e5586ad49a5ff17d8035cce6935a8a33bbe99"
HOUR = timedelta(hours=1)
PS = 4


def train_stats(values, mask, months):
    """Population SD, before and after centering by station and month, in Pa."""
    x = values.astype(float)
    if mask.dtype != bool or not np.isfinite(x[mask]).all() or not mask.any():
        raise ValueError("Invalid pressure support")
    counts = np.zeros((12, x.shape[1]), dtype=int)
    means = np.full(counts.shape, np.nan)
    for month in range(12):
        valid = mask[months == month]
        counts[month] = valid.sum(axis=0)
        total = np.where(valid, x[months == month], 0).sum(axis=0)
        np.divide(total, counts[month], out=means[month], where=counts[month] > 0)
    departures = (x - means[months])[mask]
    return means, counts, float(x[mask].std()), float(departures.std())


def file_index(manifest):
    return {Path(item["path"]).name: item["sha256"] for item in manifest["sources"]}


def scan_sources(station, sources, targets):
    """Audit raw GHCNh metadata and reconstruct the trailing hourly test targets."""
    sid = station["id"]
    levels, raw, codes = set(), defaultdict(list), set()
    files = 0
    reports = defaultdict(list)
    for year, (folder, index) in sources.items():
        name = f"GHCNh_{sid}_{year}.psv"
        if name not in index:
            continue
        path = checked(folder, name, index[name])
        files += 1
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, delimiter="|")
            fields = next(rows)
            if any("baromet" in k.lower() for k in fields):
                raise ValueError("Inspect additional pressure metadata")
            p = "station_level_pressure"
            ident, date, elev, ps, qc, source, measure = map(fields.index, (
                "STATION", "DATE", "ELEVATION", p, p+"_Quality_Code", p+"_Source_Code", p+"_Measurement_Code"))
            report = fields.index(p+"_Report_Type")
            for row in rows:
                if not row:
                    continue
                if row[ident] != sid:
                    raise ValueError("Unexpected station identifier")
                # The raw files carry naive UTC timestamps. Do not score any other test hour.
                if year == 2026:
                    key = row[date][:13]
                    if key not in targets:
                        continue
                    when = datetime.fromisoformat(row[date])
                    end = when.replace(minute=0, second=0, microsecond=0)
                    if when != end:
                        end += HOUR
                    key = end.isoformat()[:13]
                    if key not in targets or not targets[key]:
                        continue
                if row[elev].strip():
                    z = float(row[elev])
                    if np.isfinite(z) and z != -999.9:
                        levels.add(z)
                if year == 2026 and row[ps] and qc_good(row[qc], row[source]) and row[measure].strip() not in {"D", "E", "I"}:
                    value = float(row[ps])
                    if 100 <= value <= 1200:
                        raw[key].append(value * 100)
                        codes.add(row[source])
                        reports[key].append((row[source], row[report], row[qc], row[measure], value))
    return sorted(levels), raw, sorted(codes), files, reports


def terrain(inputs, frozen, expected):
    grid = build_grid(4)
    static = load_static(inputs / "static-mesh4", grid)
    if static["static_sha256"] != expected:
        raise ValueError("Terrain changed")
    sources = static["manifest"]["sources"]
    dem = inputs / "dem"
    manifest = read_json(checked(dem, "manifest.json", sources["dem_manifest_sha256"]))
    if manifest["sha256"] != sources["dem_sha256"]:
        raise ValueError("Wrong DEM")
    land = read_json(checked(Path("assets"), "ne_110m_land.geojson", sources["land_sha256"]))
    lat, lon = frozen.latlon.astype(float).T
    point_land = land_at_points(land, lat, lon)
    point_z = dem_samples(dem / "earth_relief_30s_p.nc", manifest, lat, lon)
    cells = grid.locate(lat, lon)
    cosines = (grid.xyz[cells] * unit_xyz(lat, lon)).sum(axis=1)
    distances = EARTH_RADIUS_M * np.arccos(cosines.clip(-1, 1)) / 1000
    return cells, [dict(cell=int(c), distance_km=float(distances[i]),
                        cell_height_m=float(static["elevation_m"][c]), land=bool(static["land_mask"][c]),
                        point_dem_m=float(point_z[i]) if point_land[i] else None)
                   for i, c in enumerate(cells)]


def frozen_model(root, inputs, frozen, variant, digest):
    path = checked(root / "weights" / "epoch500" / variant / "epoch-0500", "state.pt", digest)
    state = torch.load(path, weights_only=True, map_location="cpu")
    ident = state["identity"]
    if (state["epoch"] != 500 or not _frozen_source_matches(ident, ident["config"])
            or ident["joint_fingerprint"]["surface_dataset_sha256"] != sha256(frozen.root / "dataset.json")):
        raise ValueError("Checkpoint source or dataset changed")
    climate = StationClimatology.load(checked(root.parent / f"{variant}-training", "station_climatology.npz",
                                              ident["station_climatology_sha256"]))
    if climate.metadata["joint_train_provenance"] != ident["station_climatology_provenance"]:
        raise ValueError("Changed climate provenance")
    norms = load_normalization(read_json(checked(inputs, "graphcast-norms.json", ident["norm_sha256"])))
    model = _build(argparse.Namespace(surface=frozen), norms, ident["config"], climate, "cpu",
                   inputs.parent.parent / "outputs" / "climatology-mesh4", inputs / "static-mesh4")
    if (model.grid.fingerprint != ident["grid_fingerprint"] or model.static_fingerprint != ident["static_fingerprint"]
            or model.climatology.fingerprint != ident["climatology_sha256"]):
        raise ValueError("Grid, static or climate changed")
    _state(model, state["model"])
    return model.eval(), climate, ident


def replay_issue(folder, scope, issue, model, label, coords):
    profiles = read_json(checked(folder, "profile_inputs.json", scope["profile_input_sha256"]))
    history = read_arrays(checked(folder, "inputs.npz", scope["surface_input_sha256"]))
    saved = read_arrays(checked(folder, "forecast.npz", scope["forecast_sha256"][label]))
    if (not np.array_equal(saved["station_latlon"], coords) or not np.array_equal(history["station_latlon"], coords)
            or not np.array_equal(saved["lead_hours"], np.arange(0, 73, 3)) or not saved["surface_issue_mask"].all()):
        raise ValueError("Station or lead axis differs")
    x, mask = history["surface"], history["surface_mask"]
    validate_history(x, mask, profiles, issue)
    normalized, _ = normalized_history(model, x, mask, issue)
    months = [(issue - (11-i)*HOUR).month-1 for i in range(12)]
    restored = (model.surface_monthly[months] + normalized * model.surface_scales).numpy()
    diff = np.abs(restored - x)[..., PS][mask[..., PS]]
    # All three fixed 72 h windows stay inside a single month. Capture even
    # the intermediate surface head calls used by the explicit wind update.
    if len(set(months + [(issue + 72*HOUR).month-1])) != 1:
        raise ValueError("This diagnostic requires a single calendar month")
    captured = []
    hook = model.surface_head.register_forward_hook(lambda _, args, output: captured.append(output[:, PS].clone()))
    try:
        frames, _ = timed_forecast(model, x, mask, profiles, issue, horizon_hours=72, device=torch.device("cpu"),
                                   warmups=0, repeats=1)
    finally:
        hook.remove()
    pred = torch.stack([f.native_physical[:, PS] for f in frames]).numpy()
    reconstructed = (model.surface_monthly[months[0], :, PS] + torch.stack(captured) * model.surface_scales[PS]).numpy()
    if not np.isfinite(reconstructed).all() or not np.all(reconstructed > 20):
        raise ValueError("Pressure outside linear softplus domain")
    # Require all 25 releases to match the unprojected head in sequence.
    position = 0
    for row in reconstructed:
        if position < len(pred) and np.array_equal(row, pred[position]):
            position += 1
    if position != 25 or not np.array_equal(pred, saved["surface"][..., PS]):
        raise ValueError("Reconstruction or frozen forecast mismatch")
    return pred, persistence_surface(x, mask)[:, PS], dict(input_count=len(diff),
        input_max_abs_pa=float(diff.max()), exact_reconstructed=int(pred.size))


def summary(rows):
    if not rows:
        return {"n": 0}
    y = np.array([r["obs"] for r in rows])
    result = {"n": len(rows), "stations": len({r["id"] for r in rows})}
    for key in ("control", "direct", "climate", "inertia"):
        error = np.array([r[key] for r in rows]) - y
        result[key] = dict(rmse=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
                           mae=float(np.mean(abs(error))), sse=float(error @ error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "project", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root, project = args.root, args.project
    torch.set_num_threads(4)
    base = root.parent.parent / "development-256"
    inputs = project / "data" / "mesh13-inputs"
    extended = project / "data" / "extended_sample_2023_2026"
    comp = read_json(checked(root / "epoch500-paired", "comparison.json", COMPARISON))
    first = comp["scope"][ISSUES[0].isoformat()]
    joint = read_json(checked(base / "joint-dataset", "dataset.json", comp["dataset_sha256"]))
    frozen = station_data(base / "surface-dataset", joint["fingerprint"]["surface_dataset_sha256"])
    stations = frozen.manifest["stations"]
    frozen.latlon = np.array([[s["latitude"], s["longitude"]] for s in stations], np.float32)
    start, train_end, _, _, _ = campaign_bounds(frozen.manifest["campaign"])
    train_stop = (train_end-start) // HOUR
    months = np.array([(start + i*HOUR).month-1 for i in range(1, train_stop)])
    report = dict(scientific_acceptance=False, comparison_sha256=COMPARISON, checkpoints=first["checkpoint_sha256"],
                  replay={}, scales={}, stations=len(stations),
                  known_instrument_heights=sum(s["instrument_height_m"] is not None for s in stations))
    outputs = {}
    for variant, label in (("control", "control"), ("direct", "layer")):
        model, climate, ident = frozen_model(root, inputs, frozen, variant, first["checkpoint_sha256"][label])
        if ident["station_climatology_provenance"]["native_rows"] != [1, train_stop]:
            raise ValueError("Wrong train slice")
        cells, locations = terrain(inputs, frozen, ident["static_fingerprint"])
        if not np.array_equal(cells, model.station_operator.cells.numpy()):
            raise ValueError("Station to cell mapping mismatch")
        report.update(static_sha256=ident["static_fingerprint"], climate_sha256=ident["station_climatology_sha256"])
        for v in (PS, 5):
            means, counts, raw_sd, anom_sd = train_stats(frozen.values[1:train_stop, :, v],
                                                        frozen.mask[1:train_stop, :, v], months)
            delta = float(np.nanmax(abs(means - climate.monthly[:, :, v])))
            if delta > 1 or abs(raw_sd-climate.std[v]) > 1:
                raise ValueError("Unexpected train baseline or scale")
            report["scales"][f"{variant}_{v}"] = dict(stored_pa=float(climate.std[v]), raw_pa=raw_sd,
                anomaly_pa=anom_sd, ratio=raw_sd/anom_sd, max_month_difference_pa=delta,
                hours=int(counts.sum()), empty_months=int((counts == 0).sum()))
            if v == PS:
                normal, support = means, counts
        for issue in ISSUES:
            scope = comp["scope"][issue.isoformat()]
            if scope["checkpoint_sha256"] != first["checkpoint_sha256"] or scope["replay_surface"] != first["replay_surface"]:
                raise ValueError("Different pressure inputs")
            folder = root / f"epoch500-{variant}-forecasts" / issue.strftime("%Y%m%dT%H%M%SZ")
            pred, previous, detail = replay_issue(folder, scope, issue, model, label, frozen.latlon)
            outputs[issue, variant] = pred, previous
            report["replay"][f"{variant}_{issue.date()}"] = detail
            print(variant, issue, detail, flush=True)

    # Target access begins only after reproduction of every forecast.
    archive = station_data(extended / "surface_dataset", first["replay_surface"]["dataset_sha256"])
    axis = ReplaySurfaceHistory(archive, frozen, start)
    if axis.provenance != first["replay_surface"]:
        raise ValueError("Replay source mismatch")
    train_sources = base / "development-cache", file_index(frozen.manifest)
    sources = {2023: train_sources, 2024: train_sources, 2026: (extended / "ghcnh_cache", file_index(archive.manifest))}
    targets = {}
    for issue in ISSUES:
        for h in range(3, 73, 3):
            targets[(issue+(h-1)*HOUR).isoformat()[:13]] = False
            targets[(issue+h*HOUR).isoformat()[:13]] = True
    results, metadata = [], []
    raw_errors, matched_errors = [], []
    target_total = 0
    for i, station in enumerate(stations):
        levels, raw, codes, files, reports = scan_sources(station, sources, targets)
        info = dict(id=station["id"], **locations[i], station_heights_m=levels, test_source_codes=codes, files=files,
                    observed_reports=dict(reports))
        metadata.append(info)
        for issue in ISSUES:
            offset = (issue-start)//HOUR
            for h in range(3, 73, 3):
                when = issue + h*HOUR
                key = when.isoformat()[:13]
                col = axis.columns[i]
                observed = archive.values[offset+h, col, PS]
                if not archive.mask[offset+h, col, PS]:
                    continue
                target_total += 1
                if key in raw:
                    raw_errors.append(float(abs(observed - np.mean(raw[key]))))
                prev = outputs[issue, "control"][1][i]
                m = when.month-1
                if not np.isfinite(prev) or not support[m, i]:
                    continue
                if key in raw:
                    matched_errors.append(raw_errors[-1])
                row = dict(id=station["id"], issue=issue.date().isoformat(), lead=h, obs=float(observed)/100,
                           climate=normal[m, i]/100, inertia=float(prev)/100, train_count=int(support[m, i]))
                for variant in ("control", "direct"):
                    row[variant] = float(outputs[issue, variant][0][h//3, i])/100
                results.append(row)
    axis.verify()
    report.update(target_total=target_total, matched_checked=len(matched_errors),
                  matched_max_diff_pa=max(matched_errors, default=None), raw_checked=len(raw_errors), raw_max_diff_pa=max(raw_errors, default=None),
                  raw_over_1pa=sum(d > 1 for d in raw_errors), overall=summary(results))
    report["by_issue"] = {str(issue.date()): summary([r for r in results if r["issue"] == str(issue.date())])
                          for issue in ISSUES}
    report["by_lead"] = {str(h): summary([r for r in results if r["lead"] == h]) for h in range(3, 73, 3)}
    for info in metadata:
        info["errors"] = summary([r for r in results if r["id"] == info["id"]])
    report["metadata"] = metadata
    args.out.mkdir(exist_ok=False)
    with (args.out / "pairs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    atomic_json(args.out / "pressure.json", report)
    print(report["scales"], report["overall"], flush=True)


if __name__ == "__main__":
    main()
