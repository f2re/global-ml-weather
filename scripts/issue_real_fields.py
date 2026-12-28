"""Reproduce one guarded direct-10 joint hindcast at native cells and stations."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import netcdf_file

from global_weather.grid import latlon
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_data import _validate_issue
from global_weather.joint_observation_inference import timed_forecast, validate_history
from global_weather.joint_static import load_static
from global_weather.observation_data import NATIVE_VARIABLES, UNITS, ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256
from global_weather.profile_physics import EPSILON, RD
from global_weather.station_climatology import StationClimatology
from global_weather.vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_reliability import device
from scripts.prepare_wind_tail import Replay
from scripts.stage_wind_factors import plans, schedule

ISSUE = utc("2026-01-20T06:00:00Z")
LEADS = np.arange(0, 73, 3, dtype=np.int32)
PRESSURE = np.asarray(PRESSURE_HPA, dtype=np.int32)*100
ORIGINS = ("learned", "learned", "direct_momentum", "direct_momentum",
           "hydrostatic_projection", "diagnostic_continuity")
LIMITS = ("Research hindcast only. Geometric support uses predicted geopotential and point DEM. "
          "No qualified global surface pressure P1. Station instrument heights unverified. "
          "Masks indicate model output support, not observed targets or verified skill.")


def derived(fields, masks):
    """Density of an ideal dry-air/water-vapour mixture. No condensate loading."""
    t, q, u, v = (fields[..., j] for j in range(4))
    thermal = masks[..., 0] & masks[..., 1]
    if np.any(thermal & ((t <= 0) | (q < 0) | (q >= 1))):
        raise ValueError("Invalid thermodynamic state")
    tv = t*(1+(1/EPSILON-1)*q)
    rho = np.divide(PRESSURE, RD*tv, out=np.full_like(t, np.nan), where=thermal)
    return {"air_density": (rho, thermal, "kg m-3", "ideal_moist_gas"),
            "wind_speed": (np.hypot(u, v), masks[..., 2] & masks[..., 3], "m s-1", "vector_norm")}


def _write(nc, name, dims, data, dtype, **attrs):
    var = nc.createVariable(name, dtype, dims)
    for k, v in attrs.items():
        setattr(var, k, v)
    var[:] = data


def write_fields(path, *, grid, stations, ids, static, fields, masks, trained, native,
                 monthly_counts, checkpoint, revision):
    """NetCDF classic 64-bit offset. Write all cells, retaining masks separately."""
    if (fields.shape != (25, grid.n_cells, 37, 6) or masks.shape != fields.shape or masks.dtype != bool
            or trained.shape != (37, 5) or native.shape != (25, len(ids), 6)
            or stations.shape != (len(ids), 2) or monthly_counts.shape != native.shape):
        raise ValueError("Wrong issue dimensions")
    if (not np.isfinite(native).all() or (native[..., :2] <= 0).any() or (native[..., 4:] <= 0).any()
            or (native[..., 1] > native[..., 0]).any() or not np.isfinite(fields[masks]).all()):
        raise ValueError("Invalid station or profile prediction")
    ll = latlon(grid.xyz)
    if not np.isfinite(stations).all() or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Invalid station geometry or duplicate identifiers")
    width = max(map(len, ids))
    data = {k: (fields[..., j], masks[..., j], PROFILE_UNITS[j], ORIGINS[j])
            for j, k in enumerate(PROFILE_VARIABLES)}
    data.update(derived(fields, masks))
    stats = {}
    with netcdf_file(path, "w", version=2) as nc:
        nc.title = "joint-physical direct-10 global research hindcast"
        nc.comment = LIMITS
        nc.checkpoint_sha256 = checkpoint
        nc.git_revision = revision
        nc.grid_fingerprint = grid.fingerprint
        nc.issue_time = ISSUE.isoformat()
        for name, length in (("time", len(LEADS)), ("cell", grid.n_cells), ("pressure", len(PRESSURE)),
                             ("station", len(ids)), ("id_length", width)):
            nc.createDimension(name, length)
        _write(nc, "time", ("time",), LEADS, "i", standard_name="time",
               units=ISSUE.strftime("hours since %Y-%m-%d %H:%M:%S +00:00"), calendar="standard")
        _write(nc, "lead_hours", ("time",), LEADS, "i", units="h", long_name="hours after analysis")
        _write(nc, "is_analysis", ("time",), LEADS == 0, "b", flag_meanings="forecast analysis",
               flag_values=np.array([0, 1], np.int8))
        _write(nc, "pressure", ("pressure",), PRESSURE, "i", standard_name="air_pressure",
               units="Pa", positive="down")
        for axis, coord, prefix in (("cell", ll, ""), ("station", stations, "station_")):
            _write(nc, prefix+"latitude", (axis,), coord[:, 0], "d", units="degrees_north")
            _write(nc, prefix+"longitude", (axis,), coord[:, 1], "d", units="degrees_east")
        _write(nc, "station_id", ("station", "id_length"),
               np.asarray(ids, dtype=f"S{width}").view("S1").reshape(len(ids), width), "c")
        _write(nc, "terrain_elevation_m", ("cell",), static["elevation_m"], "f", units="m",
               coordinates="latitude longitude", long_name="point DEM, zero over ocean")
        _write(nc, "land_mask", ("cell",), static["land_mask"], "b", coordinates="latitude longitude")
        _write(nc, "cell_area", ("cell",), grid.areas_m2, "d", units="m2", coordinates="latitude longitude")
        for j, key in enumerate(PROFILE_VARIABLES[:5]):
            _write(nc, key+"_training_support", ("pressure",), trained[:, j], "b",
                   long_name="training target coverage by pressure, not a skill estimate")
        for j, key in enumerate(NATIVE_VARIABLES):
            data[key] = native[..., j], monthly_counts[..., j] > 0, UNITS[j], "station_anomaly"
        for name, (a, valid, units, origin) in data.items():
            station = name in NATIVE_VARIABLES
            axes = ("time", "station") if station else ("time", "cell", "pressure")
            coords = "station_latitude station_longitude" if station else "latitude longitude"
            description = ("station-month train offset supported" if station
                           else "geometric research output support")
            values = np.where(valid, a, np.nan).astype(np.float32)
            if not np.isfinite(values[valid]).all():
                raise ValueError(f"Nonfinite issued {name}")
            _write(nc, name+"_mask", axes, valid, "b", coordinates=coords, long_name=description)
            _write(nc, name, axes, values, "f", units=units, coordinates=coords, origin=origin,
                   ancillary_variables=name+"_mask", _FillValue=np.float32(np.nan))
            stats[name] = dict(units=units, origin=origin, dimensions=list(axes),
                               valid=int(valid.sum()), total=valid.size,
                               minimum=float(np.nanmin(values)) if valid.any() else None,
                               maximum=float(np.nanmax(values)) if valid.any() else None)
    with netcdf_file(path, "r", mmap=False) as nc:
        for key, expected in (("pressure", PRESSURE), ("lead_hours", LEADS), ("latitude", ll[:, 0]),
                              ("longitude", ll[:, 1])):
            if not np.array_equal(nc.variables[key][:], expected):
                raise ValueError(f"Coordinate mismatch in {key}")
        for name, (a, valid, _, _) in data.items():
            y = nc.variables[name][:]
            if (not np.array_equal(nc.variables[name+"_mask"][:], valid)
                    or not np.isnan(y[~valid]).all() or not np.array_equal(y[valid], a[valid].astype(np.float32))):
                raise ValueError(f"NetCDF readback mismatch in {name}")
    return stats


def issue(run, additional, output):
    started = datetime.now(timezone.utc)
    plan, *_ = plans()
    receipt = pinned(additional/"controls.json", plan["additional"])
    pinned(additional/"surface/dataset.json", receipt["surface"])
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    selected = device()
    model, data = load(run)
    identity = model.frozen_metadata["identity"]
    if (model.xyz.device.type != selected or identity["rollout_hours"] != 72
            or data.profile.manifest_sha256 != plan["data_manifest_sha256"] or ISSUE not in schedule()
            or _validate_issue(ISSUE, 72, boundaries=data.boundaries)[1] != "test"):
        raise ValueError("Unexpected archive, device or horizon")
    static = load_static(identity["static_path"], model.grid)
    if static["static_sha256"] != identity["static_fingerprint"]:
        raise ValueError("Wrong terrain")
    climate = StationClimatology.load(identity["station_climatology_path"])
    replay = Replay(data, ObservationDataset(additional/"surface"))
    qc = {}
    raw, mask, obs = replay.forecast_history(ISSUE, limit=2000, policy=model.physical_policy, report=qc)
    validate_history(raw, mask, obs, ISSUE)
    if (len({r["observation_id"] for r in obs}) != len(obs)
            or any(utc(r["observed_at"]) > utc(r["available_at"]) for r in obs)):
        raise ValueError("Duplicate or invalid IGRA chronology")
    frames, telemetry = timed_forecast(model, raw, mask, obs, ISSUE, horizon_hours=72,
                                      device=model.xyz.device, warmups=0, repeats=1)
    if any(f.lead_hours != h or f.valid_time != ISSUE+int(h)*HOUR
           for f, h in zip(frames, LEADS, strict=True)):
        raise ValueError("Incomplete joint forecast")
    fields = np.stack([f.profiles.cpu().numpy() for f in frames])
    support = np.stack([f.profile_variable_mask.cpu().numpy() for f in frames])
    native = np.stack([f.native_physical.cpu().numpy() for f in frames])
    if not np.isfinite(fields[..., :5]).all() or support[..., 5].any():
        raise ValueError("Unexpected raw profile or supervised omega")
    fields, support, physics = apply_forecast_physics(fields, support, model.grid, static["elevation_m"])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    replay.history.verify()
    data.verify()
    model.climatology.verify_sources()
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"inputs.npz", surface=raw, surface_mask=mask,
                        station_latlon=data.surface.latlon, hours_from_issue=np.arange(-11, 1))
    atomic_json(output/"profile_inputs.json", obs)
    stats = write_fields(output/"fields.nc", grid=model.grid, stations=data.surface.latlon,
                         ids=[s["id"] for s in data.surface.manifest["stations"]], static=static,
                         fields=fields, masks=support, trained=model.trained_variable_mask, native=native,
                         monthly_counts=climate.monthly_counts[[f.valid_time.month-1 for f in frames]],
                         checkpoint=model.frozen_checkpoint_sha256, revision=revision)
    info = dict(schema="direct-10-research-fields-v1", commit=revision, issue=ISSUE.isoformat(),
                started=started.isoformat(), finished=datetime.now(timezone.utc).isoformat(),
                future_targets_read=False, scientific_acceptance=False, operational=False, limitations=LIMITS,
                model="joint-physical", checkpoint_epoch=model.frozen_metadata["epoch"],
                checkpoint_sha256=model.frozen_checkpoint_sha256, grid_fingerprint=model.grid.fingerprint,
                station_norm_sha256=identity["station_climatology_sha256"], profile_norm_sha256=identity["norm_sha256"],
                climate_sha256=identity["climatology_sha256"], static_sha256=static["static_sha256"],
                station_data=replay.history.provenance, profile_data_sha256=data.profile.manifest_sha256,
                surface_input_variables=list(NATIVE_VARIABLES), surface_input_units=list(UNITS),
                input_hours=12, station_count=len(data.surface.latlon), stations_with_data=int(mask.any((0, 2)).sum()),
                station_scalars=int(mask.sum()), station_scalars_by_variable=dict(zip(NATIVE_VARIABLES, mask.sum((0, 1)).tolist())),
                input_qc=qc, assumed_latency_minutes=dict(GHCNh=60, IGRA=120),
                profile_scalars=len(obs), soundings=len({r["profile_id"] for r in obs}),
                profile_scalars_by_variable=dict(Counter(r["variable"] for r in obs)),
                normalized_profile_scalars=sum(bool(model.normalization.at(r["variable"], r["pressure_pa"])[2]) for r in obs),
                analysis_lead_hours=0, forecast_lead_hours=LEADS[1:].tolist(), pressure_pa=PRESSURE.tolist(),
                telemetry=telemetry, diagnostic_physics=physics, variables=stats,
                files={k:sha256(output/k) for k in ("fields.nc", "profile_inputs.json", "inputs.npz")})
    atomic_json(output/"manifest.json", info)
    print("sealed", sha256(output/"manifest.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "additional", "output"):
        parser.add_argument(key, type=Path)
    issue(**vars(parser.parse_args()))
