"""Read sealed direct-10 NetCDF back through the observation operators for one issue."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import netcdf_file

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.grid import build_grid, latlon
from global_weather.joint_monthly_verification import _climate_frame, persistence_profiles, persistence_surface
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observation_data import NATIVE_VARIABLES, ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json
from global_weather.profile_physics import parse_policy
from global_weather.profile_training import ProfileDataset
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.station_climatology import StationClimatology
from global_weather.vertical import PROFILE_VARIABLES
from global_weather.wind_readout import frames_for_scoring
from scripts.issue_real_fields import PRESSURE, ISSUE, LEADS
from scripts.prepare_qc_retraining import HOUR, START, pinned
from scripts.prepare_wind_extremes import PLAN as DIRECT
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import plans


def compare(obs, pred, climate, prior):
    """Report full support and intersections separately. Never fill missing references."""
    ok = np.isfinite(pred) & np.isfinite(obs)
    result = dict(targets=int(np.isfinite(obs).sum()), valid=int(ok.sum()))
    for name, ref in (("full",None),("climate",climate),("persistence",prior)):
        use = ok if ref is None else ok & np.isfinite(ref)
        if use.any():
            diff = pred[use].astype(float)-obs[use]
            row = dict(n=int(use.sum()), rmse=float(np.sqrt(np.mean(diff**2))), bias=float(diff.mean()))
            if ref is not None:
                row["reference_rmse"] = float(np.sqrt(np.mean((ref[use].astype(float)-obs[use])**2)))
            result[name] = row
    return result


def native(nc, name, shape):
    value = nc.variables[name][:].astype(np.float32)
    mask = nc.variables[name+"_mask"][:]
    if (value.shape!=shape or mask.shape!=shape or not np.isin(mask,[0,1]).all()
            or not np.isfinite(value[mask==1]).all() or not np.isnan(value[mask==0]).all()):
        raise ValueError("Invalid issued values or mask")
    return value


def read(path, grid, data):
    with netcdf_file(path, "r", mmap=False) as nc:
        ll = latlon(grid.xyz)
        ids = [b"".join(v).decode() for v in nc.variables["station_id"][:]]
        if ids!=[s["id"] for s in data.manifest["stations"]]:
            raise ValueError("Wrong station axis")
        for key, expected in (("pressure",PRESSURE), ("time",LEADS), ("latitude",ll[:,0]), ("longitude",ll[:,1]),
                              ("station_latitude",data.latlon[:,0]), ("station_longitude",data.latlon[:,1])):
            if not np.array_equal(nc.variables[key][:],expected):
                raise ValueError("Wrong coordinates")
        fields = np.stack([native(nc,k,(25,grid.n_cells,37)) for k in PROFILE_VARIABLES],-1)
        station = np.stack([native(nc,k,(25,len(ids))) for k in NATIVE_VARIABLES],-1)
        for name in ("wind_speed","air_density"):
            native(nc,name,(25,grid.n_cells,37))
    return fields, station


def station_metrics(data, station, inputs, climate):
    origin = (ISSUE-START)//HOUR
    ts = origin+LEADS[1:]
    obs = np.where(data.mask[ts], data.values[ts], np.nan).astype(float)
    reference = persistence_surface(inputs["surface"], inputs["surface_mask"])
    prior = np.broadcast_to(reference,obs.shape)
    month = [(ISSUE+int(h)*HOUR).month-1 for h in LEADS[1:]]
    normal = np.where(climate.monthly_counts[month]>0,climate.monthly[month],np.nan)
    return {name:compare(obs[...,j],station[1:,:,j],normal[...,j],prior[...,j])
            for j,name in enumerate(NATIVE_VARIABLES)}


def profile_metrics(rows, grid, fields, inputs, climate):
    frames = frames_for_scoring(torch.from_numpy(fields),torch.from_numpy(np.isfinite(fields)),ISSUE)
    ref = SimpleNamespace(climatology=climate)
    monthly = [_climate_frame(ref,f.valid_time) for f in frames]
    def sample(series):
        parts = []
        for start in range(0,len(rows),8192):
            x,m = predict_profiles_batched(series,grid,PRESSURE,rows[start:start+8192])
            parts.append(np.where(m.numpy(),x.numpy(),np.nan))
        return np.concatenate(parts)
    if not rows:
        raise ValueError("No IGRA targets")
    a,b = sample(frames),sample(monthly)
    persist = persistence_profiles(inputs)
    c = np.array([persist.get((r["variable"],r["latitude"],r["longitude"],r["pressure_pa"]),np.nan)
                  for r in rows])
    names = np.array([r["variable"] for r in rows])
    y = np.array([r["value"] for r in rows],float)
    return {name:compare(*(v[names==name] for v in (y,a,b,c))) for name in PROFILE_VARIABLES[:5]}


def check(run, additional, folder, digest, output):
    torch.set_num_threads(4)
    wf = plans()[0]
    direct = read_json(DIRECT)
    manifest = pinned(folder/"manifest.json",digest)
    if (manifest["checkpoint_sha256"]!=direct["checkpoint_sha256"] or manifest["future_targets_read"] is not False
            or utc(manifest["issue"])!=ISSUE):
        raise ValueError("Wrong trajectory")
    for name in ("fields.nc","profile_inputs.json","inputs.npz"):
        verified(folder/name,manifest["files"][name])
    receipts = pinned(additional/"controls.json",wf["additional"])
    pinned(additional/"surface/dataset.json",receipts["surface"])
    data = ObservationDataset(additional/"surface")
    grid = build_grid(4)
    if grid.fingerprint!=manifest["grid_fingerprint"]:
        raise ValueError("Wrong Mesh")
    fields, station = read(folder/"fields.nc",grid,data)
    norms = StationClimatology.load(verified(run/"direct/station_climatology.npz",manifest["station_norm_sha256"]))
    surface = station_metrics(data,station,read_arrays(folder/"inputs.npz"),norms)
    print("stations",surface,flush=True)
    joint = pinned(run/"joint/dataset.json",direct["data_manifest_sha256"])
    config = pinned(run/"direct.json",direct["config_sha256"])
    climate = SeasonalClimatology(read_json(run/"direct/complete.json")["identity"]["climatology_path"],grid=grid)
    if climate.fingerprint!=manifest["climate_sha256"]:
        raise ValueError("Changed NOAA")
    profiles = ProfileDataset(joint["profile_root"])
    if profiles.manifest_sha256!=wf["data_manifest_sha256"]:
        raise ValueError("Wrong IGRA")
    targets = profiles.records(ISSUE,ISSUE+72*HOUR,split="test")
    qc = {}
    rows = admitted_profiles(targets,len(targets),policy=parse_policy(config["physical_policy"]),report=qc)
    print("profiles",len(targets),len(rows),flush=True)
    upper = profile_metrics(rows,grid,fields,read_json(folder/"profile_inputs.json"),climate)
    climate.verify_sources()
    atomic_json(output,dict(issued=digest,issue=ISSUE.isoformat(),stations=surface,profiles=upper,
                            raw_scalars=len(targets),soundings=len({r["profile_id"] for r in rows}),qc=qc,
                            scientific_acceptance=False))
    print(upper)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run","additional","folder","digest","output"):
        parser.add_argument(key,type=str if key=="digest" else Path)
    check(**vars(parser.parse_args()))
