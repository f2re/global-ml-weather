"""One-pass AV20-P sources. Join exact-time IGRA columns to the registered station panel."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np

from global_weather.grid import unit_xyz
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256
from scripts.aviation_archive import AXIS, HOUR
from scripts.aviation_archive_station import decode_year, QC_POLICY
from scripts.aviation_panel import PANEL
from scripts.aviation_profile_history import sources
from scripts.aviation_profile_history_prepare import AXIS as LEVELS
from scripts.prepare_qc_retraining import pinned

PLAN = Path("experiments/measured-profile-scale/aviation-panel.json")
UPPER = "6bb6c5aab7e13181247357f63b861f6eb8c806a1652ca7eea734a88f064a6a20"
LOW = np.flatnonzero(np.isin(LEVELS,[100000,92500,85000,70000]))


def station_axis(axis):
    table = {r["id"]:r for r in pinned(axis/"dataset.json", AXIS)["stations"]}
    return [table[s] for s in PANEL]


def calendar(year):
    start = utc(f"{year}-01-01T00:00:00Z")
    end = min(utc(f"{year+1}-01-01T00:00:00Z"),utc("2026-10-01T00:00:00Z"))
    # 11 or 23 UTC. Holdouts have no overlapping 12h + 72h windows.
    return start, np.arange(59,(end-start)//HOUR-114,12 if year < 2025 else 108)


def profile_features(root, stations, out):
    """Use nearest monitored launch coordinates, never target pressure or future levels."""
    meta = pinned(root/"manifest.json",UPPER)
    mean, scale = [np.asarray(meta["graphcast"][key])[LOW,:4] for key in ("mean","std")]
    places = unit_xyz(*np.array([[s["latitude"],s["longitude"]] for s in stations]).T)
    source = {}
    for part, years in (("train",range(2005,2025)),("validation",[2025]),("test",[2026])):
        issues = []
        for year in years:
            start,h = calendar(year)
            issues.extend(int(start.timestamp())+h*3600)
        t = np.array(issues)
        result = np.zeros((len(t),len(places),38),np.float32)
        nearest = np.full(result.shape[:2],np.inf)
        for _,x,_ in sources(root,meta,part):
            ids = np.searchsorted(t,x["time"]+11*3600).clip(max=len(t)-1)
            matching = t[ids]==x["time"]+11*3600
            raw = x["x"][:,LOW,:4]
            mask = np.isfinite(raw)
            age = 11*3600 - x["offset"][:,LOW]
            if (mask.any(-1) & ((age < 7200) | (age >= 43200))).any():
                raise ValueError("Out-of-window sounding")
            idx = np.flatnonzero(matching & mask.any((1,2)))
            if not len(idx):
                continue
            loc = unit_xyz(*x["coord"][idx].T)
            km = np.arccos(np.clip(loc@places.T,-1,1))*6371.
            i,j = np.nonzero((km<=1200) & (km<nearest[ids[idx]]))
            k = idx[i]
            dest = ids[k],j
            nearest[dest] = km[i,j]
            z = np.where(mask[k],(raw[k]-mean)/scale,0)
            result[dest] = np.column_stack([z.reshape(len(i),16), mask[k].reshape(len(i),16),
                                            np.where(mask[k].any(-1),age[k]/43200,0),km[i,j]/1200,np.ones(len(i))])
        if not np.isfinite(result).all():
            raise ValueError("Invalid normalized profile")
        source[part] = dict(issue_station_pairs=int(result[..., -1].sum()),times=len(t))
        np.savez_compressed(out/(part+".npz"),time=t,profile=result)
        source[part]["sha256"] = sha256(out/(part+".npz"))
    return source


def prepare(annual, axis, upper, inventory, inventory_sha, output, first, last):
    if not 2005<=first<=last<=2026:
        raise ValueError("Wrong year range")
    source = pinned(inventory,inventory_sha)
    plan = pinned(PLAN,sha256(PLAN))
    if source["parent_sha256"] != plan["source"] or len(annual.parts)==0:
        raise ValueError("Wrong parent")
    pinned(annual/"manifest.json",plan["source"])
    stations = station_axis(axis)
    output.mkdir(exist_ok=False)
    manifest = dict(plan=sha256(PLAN),upper=UPPER,inventory=inventory_sha,stations=stations,qc=QC_POLICY,years={},
                    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    if last==2026:
        manifest["igra"] = profile_features(upper,stations,output)
        print("IGRA",manifest["igra"],flush=True)
    for year in range(first,last+1):
        values, mask, ready, qc = decode_year(stations,source["surface"],year,workers=6)
        if not np.isfinite(values[mask]).all() or not np.array_equal(mask,ready>0):
            raise ValueError("Corrupt measurements")
        name = f"{year}.npz"
        np.savez_compressed(output/name,values=values,ready=ready)
        manifest["years"][str(year)] = dict(sha256=sha256(output/name),qc=qc,
                    stations=int(mask.any((0,2)).sum()),aviation_stations=int(mask[...,6:].any((0,2)).sum()),
                    coverage=mask.sum((0,1)).tolist(),station_scalars=mask.sum((0,2)).tolist())
        print(year,manifest["years"][str(year)]["stations"],mask.sum((0,1)),flush=True)
    atomic_json(output/"manifest.json",manifest)
    print("prepared",sha256(output/"manifest.json"),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("annual","axis","upper","inventory","inventory_sha","output"):
        parser.add_argument(key,type=str if key=="inventory_sha" else Path)
    parser.add_argument("--first",type=int,default=2005)
    parser.add_argument("--last",type=int,default=2026)
    prepare(**vars(parser.parse_args()))
