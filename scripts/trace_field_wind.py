"""Trace the largest archived speed without changing any forecast values."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.io import netcdf_file

from global_weather.analysis.batched_profile_operator import _enu_basis
from global_weather.direct_wind_momentum import IsobaricGradient, forced_coriolis
from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json
from global_weather.profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def trace(folder, digest, output):
    meta = pinned(folder/"manifest.json",digest)
    grid = build_grid(4)
    if grid.fingerprint!=meta["grid_fingerprint"]:
        raise ValueError("Changed grid")
    with netcdf_file(verified(folder/"fields.nc",meta["files"]["fields.nc"]),"r",mmap=False) as nc:
        v = nc.variables
        speed = v["wind_speed"][:].astype(float)
        last,cell,j = np.unravel_index(np.nanargmax(speed),speed.shape)
        levels = v["pressure"][:].astype(int)
        phi = torch.tensor(v["geopotential"][:,:,j].astype(float))
        uv = torch.tensor(np.stack([v[k][:,:,j] for k in ("u","v")],-1).astype(float))
        trained = [bool(v[k+"_training_support"][j]) for k in ("u","v")]
    ll = latlon(grid.xyz)
    grad = IsobaricGradient(grid,_enu_basis(*np.deg2rad(ll).T),device="cpu",dtype=torch.float64)
    f = torch.tensor([2*EARTH_ANGULAR_VELOCITY*grid.xyz[cell,2]],dtype=torch.float64)
    neighbours = [int(k) for k in grad.neighbours[cell] if k!=cell]
    start = 0
    for i in range(last+1):
        if not np.isfinite(speed[i,cell,j]):
            start = i+1
    initial = uv[start,cell].reshape(1,1,2)
    pressure = torch.zeros_like(initial)
    residual = torch.zeros_like(initial)
    zero = torch.zeros_like(initial)
    rows = []
    for i in range(start,last+1):
        if i>start:
            fields = phi[i-1,:,None]
            acc, supported = grad.acceleration(fields,torch.isfinite(fields))
            a = acc[cell:cell+1]
            wind = uv[i-1,cell].reshape(1,1,2)
            rest = uv[i,cell]-forced_coriolis(wind,a,f)
            initial = forced_coriolis(initial,zero,f)
            pressure = forced_coriolis(pressure,a,f)
            residual = forced_coriolis(residual,zero,f)+rest
            if not torch.allclose((initial+pressure+residual).flatten(),uv[i,cell],atol=1e-5):
                raise ValueError("Unclosed wind trace")
        rows.append(dict(hours=3*i,uv=uv[i,cell].tolist(),speed=float(speed[i,cell,j]),
                         adjacent_speeds=[float(x) if np.isfinite(x) else None for x in speed[i,neighbours,j]],
                         pressure_step=forced_coriolis(zero,a,f).flatten().tolist() if i>start else None,
                         full_stencil=bool(supported[cell]) if i>start else None,
                         remainder_step=rest.flatten().tolist() if i>start else None,
                         rotated_initial=initial.flatten().tolist(),pressure_sum=pressure.flatten().tolist(),
                         remainder_sum=residual.flatten().tolist()))
    atomic_json(output,dict(receipt=digest,cell=int(cell),latlon=ll[cell].tolist(),hours=3*int(last),
                 pressure_pa=int(levels[j]),training_support=trained,neighbours=neighbours,
                 peak_by_time=np.nanmax(speed,axis=(1,2)).tolist(),
                 peak_by_pressure=dict(zip(map(str,levels),np.nanmax(speed,axis=(0,1)).tolist())),
                 above_150_ms=(speed>150).sum((1,2)).tolist(),trace=rows))
    print(cell,levels[j],ll[cell],rows[-1])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("digest")
    p.add_argument("output",type=Path)
    trace(**vars(p.parse_args()))
