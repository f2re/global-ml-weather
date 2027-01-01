"""Emit native-cell research fields and distinct station forecasts, never truth."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from global_weather.grid import build_grid, latlon
from global_weather.joint_forecast_physics import G0
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_physics import EPSILON
from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES
from scripts.issue_real_fields import LIMITS, LEADS, PRESSURE, _write, derived
from scripts.meteo_issue import SPEC, calendar, pinned, stamp
from scripts.meteo_surface import FIELDS, fields, vapour
from scripts.prepare_wind_extremes import PLAN
from scripts.score_wind_extremes import verified


def products(raw):
    data = {k:(raw[...,j],PROFILE_UNITS[j]) for j,k in enumerate(PROFILE_VARIABLES)}
    for k,(x, _, unit, _) in derived(raw,np.isfinite(raw)).items():
        data[k] = (x,unit)
    t, q, u, v, phi, _ = np.moveaxis(raw,-1,0)
    data['geopotential_height'] = (phi/G0,'m')
    data['virtual_temperature'] = (t*(1+(1/EPSILON-1)*q),'K')
    data['relative_humidity_water'] = (100*PRESSURE.astype(float)*q/((EPSILON+(1-EPSILON)*q)*vapour(t)),'%')
    data['wind_from_direction'] = (np.where(np.hypot(u,v)>0,np.degrees(np.arctan2(-u,-v))%360,np.nan),'degree')
    return data


def write(path, grid, sites, t, raw, station, info):
    ids = [s['id'] for s in sites]
    if (raw.shape!=(25,grid.n_cells,37,6) or station.shape!=(25,len(ids),6)
            or len(set(ids))!=len(ids) or path.exists()):
        raise ValueError('Invalid field axes or existing file')
    width = max(map(len,ids))
    values = products(raw)
    points = fields(station)
    ll = np.array([(s['latitude'],s['longitude']) for s in sites])
    with netcdf_file(path,'w',version=2) as f:
        f.title = 'METEO72 retrospective forecast on native cells and station points'
        f.comment = LIMITS
        f.issue_time = t.isoformat()
        f.profile_selection_sha256, f.station_selection_sha256 = info
        f.grid_sha256 = grid.fingerprint
        f.omega_note = 'Pressure velocity from horizontal divergence. 1 hPa top fixed to zero. No direct observations.'
        for key,n in [('time',25),('cell',grid.n_cells),('pressure',37),('station',len(ids)),('width',width)]:
            f.createDimension(key,n)
        _write(f,'time',('time',),LEADS,'i',units=t.strftime('hours since %Y-%m-%d %H:%M:%S +00:00'))
        _write(f,'lead_hours',('time',),LEADS,'i',units='h')
        _write(f,'is_analysis',('time',),LEADS==0,'b')
        _write(f,'pressure',('pressure',),PRESSURE,'i',units='Pa',positive='down')
        _write(f,'cell_area',('cell',),grid.areas_m2,'d',units='m2')
        _write(f,'station_id',('station','width'),np.array(ids,dtype=f'S{width}').view('S1').reshape(-1,width),'c')
        for axis,coords,prefix in [('cell',latlon(grid.xyz),''),('station',ll,'station_')]:
            _write(f,prefix+'latitude',(axis,),coords[:,0],'d',units='degrees_north')
            _write(f,prefix+'longitude',(axis,),coords[:,1],'d',units='degrees_east')
        for scope, table in [('cell',values), ('station',{k:(v,FIELDS[k]) for k,v in points.items()})]:
            dims = ('time','cell','pressure') if scope=='cell' else ('time','station')
            for key,(v,unit) in table.items():
                name = key if scope=='cell' or key.startswith('station_') else 'station_'+key
                coords = 'latitude longitude' if scope=='cell' else 'station_latitude station_longitude'
                if np.isinf(v).any():
                    raise ValueError('Nonfinite issued value')
                _write(f,name,dims,v,'f',units=unit,coordinates=coords,_FillValue=np.float32(np.nan))
                _write(f,name+'_mask',dims,np.isfinite(v),'b')
    with netcdf_file(path,'r',mmap=False) as f:
        for k,(v,_) in values.items():
            if not np.array_equal(f.variables[k][:],v.astype('f'),equal_nan=True):
                raise ValueError('Profile round trip failed')
        for k,v in points.items():
            key = k if k.startswith('station_') else 'station_'+k
            if not np.array_equal(f.variables[key][:],v.astype('f'),equal_nan=True):
                raise ValueError('Station round trip failed')


def export(train,root,digest,station):
    receipt = pinned(root/'issued/issued.json',digest)
    surface = pinned(root/'station-paired/issued.json',station)
    grid = build_grid(4)
    if (receipt['grid']!=grid.fingerprint or receipt['test_read'] is not False
            or receipt['plan']!=sha256(SPEC) or surface['targets_read'] is not False):
        raise ValueError('Wrong parent forecast')
    src = pinned(train/'joint/dataset.json',read_json(PLAN)['data_manifest_sha256'])
    sites = pinned(Path(src['surface_root'])/'dataset.json',receipt['data']['surface_dataset_sha256'])['stations']
    files = {}
    dest = root/'netcdf'
    dest.mkdir(exist_ok=False)
    for t in calendar():
        key = stamp(t,'both')
        file = key+'.npz'
        raw = np.load(verified(root/'issued'/key/'both.npy',receipt['cases'][key]['files']['both']),
                      allow_pickle=False)
        point = read_arrays(verified(root/'station-paired'/file,surface['files'][file]))['paired']
        path = dest/(key+'.nc')
        write(path,grid,sites,t,raw,point,(receipt['selected'],surface['selection']))
        files[path.name] = sha256(path)
        print(path.name,files[path.name],flush=True)
    atomic_json(dest/'index.json',dict(profile=digest,station=station,files=files,scientific_acceptance=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('train','root','digest','station'):
        p.add_argument(name,type=Path if name in ('train','root') else str)
    export(**vars(p.parse_args()))
