"""Seal matched annual panel inputs, preserving calendar guards and train-only normalizers."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np

from global_weather.aviation_forecast import LEADS, EVENTS, accumulation_mask, expand, fit_norm, history, lead_support
from global_weather.aviation_observations import CHANNELS, DURATIONS, UNITS
from global_weather.grid import unit_xyz
from global_weather.pipeline.io import atomic_json, sha256
from scripts.aviation_panel import PANEL
from scripts.aviation_panel_inputs import PLAN, UPPER, calendar
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


RAIN_PLAN = PLAN.with_name("aviation-rain-support.json")


def rain_quarantine(x, ready, year):
    """Withhold positive-only station years from all-hour rain supervision."""
    if not 2005 <= year <= 2024:
        raise ValueError("Only training years may define rain coverage")
    k = 6 + CHANNELS.index("precipitation_1h_mm")
    obs = ready[50:-42, :, k] > 0
    zero = obs & (x[50:-42, :, k] == 0)
    missing_dry = obs.any(0) & ~zero.any(0)
    ready[:, missing_dry, k] = 0
    return {PANEL[j]: int(obs[:, j].sum()) for j in np.flatnonzero(missing_dry)}


def year_arrays(root, meta, year, quarantine=None):
    path = verified(root/f"{year}.npz", meta["years"][str(year)]["sha256"])
    with np.load(path,allow_pickle=False) as data:
        x, ready = data["values"],data["ready"]
    if quarantine is not None and year <= 2024:
        quarantine[str(year)] = rain_quarantine(x,ready,year)
    start, hours = calendar(year)
    month = (np.datetime64(f"{year}-01-01T00","h") + np.arange(len(x))).astype("datetime64[M]").astype(int)%12
    return x,ready,month,hours,int(start.timestamp())


def normals(root, meta, base, baseline, first, quarantine=None):
    # Yearly stats are pooled across training years only, with between-year
    # scatter retained. Reference scales are not fitted to forecast targets.
    count = np.zeros((12,len(PANEL),6+len(CHANNELS)+len(EVENTS)),np.int64)
    total = np.zeros_like(count,dtype=float)
    ss = np.zeros(count.shape[-1])
    for year in range(first,2025):
        pair = (base, baseline) if year>=2023 else (root, meta)
        x,r,m,_,_ = year_arrays(*pair,year,quarantine)
        y,valid = expand(x[...,6:],r[...,6:]>0)
        a = np.concatenate([x[...,:6],y],-1)
        keep = np.concatenate([r[...,:6]>0,valid],-1)
        idx = np.arange(len(x))
        # A 6-hour sum must also start after the guard.
        mu, sd, n = fit_norm(a,keep,m,(idx>49)&(idx<len(x)-42))
        old = total/count.clip(1)
        between = (mu-old)**2 * (count*n)/(count+n).clip(1)
        ss += sd.astype(float)**2 * n.sum((0,1)) + between.sum((0,1))
        total += mu.astype(float)*n
        count += n
    return (total/count.clip(1)).astype(np.float32),np.sqrt(ss/count.sum((0,1)).clip(1)).astype(np.float32),count


def sample(x,r,m,h,norm):
    native = tuple(v[..., :6] for v in norm)
    av = tuple(v[..., 6:6+len(CHANNELS)] for v in norm)
    basic,_ = history(x[...,:6],r[...,:6]>0,r[...,:6],m,h,native)
    other,prior = history(x[...,6:],r[...,6:]>0,r[...,6:],m,h,av,DURATIONS)
    prev,ok = expand(prior,np.isfinite(prior))
    return np.concatenate([basic,other],-1),np.where(ok,prev,np.nan)


def assemble(old, old_sha, base, base_sha, out, first, rain_support=False):
    baseline = pinned(base/"manifest.json",base_sha)
    meta = pinned(old/"manifest.json",old_sha)
    if (any(meta[k]!=baseline[k] for k in ("plan","stations","upper","qc"))
            or meta["plan"]!=sha256(PLAN) or meta["upper"]!=UPPER
            or [s["id"] for s in meta["stations"]]!=list(PANEL) or first not in (2005,2023)):
        raise ValueError("Mismatched panel")
    quarantine = {} if rain_support else None
    norm = normals(old,meta,base,baseline,first,quarantine)
    out.mkdir(exist_ok=False)
    np.savez(out/"norm.npz",mean=norm[0][...,6:],std=norm[1][6:],counts=norm[2][...,6:],
             native_mean=norm[0][...,:6],native_std=norm[1][:6],native_count=norm[2][...,:6])
    latlon = np.array([[s["latitude"],s["longitude"]] for s in baseline["stations"]])
    xyz = unit_xyz(*latlon.T)
    data = dict(plan=sha256(PLAN),first=first,upper=UPPER,annual=old_sha,base=base_sha,
                channels=CHANNELS+EVENTS,units=UNITS+("1",)*len(EVENTS),leads=LEADS.tolist(),
                files={"norm.npz":sha256(out/"norm.npz")},stations=PANEL,samples={},
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    if rain_support:
        data.update(rain_policy=sha256(RAIN_PLAN),quarantined_hours=quarantine)
    for split,part,years in (("train","train",range(first,2025)),("validation","validation",[2025]),
                              ("fresh","test",[2026])):
        with np.load(verified(base/(part+".npz"),baseline["igra"][part]["sha256"]),allow_pickle=False) as f:
            times, profiles = f["time"],f["profile"]
        annual = {}
        surfaces, contexts, priors, months, truth, masks, profile, dates = [],[],[],[],[],[],[],[]
        for year in years:
            pair = (base,baseline) if year>=2023 else (old,meta)
            x,r,m,hours,start = year_arrays(*pair,year,quarantine)
            times_at = start + hours*3600
            index = np.searchsorted(times,times_at)
            if not np.array_equal(times[index],times_at):
                raise ValueError("IGRA cycle mismatch")
            dates.extend(times_at.tolist())
            profile.append(profiles[index])
            history_rows, prior = zip(*(sample(x,r,m,h,norm) for h in hours))
            surfaces.append(np.stack(history_rows))
            priors.append(np.stack(prior))
            phase = 2*np.pi*hours/8766
            contexts.append(np.stack([np.column_stack([xyz,np.full(len(PANEL),np.sin(p)),
                                                       np.full(len(PANEL),np.cos(p))]) for p in phase]))
            target = hours[:,None]+LEADS
            months.append(m[target])
            y,mask = expand(x[target][...,6:],r[target][...,6:]>0)
            for i,ids in enumerate(target):
                mask[i,...,3:6] &= accumulation_mask(r[ids,:,6:],ids,LEADS)
            mask[..., -1] &= mask[..., 3]
            if split=="train":
                annual[str(year)] = dict(available=int(mask.sum()), ig_with_target=int(
                    (mask.any((1,3)) & (profiles[index,...,-1]>0)).sum()))
                if not mask.any():
                    raise ValueError(f"No aviation targets in {year}")
            truth.append(y.transpose(0,2,1,3))
            masks.append(mask.transpose(0,2,1,3))
        def flat(items):
            a = np.concatenate(items)
            return a.reshape(-1,*a.shape[2:]).astype(np.float32)
        path = out/(split+".npz")
        surface = flat(surfaces)
        np.savez_compressed(path,surface=surface,context=flat(contexts),prior=flat(priors),
                            profile=flat(profile),latlon=latlon,month=np.concatenate(months))
        data["samples"][split] = dict(issues=[str(np.datetime64(t,"s"))+"+00:00" for t in dates],training=annual)
        data["files"][path.name] = sha256(path)
        y,mask = flat(truth),flat(masks).astype(bool)
        if split=="train":
            known = (surface[...,6:12].any((1,2)) | surface[...,28:].any((1,2)))
            idx = np.arange(len(mask))
            available = norm[2][...,6:][np.concatenate(months)[idx//len(PANEL)], (idx%len(PANEL))[:,None]]>0
            mask &= available & known[:,None,None]
            active = lead_support(y[:, :, None, :],mask[:, :, None, :]) & (norm[1][6:]>0)
            data.update(lead_support=active.tolist(),active=active.any(0).tolist())
            keep = (mask & active).any((1,2))
            years_by_row = np.repeat(np.array(dates,dtype="datetime64[s]").astype("datetime64[Y]").astype(int)+1970,
                                     len(PANEL))
            has_igra = flat(profile)[:,-1]>0
            for year,record in annual.items():
                admitted = keep & (years_by_row==int(year))
                record["admitted"] = int(admitted.sum())
                record["admitted_igra"] = int((admitted & has_igra).sum())
                if not record["admitted_igra"]:
                    raise ValueError(f"No eligible joint station-issue in {year}")
        path = out/(split+"-truth.npz")
        np.savez_compressed(path,y=np.where(mask,y,0.),mask=mask)
        data["files"][path.name] = sha256(path)
        print(split,len(dates),"stations",len(PANEL),flush=True)
    atomic_json(out/"stage.json",data)
    print("stage",first,sha256(out/"stage.json"),flush=True)


if __name__=="__main__":
    args = ArgumentParser(description=__doc__)
    for k in ("old","old_sha","base","base_sha","out"):
        args.add_argument(k,type=str if k.endswith("_sha") else Path)
    args.add_argument("--first",type=int,choices=(2005,2023),required=True)
    args.add_argument("--rain-support",action="store_true")
    assemble(**vars(args.parse_args()))
