"""Exploratory paired block intervals on the already frozen AV20 forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.aviation_forecast import LEADS
from global_weather.pipeline.io import atomic_json
from scripts.aviation_profile_history import CHANNELS, LEADS as UPPER, align, artifact, sources
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.train_aviation import observations


def sums(y, a, b, axes):
    valid = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    errors = [np.where(valid, p.astype(float)-y, 0) for p in (a,b)]
    return np.stack([valid.sum(axes), *(np.square(e).sum(axes) for e in errors)], axis=-1)


def intervals(blocks, labels):
    """Rows are whole independent resampling units. Keep all paired forecasts together."""
    data = np.array(blocks, dtype=float).reshape(len(blocks),len(labels),3)
    n = len(data)
    if n < 2 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Invalid blocks")
    weights = np.random.default_rng(20261220).multinomial(n, np.full(n,1/n), size=20000)
    resampled = (weights @ data.reshape(n,-1)).reshape(len(weights),len(labels),3)
    result = {}
    tail = .025 / len(labels)
    for j,label in enumerate(labels):
        count,a,b = data[:,j].sum(0)
        if not count or not b:
            raise ValueError("No reference")
        row = resampled[:,j]
        ok = (row[:,0]>0) & (row[:,2]>0)
        record = dict(n=int(count),improvement=100*(1-np.sqrt(a/b)),valid_draws=int(ok.sum()))
        if ok.all():
            delta = 100*(1-np.sqrt(row[:,1]/row[:,2]))
            record.update(low=float(np.quantile(delta,tail)),high=float(np.quantile(delta,1-tail)))
        result[label] = record
    return result


def main(run, upper, stage, output):
    paired = pinned(run/"paired.json","46c4c96438bc9d89af433522a3714cd763bc72644e3b8eae46b789c76d743c13")
    parts = [run/"uptest", run/"recenttest"]
    manifests = [pinned(d/"issued.json",s) for d,s in zip(parts,paired["issued"],strict=True)]
    meta = pinned(upper/"manifest.json","6bb6c5aab7e13181247357f63b861f6eb8c806a1652ca7eea734a88f064a6a20")
    station = []
    for i,x,target in sources(upper,meta,"test"):
        a,b = [artifact(d,m["files"][str(i)])["pred"] for d,m in zip(parts,manifests,strict=True)]
        y,_ = align(x,artifact(upper,target))
        station.append(sums(y,a,b,(0,2)))
    history = intervals(station,[f"{lead}/{k}" for lead in UPPER for k in CHANNELS])
    root = run/"evaluation"
    receipt = pinned(root/"issued.json","8b325f7638e38fe319e2f6bd05066b50df78a5aff29a7c524aabbc97ca592115")
    meta = pinned(stage/"stage.json","ca97fd72f15be10289d3e9b41ea6ab64d32db19e0f2dbd459e97168570e3fa9c")
    y, m = observations(stage,meta,"fresh")

    def near(a):
        return a[:,LEADS<=6,:8].reshape(-1,len(meta["stations"]),6,8)

    base, av = [near(np.load(verified(root/f,receipt["files"][f]),allow_pickle=False)) for f in ("six.npy","aviation.npy")]
    obs = near(np.where(m.numpy(),y.numpy(),np.nan))
    airports = intervals(sums(obs,av,base,(1,2)),meta["channels"][:8])
    for k,items in paired["paired"].items():
        for name,r in items.items():
            row = history[f"{k}/{name}"]
            if row["n"]!=r["n"] or not np.isclose(row["improvement"],100*(1-r["long_rmse"]/r["recent_rmse"])):
                raise ValueError("Changed paired scores")
    atomic_json(output,dict(station_blocks=len(station),issue_blocks=len(obs),seed=20261220,draws=20000,
                            method="paired percentile, Bonferroni within each family at nominal 95%",
                            profiles=history,near=airports,exploratory=True,scientific_acceptance=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("run","upper","stage","output"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
