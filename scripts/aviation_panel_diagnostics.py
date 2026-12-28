"""Post-selection AV20-P diagnostics. Never choose an epoch or alter a forecast."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.aviation_forecast import LEADS
from global_weather.pipeline.io import atomic_json
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stage_aviation_panel import year_arrays
from scripts.train_aviation import Inputs, forecast, observations
from scripts.train_aviation_panel import ARMS

ISSUED = "b5216d611050f98a2c4fc33419c8c20a58d473fbc4027dfa61b512a5eb846af2"


def components(truth, mask, forecasts, scale):
    """Identical observed and forecast support, including any forecast gaps."""
    valid = mask.copy()
    for x in forecasts.values():
        if x.shape != truth.shape:
            raise ValueError("Unpaired forecasts")
        valid &= np.isfinite(x)
    n = valid.sum((0, 1))
    result = {}
    for arm, x in forecasts.items():
        err = (np.where(valid, x, 0.).astype(float)-np.where(valid, truth, 0.))/scale
        result[arm] = np.square(err).sum((0, 1))/n.clip(1)
    return {str(j): dict(n=int(n[j]), mse={k:float(x[j]) for k,x in result.items()}) for j in np.flatnonzero(n)}


def rain_years(root, base, meta):
    """Audit train-only seasonal means by site, retaining reported zero and extremes."""
    sources = [(root/"old", pinned(root/"old"/"manifest.json", meta["annual"])),
               (base, pinned(base/"manifest.json", meta["base"]))]
    result = {}
    for year in range(2005, 2025):
        x, ready, month, _, _ = year_arrays(*sources[int(year >= 2023)], year)
        hours = np.arange(len(x))
        keep = (hours > 49) & (hours < len(x)-42)
        report = {}
        for j, site in enumerate(meta["stations"]):
            row = {}
            for channel in range(3, 6):
                k = 6+channel
                valid = keep & (ready[:, j, k] > 0)
                if not valid.any():
                    continue
                values = x[valid, j, k].astype(float)
                months = month[valid]
                row[meta["channels"][channel]] = dict(
                    n=len(values), mean=float(values.mean()), maximum=float(values.max()),
                    wet=int((values > 0).sum()), above_50=int((values > 50).sum()),
                    monthly=[dict(n=int((months==m).sum()), total=float(values[months==m].sum()))
                             for m in range(12)])
            if row:
                report[site] = row
        result[str(year)] = report
    return result


def analyze(root, output, base=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    issued = pinned(root/"ptest/issued.json", ISSUED)
    if issued["test_targets_read"] is not False:
        raise ValueError("Unsealed predictions")
    fit = pinned(root/"pfit/selection.json", issued["selection"])
    meta = {k:pinned(root/k/"stage.json",h) for k,h in fit["identity"]["stages"].items()}
    valid, fresh, support = {}, {}, []
    for arm in ARMS:
        group, variant = arm.split("_")
        data = Inputs(root/group,meta[group],"validation")
        best = fit["models"][arm]["best"]
        weights = verified(root/"pfit"/arm/f"{best['epoch']:02}.pt",best["sha256"])
        state = torch.load(weights,map_location="cpu",weights_only=True)
        net = data.model()
        net.load_state_dict(state["model"])
        pred, ok = forecast(net,data,variant,"cpu")
        valid[arm] = pred.numpy()
        support.append(ok.numpy())
        name = arm+".npy"
        fresh[arm] = np.load(verified(root/"ptest"/name,issued["files"][name]),allow_pickle=False)
    short = Inputs(root/"short",meta["short"],"validation")
    y,m = observations(root/"short",meta["short"],"validation")
    scale = short.std.numpy().copy()
    scale[8:] = 1.
    stats = components(y.numpy(),m.numpy() & np.logical_and.reduce(support),valid,scale.clip(1e-8))
    for arm in ARMS:
        value = np.mean([x["mse"][arm] for x in stats.values()])
        if not np.isclose(value, fit["models"][arm]["best"]["score"], rtol=1e-4):
            raise ValueError("Validation score mismatch")
    test = Inputs(root/"short",meta["short"],"fresh")
    y,m = observations(root/"short",meta["short"],"fresh")
    near = m.numpy() & (LEADS<=6)[None,:,None]
    has = test.profile[:,-1].numpy().astype(bool)
    split = {}
    for label, use in (("with_igra",has),("without_igra",~has)):
        split[label] = components(y.numpy(),near & use[:,None,None],fresh,1.)
    rain = rain_years(root, base, meta["long"]) if base is not None else None
    atomic_json(output,dict(issued=ISSUED,channels=meta["short"]["channels"],validation_scaled=stats, rain=rain,
                near_physical=split,retrospective=True,scientific_acceptance=False))
    print("verified validation components and saved forecasts")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--base",type=Path)
    analyze(**vars(parser.parse_args()))
