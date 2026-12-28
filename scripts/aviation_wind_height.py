"""AV20U retrospective vector-wind errors by observed IGRA geopotential height."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid, latlon, unit_xyz
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.providers.upper_air import G0
from global_weather.seasonal_climatology import NATIVE_LEVELS, SeasonalClimatology, _enu
from global_weather.vertical import PROFILE_UNITS
from scripts.aviation_archive import checked
from scripts.aviation_profile_history import CHANNELS, LEADS, align, artifact, revision, sources
from scripts.aviation_profile_history_prepare import AXIS, PLAN


UPPER = "6bb6c5aab7e13181247357f63b861f6eb8c806a1652ca7eea734a88f064a6a20"
LONG = "652334755045233feffc9c21d1f84edd020cefff6bf98b6ef0910a2572f763c9"
RECENT = "ac73eda29d476f344619303e9adc44bacf7bdbc6660941872697a1834e2b0857"
NOAA = "d6543647483f0d470c8923e26ad8a4a33e3caaeb0843027032a7a49e9cef3589"
BANDS = ("0-2", "2-5", "5-10", "10-16", "16-25", "gt25")


def height_bins(phi):
    """Compare in the native float32 storage precision, including 25 km in 16–25."""
    edges = (np.array([2000, 5000, 10000, 16000], float)*G0).astype(phi.dtype)
    band = np.searchsorted(edges, phi, side="right")
    band[phi > 25000*G0] = 5
    return np.where(np.isfinite(phi) & (phi >= 0), band, -1)


def observations(x, target, long, recent):
    """Select both wind components at one measured level before classifying height."""
    observed, offset = align(x, target)
    shape = observed.shape
    for pred in (long, recent):
        if (not np.array_equal(pred["time"], x["time"]+11*3600)
                or not np.array_equal(pred["leads"], LEADS)
                or not np.array_equal(pred["coord"], x["coord"])
                or pred["pred"].shape != shape):
            raise ValueError("Wrong forecast time, coordinates, leads or dimensions")
    winds = [v[..., 2:4] for v in (observed, long["pred"], recent["pred"])]
    common = np.logical_and.reduce([np.isfinite(w).all(-1) for w in winds])
    row, h, level = np.nonzero(common)
    # align() enforces matching time, station location, observed ps and pressure.
    # Look up target Phi directly: no requirement to also have *input* Phi.
    nominal = x["time"][row]+LEADS[h]*3600
    index = np.searchsorted(target["time"], nominal)
    phi = target["y"][index, level, 4]
    return dict(lead=LEADS[h], valid=nominal-3600, coord=x["coord"][row], level=level,
                offset=offset[common], phi=phi, truth=winds[0][common], long=winds[1][common],
                recent=winds[2][common], persistence=x["x"][row, level, 2:4])


def project(grid, basis, coord, level, values, support):
    """Exact isobars, paired ENU vectors and the three-cell inverse-distance operator."""
    distance, cell = grid.tree.query(unit_xyz(*coord.T), k=3)
    weight = np.maximum(distance, 1e-9)**-2
    centre = distance[:, 0] < 1e-12
    weight[centre] = (1., 0., 0.)
    pair = values[cell, level[:, None], 2:4]
    keep = support[cell, level[:, None], 2:4].all(-1)
    if not np.isfinite(pair[keep]).all():
        raise ValueError("Invalid supported NOAA wind")
    weight = np.where(keep, weight, 0.)
    total = weight.sum(1, keepdims=True)
    cartesian = np.einsum("nk,nkv,nkvj->nj", weight, np.where(keep[..., None], pair, 0.), basis[cell])
    projected = np.einsum("nj,nvj->nv", cartesian, np.stack(_enu(*coord.T), axis=1))
    pressure = AXIS[level, None]
    valid = (total > 0) & (pressure >= 100*min(NATIVE_LEVELS)) & (pressure <= 100*max(NATIVE_LEVELS))
    return np.divide(projected, total, out=np.full_like(projected, np.nan), where=valid)


def reference(grid, climate, data):
    basis = np.stack(_enu(*latlon(grid.xyz).T), axis=1)
    result = np.full(data["truth"].shape, np.nan)
    times = data["valid"]
    ordered = np.argsort(times)
    for indices in np.split(ordered, np.flatnonzero(np.diff(times[ordered]))+1):
        when = datetime.fromtimestamp(int(times[indices[0]]), tz=timezone.utc)
        values, support = climate.sample(when)
        result[indices] = project(grid, basis, data["coord"][indices], data["level"][indices],
                                  values, support)
    return result


def summarize(data, keep):
    """Three explicitly different samples. Within each row U and V use identical pairs."""
    covered = np.isfinite(data["noaa"]).all(-1)
    result = {}
    for name, mask in (("all", keep), ("with_noaa", keep & covered), ("without_noaa", keep & ~covered)):
        n = int(mask.sum())
        result[name] = row = dict(n=n)
        if not n:
            continue
        row.update(u={}, v={}, offset_mean_minutes=float(data["offset"][mask].mean()/60))
        truth = data["truth"][mask].astype(float)
        for key in ("long", "recent", "persistence", "noaa"):
            if key == "noaa" and name != "with_noaa":
                continue
            rmse = np.sqrt(np.mean((data[key][mask]-truth)**2, axis=0))
            row["u"][key], row["v"][key] = map(float, rmse)
    return result


def layers(data, band, mask):
    return dict(all_pressures=summarize(data, mask), unknown_or_negative=summarize(data, mask & (band < 0)),
                **{name: summarize(data, mask & (band == i)) for i, name in enumerate(BANDS)})


def issued(path, expected):
    report = read_json(checked(path/"issued.json", expected))
    if (report["variables"] != list(CHANNELS) or report["units"] != list(PROFILE_UNITS[:5])
            or report["pressure_pa"] != AXIS.tolist() or report["test_targets_read"] is not False):
        raise ValueError("Incompatible AV20U forecast")
    return report


def audit(root, long, recent, noaa, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    upper = read_json(checked(root/"manifest.json", UPPER))
    checked(PLAN, upper["plan"])
    models = [(long, issued(long, LONG)), (recent, issued(recent, RECENT))]
    checked(noaa/"manifest.json", NOAA)
    grid = build_grid(4)
    climate = SeasonalClimatology(noaa, grid=grid)
    if climate.fingerprint != NOAA:
        raise ValueError("Wrong NOAA fingerprint")
    batches, seen = [], set()
    for i, x, labels in sources(root, upper, "test"):
        station = upper["stations"][i]["station"]
        forecasts = []
        for path, meta in models:
            ref = meta["files"][str(i)]
            if ref["station"] != station:
                raise ValueError("Wrong IGRA station")
            forecasts.append(artifact(path, ref))
        batches.append(observations(x, artifact(root, labels), *forecasts))
        seen.add(str(i))
    if not seen or any(set(meta["files"]) != seen for _, meta in models):
        raise ValueError("Incomplete test inventory")
    data = {k: np.concatenate([part[k] for part in batches]) for k in batches[0]}
    if not len(data["truth"]):
        raise ValueError("Empty paired wind sample")
    data["noaa"] = reference(grid, climate, data)
    band = height_bins(data["phi"])
    result = dict(schema="av20u-height-v1", commit=revision(), stations=len(seen), rmse_units="m s-1",
                  retrospective=True, scientific_acceptance=False, used_for_selection=False,
                  operator="IGRA measured geopotential / 9.80665, km bins left-closed except >25. "
                           "Full paired wind vectors only. Target times within 2 h of forecast validity. "
                           "NOAA NCEP1 1991-2020 monthly centres sampled at forecast validity, "
                           "Mesh4 ENU IDW3, pressure coverage 10-1000 hPa, no extrapolation.",
                  source_sha256=dict(upper=UPPER, annual=upper["annual"], plan=upper["plan"],
                                     issued_long=LONG, issued_recent=RECENT, noaa=NOAA,
                                     selections=[m["selection"] for _, m in models],
                                     noaa_originals=climate.payload["source_sha256"]),
                  pooled=layers(data, band, np.ones(len(band), bool)),
                  leads={str(h): layers(data, band, data["lead"] == h) for h in LEADS})
    climate.verify_sources()
    atomic_json(output, result)
    print("gt25", result["pooled"]["gt25"])
    print("complete", sha256(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "long", "recent", "noaa", "output"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
