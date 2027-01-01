"""Export LOSS72 damped profiles and alerts derived independently from STABLE72."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json, digest, read_json, sha256
from scripts.energy_issuance import stamp
from scripts.high72_calendar import schedule
from scripts.issue_real_fields import LIMITS, LEADS, PRESSURE, _write
from scripts.loss72_pairs import PARENT, PLAN
from scripts.loss72_risk import VARIANTS, predict
from scripts.meteo_export import products
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_export import RISK


def probabilities(stable, coords, issue, model):
    """Probability exists only for complete forecast vectors from +3 to +72 h."""
    out = np.full(stable.shape[:-1], np.nan, dtype=np.float64)
    for i, hours in enumerate(LEADS[1:], start=1):
        u, v = stable[i, ..., 2], stable[i, ..., 3]
        cell, level = np.nonzero(np.isfinite(u) & np.isfinite(v))
        x = dict(u=u[cell, level], v=v[cell, level], pa=PRESSURE[level],
                 lat=coords[cell, 0], hours=np.full(len(cell), hours),
                 month=np.full(len(cell), issue.month))
        p = predict(model, x)
        if p.shape != cell.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid LOSS72 probabilities")
        out[i, cell, level] = p
    return out


def write(path, grid, issue, damp, stable, model, provenance):
    shape = (len(LEADS), grid.n_cells, len(PRESSURE), 6)
    if (damp.shape != shape or stable.shape != shape or np.isinf(damp).any() or np.isinf(stable).any()
            or not np.array_equal(np.isfinite(damp), np.isfinite(stable))):
        raise ValueError("Changed LOSS72 grid or support")
    threshold = np.float64(model["threshold"])
    if not 0. <= threshold <= 1.:
        raise ValueError("Invalid LOSS72 alert threshold")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    coords = latlon(grid.xyz)
    fields = products(damp)
    fields[RISK] = (probabilities(stable, coords, issue, model), "1")
    attributes = dict(provenance, analysis_variant="damp", grid_sha256=grid.fingerprint,
                      risk_model_sha256=digest(model), issue_time=issue.isoformat())
    axes = {
        "time": ("time", LEADS, "i", issue.strftime("hours since %Y-%m-%d %H:%M:%S +00:00")),
        "lead_hours": ("time", LEADS, "i", "h"),
        "is_analysis": ("time", LEADS == 0, "b", "1"),
        "pressure": ("pressure", PRESSURE, "i", "Pa"),
        "latitude": ("cell", coords[:, 0], "d", "degrees_north"),
        "longitude": ("cell", coords[:, 1], "d", "degrees_east"),
        "cell_area": ("cell", grid.areas_m2, "d", "m2"),
    }
    dims = ("time", "cell", "pressure")
    with netcdf_file(path, "w", version=2) as nc:
        nc.title = "LOSS72 retrospective isobaric forecast"
        nc.comment = LIMITS
        nc.omega_note = "Diagnostic pressure velocity. No direct observations."
        nc.alert_probability_threshold = threshold
        for key, value in attributes.items():
            setattr(nc, key, value)
        for dim, n in zip(dims, shape[:3]):
            nc.createDimension(dim, n)
        for key, (dim, values, dtype, unit) in axes.items():
            _write(nc, key, (dim,), values, dtype, units=unit)
        nc.variables["pressure"].positive = "down"
        for key, (values, unit) in fields.items():
            dtype = "d" if key == RISK else "f"
            with np.errstate(over="raise", invalid="raise"):
                stored = values.astype(dtype)
            if np.isinf(stored).any():
                raise ValueError("Infinite LOSS72 output")
            _write(nc, key, dims, stored, dtype, units=unit, coordinates="latitude longitude",
                   _FillValue=stored.dtype.type(np.nan))
            _write(nc, key+"_mask", dims, np.isfinite(values), "b")
        nc.variables[RISK].long_name = "Probability of wind speed >= 30 m s-1 from undamped STABLE72"
        nc.variables[RISK].alert_probability_threshold = threshold

    with netcdf_file(path, "r", mmap=False) as nc:
        if (any(getattr(nc, k) != v.encode("ascii") for k, v in attributes.items())
                or nc.alert_probability_threshold != threshold
                or nc.variables[RISK].alert_probability_threshold != threshold):
            raise ValueError("LOSS72 provenance round trip failed")
        for key, (_, values, _, unit) in axes.items():
            if nc.variables[key].units != unit.encode("ascii") or not np.array_equal(nc.variables[key][:], values):
                raise ValueError("LOSS72 axis round trip failed: "+key)
        for key, (values, unit) in fields.items():
            stored = nc.variables[key]
            if (stored.units != unit.encode("ascii") or stored.dimensions != dims
                    or not np.array_equal(stored[:], values.astype("d" if key == RISK else "f"), equal_nan=True)
                    or not np.array_equal(nc.variables[key+"_mask"][:], np.isfinite(values))):
                raise ValueError("LOSS72 field or mask round trip failed: "+key)


def export(root, stable, issued):
    cfg = read_json(PLAN)
    issues, _ = schedule(pinned(PARENT, cfg["stable_plan"]))
    keys = {stamp(t, "both") for t in issues}
    receipt = pinned(root/"issued/issued.json", issued)
    parent = pinned(stable/"issued/issued.json", cfg["issued"])
    heads = pinned(root/"heads.json", receipt["heads"])
    grid = build_grid(4)
    if (receipt["parent"] != cfg["issued"] or receipt["plan"] != sha256(PLAN)
            or parent["plan"] != cfg["stable_plan"] or parent["choice"] != cfg["choice"]
            or heads["plan"] != receipt["plan"] or heads["test_read"] is not False
            or set(heads["risk"]) != set(VARIANTS) or heads["selected"] not in VARIANTS
            or any(r["grid"] != grid.fingerprint or r["test_read"] is not False
                   or set(r["cases"]) != keys for r in (receipt, parent))):
        raise ValueError("Unverified LOSS72 issuance")
    model = heads["risk"][heads["selected"]]
    provenance = dict(issued_sha256=issued, parent_sha256=cfg["issued"], plan_sha256=receipt["plan"],
                      heads_sha256=receipt["heads"], risk_variant=heads["selected"],
                      vector_model_sha256=digest(heads["vector"]), dynamics_sha256=cfg["choice"])
    out = root/"netcdf"
    out.mkdir(exist_ok=False)
    files, sources = {}, {}
    for issue in issues:
        key = stamp(issue, "both")
        a = receipt["cases"][key]["files"]["damp"]
        b = parent["cases"][key]["files"]["new"]
        damp = np.load(verified(root/"issued"/key/"damp.npy", a), allow_pickle=False)
        raw = np.load(verified(stable/"issued"/key/"new.npy", b), allow_pickle=False)
        path = out/(key+".nc")
        sources[key] = dict(source_sha256=a, probability_source_sha256=b)
        write(path, grid, issue, damp, raw, model, dict(provenance, **sources[key]))
        files[path.name] = sha256(path)
        print(path.name, files[path.name], flush=True)
    atomic_json(out/"index.json", dict(issued=issued, files=files, sources=sources,
                                       risk_model_sha256=digest(model), threshold=model["threshold"],
                                       scientific_acceptance=False, **provenance))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stable", type=Path)
    parser.add_argument("issued")
    export(**vars(parser.parse_args()))
