"""Depict an immutable physical forecast using only its issued fields and masks."""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .grid import build_grid, build_mesh8_grid, grid_cell_count, unit_xyz
from .pipeline.io import MAX_JSON, artifact, atomic_json, local_path, parse_json, sha256
from .vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES

_LEADS = tuple(range(0, 73, 3))
_MAP_LEADS = (24, 48, 72)
_SPACING_DEGREES = 5
_MISSING_COLOR = "#cbd5e1"
_SCALARS = {
    "temperature": "Температура",
    "specific_humidity": "Удельная влажность",
    "geopotential": "Геопотенциал",
    "omega": "Вертикальная скорость по давлению",
}
# 25 Mesh-8 frames of float64 profile values and boolean support fit this limit.
_MAX_NPZ_BYTES = 40 * 1024**3


def _utc(text):
    issue = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if issue.utcoffset() != timedelta(0) or issue.microsecond:
        raise ValueError("Forecast times must use UTC and have whole seconds.")
    return issue.astimezone(timezone.utc)


def _bounded_manifest(path):
    if not path.is_file() or path.stat().st_size > MAX_JSON:
        raise ValueError("Forecast manifest must be a bounded regular file.")
    with path.open("rb") as handle:
        raw = handle.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("Forecast manifest has exceeded its size limit.")
    return parse_json(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _source_bundle(source, issue):
    """Recognise an issued joint product or the explicitly identified legacy snapshot."""
    current = local_path(source, "forecast.json")
    if current.exists():
        metadata, manifest_sha = _bounded_manifest(current)
        if (metadata["schema"] != "joint-observation-research-forecast-1"
                or _utc(metadata["issue_time"]) != issue
                or metadata["lead_hours"] != list(_LEADS)
                or [_utc(value) for value in metadata["valid_times"]]
                != [issue + timedelta(hours=lead) for lead in _LEADS]
                or metadata["pressure_pa"] != [level * 100 for level in PRESSURE_HPA]
                or metadata["profile_variables"] != list(PROFILE_VARIABLES)
                or metadata["profile_units"] != list(PROFILE_UNITS)):
            raise ValueError("Joint forecast metadata differs from the accepted 72-hour profile contract.")
        mesh = metadata["mesh_level"]
        if type(mesh) is not int or not 0 <= mesh <= 8 or metadata["grid_cells"] != grid_cell_count(mesh):
            raise ValueError("Joint forecast geometry differs from the declared mesh level.")
        return (current, manifest_sha, metadata, "forecast.npz", metadata["forecast_npz_sha256"],
                mesh, "profile_variable_mask")

    legacy = local_path(source, "manifest.json")
    metadata, manifest_sha = _bounded_manifest(legacy)
    if metadata["architecture"] != "joint-measured-coupled-trend-v1" or metadata["horizon_hours"] != 72:
        raise ValueError("Unknown historical snapshot or incomplete forecast horizon.")
    windows = [window for window in metadata["windows"] if _utc(window["issue"]) == issue]
    filename = issue.strftime("%Y%m%dT%H%M%SZ") + ".npz"
    if len(windows) != 1 or windows[0]["filename"] != filename:
        raise ValueError("Historical snapshot does not uniquely identify this issue.")
    return legacy, manifest_sha, metadata, filename, windows[0]["forecast_sha256"], 4, "profile_norm_mask"


def _array_header(archive, stream, name, shape, dtypes):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        actual, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        actual, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported array header version.")
    payload = stream.tell()
    if (actual != shape or fortran or dtype.name not in dtypes
            or archive.getinfo(name).file_size != payload + np.prod(shape, dtype=np.int64) * dtype.itemsize):
        raise ValueError("Forecast array layout, shape or dtype differs: " + name)
    return payload, dtype


def _small_array(archive, variable, shape, dtypes):
    name = variable + ".npy"
    with archive.open(name) as stream:
        _, dtype = _array_header(archive, stream, name, shape, dtypes)
        return np.frombuffer(stream.read(), dtype=dtype).reshape(shape)


def _sample_cube(archive, variable, shape, dtypes, cells, level, channel):
    """Read selected leads in cell batches, including compressed Mesh-8 arrays."""
    name = variable + ".npy"
    channels_per_cell = shape[2] * shape[3]
    with archive.open(name) as stream:
        payload, dtype = _array_header(archive, stream, name, shape, dtypes)
        result = np.empty((len(_MAP_LEADS), len(cells)), dtype=dtype)
        for index, lead in enumerate(_MAP_LEADS):
            offset = payload + (lead // 3) * shape[1] * channels_per_cell * dtype.itemsize
            for start in range(0, shape[1], 4096):
                stop = min(start + 4096, shape[1])
                first, last = np.searchsorted(cells, [start, stop])
                if first == last:
                    continue
                stream.seek(offset + start * channels_per_cell * dtype.itemsize)
                block = stream.read((stop - start) * channels_per_cell * dtype.itemsize)
                cube = np.frombuffer(block, dtype=dtype).reshape(stop - start, shape[2], shape[3])
                result[index, first:last] = cube[cells[first:last] - start, level, channel]
    return result


def read_forecast_maps(source, issue_time, *, variable="temperature", pressure_hpa=500):
    """Sample profile values and independent masks without accessing any targets."""
    source = Path(source)
    issue = _utc(issue_time)
    if variable not in _SCALARS or pressure_hpa not in PRESSURE_HPA:
        raise ValueError("Choose an available scalar and one of the 37 standard pressure levels.")
    channel, level = PROFILE_VARIABLES.index(variable), PRESSURE_HPA.index(pressure_hpa)
    manifest, manifest_sha, metadata, filename, expected, mesh, mask = _source_bundle(source, issue)
    if metadata["future_targets_read"] is not False:
        raise ValueError("Forecast archive must explicitly report no target reads.")
    path = artifact(source, {"path": filename, "sha256": expected}, limit=_MAX_NPZ_BYTES)
    grid = build_mesh8_grid() if mesh == 8 else build_grid(mesh)
    if grid.fingerprint != metadata["grid_fingerprint"]:
        raise ValueError("Rebuilt mesh fingerprint differs from the forecast manifest.")
    count = grid.n_cells
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) > 32 or len({member.filename for member in members}) != len(members)
                or sum(member.file_size for member in members) > _MAX_NPZ_BYTES):
            raise ValueError("Forecast archive exceeds its member or expanded-size bounds.")
        if mask != "profile_norm_mask":
            xyz = _small_array(archive, "xyz", (count, 3), ("float32", "float64"))
            leads = _small_array(archive, "lead_hours", (25,), ("int32", "int64"))
            pressures = _small_array(archive, "pressure_pa", (37,), ("int32", "int64"))
            if not np.array_equal(leads, _LEADS) or not np.array_equal(pressures, np.array(PRESSURE_HPA) * 100):
                raise ValueError("Archive lead or pressure axis differs from its metadata.")
            # Tolerate float32 storage without allowing a reordered or shifted mesh.
            if not np.allclose(xyz, grid.xyz, rtol=0, atol=1e-7):
                raise ValueError("Forecast cell coordinates or ordering differ from the rebuilt mesh.")

        lon = np.arange(-180, 180, _SPACING_DEGREES) + _SPACING_DEGREES / 2
        lat = np.arange(-90, 90, _SPACING_DEGREES) + _SPACING_DEGREES / 2
        longitude, latitude = np.meshgrid(lon, lat)
        indices = grid.tree.query(unit_xyz(latitude, longitude))[1]
        cells, inverse = np.unique(indices, return_inverse=True)
        shape = (25, count, len(PRESSURE_HPA), len(PROFILE_VARIABLES))
        values = _sample_cube(archive, "profiles", shape, ("float32", "float64"), cells, level, channel)
        support = _sample_cube(archive, mask, shape, ("bool",), cells, level, channel)
    if not np.isfinite(values[support]).all():
        raise ValueError("A sampled value is nonfinite on declared forecast support.")
    if sha256(manifest) != manifest_sha or sha256(path) != expected:
        raise ValueError("Forecast archive changed during depiction.")

    fields = np.ma.array(values, mask=~support)[:, inverse.reshape(-1)].reshape((len(_MAP_LEADS), *indices.shape))
    report = {
        "schema": "weather-forecast-depiction-1",
        "source_contract": metadata.get("schema", metadata.get("architecture")),
        "source_manifest": manifest.name,
        "source_manifest_sha256": manifest_sha,
        "forecast_archive": path.name,
        "forecast_sha256": expected,
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "forecast_source_revision": metadata.get("source_revision", metadata.get("source_commit")),
        "grid_fingerprint": metadata["grid_fingerprint"],
        "native_mesh_level": mesh,
        "issue_time": issue.isoformat(),
        "variable": variable,
        "unit": PROFILE_UNITS[channel],
        "pressure_hpa": pressure_hpa,
        "mask_source": mask,
        "preview_sampling": "nearest spherical cell centre",
        "preview_spacing_degrees": _SPACING_DEGREES,
        "verification_scope": "research_forecast_visualisation",
        "future_target_reads": False,
        "scientific_acceptance": False,
        "leads": [
            {"lead_hours": lead, "valid_time": (issue + timedelta(hours=lead)).isoformat(),
             "sample_count": field.size, "supported_samples": int(field.count()),
             "masked_samples": int(field.size - field.count()),
             "minimum": float(field.min()) if field.count() else None,
             "maximum": float(field.max()) if field.count() else None}
            for lead, field in zip(_MAP_LEADS, fields)
        ],
    }
    return fields, report


def render_maps(fields, report, output):
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    figure = Figure(figsize=(10, 13), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(_MAP_LEADS), 1, sharex=True)
    title = _SCALARS[report["variable"]]
    issue = _utc(report["issue_time"])
    caption = ("Маска опоры модели. Независимая маска выдачи отсутствует."
               if report["mask_source"] == "profile_norm_mask" else "Показана маска исследовательской выдачи.")
    figure.suptitle(f"{title}, {report['pressure_hpa']} гПа · выпуск {issue:%Y-%m-%d %H:%M UTC}\n{caption}",
                    fontsize=13)
    unit = report["unit"]
    valid = fields.compressed()
    lower, upper = (float(valid.min()), float(valid.max())) if valid.size else (None, None)
    report["shared_colour_range"] = [lower, upper] if valid.size else None
    norm = Normalize(lower, upper) if lower != upper else None
    colour_map = colormaps["viridis"] if norm else ListedColormap(["#238a8d"])
    colour_map = colour_map.with_extremes(bad=_MISSING_COLOR)
    for axis, layer, meta in zip(axes, fields, report["leads"]):
        valid_time = _utc(meta["valid_time"])
        image = axis.imshow(layer, origin="lower", extent=(-180, 180, -90, 90), interpolation="nearest",
                            cmap=colour_map, norm=norm)
        axis.set_title(f"+{meta['lead_hours']} ч · {valid_time:%Y-%m-%d %H:%M UTC} · "
                       f"{meta['supported_samples']}/{meta['sample_count']} точек с опорой", fontsize=10)
        axis.set_ylabel("Широта, °")
        axis.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        axis.set_yticks([-90, -60, -30, 0, 30, 60, 90])
        axis.grid(alpha=0.2)
        if not layer.count():
            axis.text(0, 0, "Нет опоры", ha="center", va="center")
    axes[-1].set_xlabel("Долгота, °")
    axes[0].legend(handles=[Patch(facecolor=_MISSING_COLOR, edgecolor="0.5", label="Нет опоры")],
                   loc="lower left", fontsize=8)
    if norm:
        figure.colorbar(image, ax=axes, orientation="horizontal", label=f"{title}, {unit}", shrink=0.7)
    elif valid.size:
        figure.supxlabel(f"Все поддержанные точки: {lower:g} {unit}")
    figure.savefig(output, metadata={"Title": f"{title}, {report['pressure_hpa']} hPa"})


def depict_forecast(source, issue_time, output, *, variable="temperature", pressure_hpa=500):
    output = Path(output)
    if output.exists() or output.is_symlink() or any(parent.is_symlink() for parent in output.parents):
        raise FileExistsError("Choose a new depiction directory without symlink parents.")
    fields, report = read_forecast_maps(source, issue_time, variable=variable, pressure_hpa=pressure_hpa)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".depiction-", dir=output.parent) as temporary:
        stage = Path(temporary) / "product"
        stage.mkdir()
        png = stage / "forecast.png"
        render_maps(fields, report, png)
        report["figure"] = {"path": png.name, "sha256": sha256(png)}
        atomic_json(stage / "depiction.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Depiction output appeared during rendering.")
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variable", choices=_SCALARS, default="temperature")
    parser.add_argument("--pressure-hpa", type=int, choices=PRESSURE_HPA, default=500)
    args = parser.parse_args(argv)
    report = depict_forecast(args.source, args.issue, args.output, variable=args.variable,
                             pressure_hpa=args.pressure_hpa)
    print(f"Saved {args.output / report['figure']['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
