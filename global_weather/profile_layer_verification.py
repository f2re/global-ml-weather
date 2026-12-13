"""Independent diagnostics from frozen forecast-observation profile pairs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import itertools
import json
import math
from pathlib import Path

from .pipeline.io import atomic_json, sha256
from .profile_physics import EPSILON, MAX_LAYER_LOG_PRESSURE_SPAN, MIN_LAYER_LOG_PRESSURE_SPAN, RD
from .vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES

PRESSURES_PA = tuple(p * 100 for p in PRESSURE_HPA)
_LOG_PRESSURES = tuple(math.log(p) for p in PRESSURES_PA)
DENSITY = "derived_moist_air_density"
SCALAR_UNITS = dict(zip(PROFILE_VARIABLES[:5], PROFILE_UNITS[:5]))
SCALAR_UNITS[DENSITY] = "kg m-3"
LAYER_UNITS = {
    "geopotential_thickness": "m2 s-2",
    "u_shear_per_neg_log_pressure": "m s-1",
    "v_shear_per_neg_log_pressure": "m s-1",
    "hydrostatic_residual": "m2 s-2",
}
CONTROLS = ("persistence", "climatology")
MAX_LINE_BYTES = 64 * 1024
MAX_PROFILE_ROWS = 8192


@dataclass
class _Errors:
    count: int = 0
    absolute: float = 0.0
    squared: float = 0.0
    signed: float = 0.0

    def add(self, prediction, observation):
        error = prediction - observation
        self.count += 1
        self.absolute += abs(error)
        self.squared += error * error
        self.signed += error
        if not math.isfinite(self.squared):
            raise ValueError("Squared diagnostic error exceeds float range.")

    def result(self):
        if not self.count:
            return dict(count=0, mae=None, rmse=None, bias=None)
        return dict(count=self.count, mae=self.absolute / self.count,
                    rmse=math.sqrt(self.squared / self.count), bias=self.signed / self.count)


class _Cell:
    def __init__(self):
        self.errors = _Errors()
        self.pairs = {}

    def add(self, predicted, observed, controls=()):
        self.errors.add(predicted, observed)
        for name, value in controls:
            if value is None:
                continue
            if name not in self.pairs:
                self.pairs[name] = (_Errors(), _Errors())
            model, control = self.pairs[name]
            model.add(predicted, observed)
            control.add(value, observed)

    def result(self):
        paired = {}
        for name, (model, control) in self.pairs.items():
            model_metrics, control_metrics = model.result(), control.result()
            rmse = control_metrics["rmse"]
            skill = 1 - model_metrics["rmse"] / rmse if rmse else None
            paired[name] = dict(model=model_metrics, control=control_metrics, skill_rmse=skill)
        return dict(model=self.errors.result(), paired_controls=paired)


@dataclass(frozen=True)
class _Pair:
    issue: datetime
    when: datetime
    profile: str
    provider: str
    identity: str
    latitude: float
    longitude: float
    pressure: float
    variable: str
    predicted: float
    observed: float
    controls: tuple

    @property
    def group(self):
        return self.when, self.profile

    @property
    def lead(self):
        return math.ceil((self.when - self.issue).total_seconds() / 10800) * 3


def _time(value):
    if not isinstance(value, str):
        raise ValueError("Expected a timestamp with an explicit UTC offset.")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("Pair timestamps must be in UTC.")
    return parsed.astimezone(timezone.utc)


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Profile pair contains a nonfinite or nonnumeric value.")
    return float(value)


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Profile pair lacks observation, provider, or launch identity.")
    return value


def _pair(row, issue):
    when = _time(row["observed_at"])
    if not 0 < (when - issue).total_seconds() <= 72 * 3600:
        raise ValueError("Profile target is outside the open-left 72-hour forecast window.")
    variable = row["variable"]
    if (variable not in PROFILE_VARIABLES[:5] or row["units"] != SCALAR_UNITS[variable]
            or row.get("verification_variable", variable) != variable):
        raise ValueError("Unknown profile quantity or inconsistent physical unit.")
    lat, lon, pressure = map(_number, (row["latitude"], row["longitude"], row["pressure_pa"]))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and PRESSURES_PA[-1] <= pressure <= PRESSURES_PA[0]):
        raise ValueError("Profile pair is outside the supported spatial or pressure domain.")
    controls = tuple((key, _number(row[key])) for key in CONTROLS if row.get(key) is not None)
    return _Pair(issue, when, _text(row["profile_id"]), _text(row["provider"]), _text(row["observation_id"]),
                 lat, lon, pressure, variable, _number(row["predicted"]), _number(row["observed"]), controls)


def _rows(path, issues, counts):
    file_issue = None
    last_group = None
    with gzip.open(path, "rb") as stream:
        line_number = 0
        while line := stream.readline(MAX_LINE_BYTES + 1):
            line_number += 1
            try:
                if len(line) > MAX_LINE_BYTES:
                    raise ValueError("Profile pair line exceeds the byte limit.")
                row = json.loads(line)
                issue = _time(row["issue_time"])
                if file_issue is None:
                    if issue in issues:
                        raise ValueError("Issue already supplied in another pair file.")
                    issues.add(issue)
                    file_issue = issue
                elif issue != file_issue:
                    raise ValueError("A pair file must contain exactly one issue.")
                if row["kind"] == "station_native":
                    counts["station_native_rows_ignored"] += 1
                    continue
                if row["kind"] != "profile":
                    raise ValueError("Unknown pair kind.")
                pair = _pair(row, issue)
                if last_group is not None and pair.group < last_group:
                    raise ValueError("Profile rows are not ordered by observed time and launch ID.")
                last_group = pair.group
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            counts["profile_pairs"] += 1
            yield pair
    if file_issue is None:
        raise ValueError(f"Empty pair archive: {path}")


def _level(pressure):
    p_log = math.log(pressure)
    return PRESSURE_HPA[min(range(len(PRESSURE_HPA)), key=lambda i: abs(p_log - _LOG_PRESSURES[i]))]


def _air(temperature, humidity):
    """Return virtual temperature in K, with no dry-air substitution."""
    if temperature <= 0 or not 0 <= humidity < 1:
        return None
    value = temperature * (1 + (1 / EPSILON - 1) * humidity)
    return value if math.isfinite(value) else None


def _virtual_temperatures(rows):
    t = rows.get("temperature")
    q = rows.get("specific_humidity")
    if t is None or q is None:
        return None
    predicted, observed = _air(t.predicted, q.predicted), _air(t.observed, q.observed)
    return None if predicted is None or observed is None else (predicted, observed)


def _add_layers(levels, lead, layers, counts):
    pressures = sorted(levels, reverse=True)
    for lower, upper in zip(pressures, pressures[1:]):
        dlnp = math.log1p((lower - upper) / upper)
        if not MIN_LAYER_LOG_PRESSURE_SPAN <= dlnp <= MAX_LAYER_LOG_PRESSURE_SPAN:
            counts["pressure_spans_outside_layer_bounds"] += 1
            continue
        bottom, top = levels[lower], levels[upper]
        phi = None
        for quantity, field, scale in (
            ("geopotential_thickness", "geopotential", 1.0),
            ("u_shear_per_neg_log_pressure", "u", dlnp),
            ("v_shear_per_neg_log_pressure", "v", dlnp),
        ):
            if field in bottom and field in top:
                low, high = bottom[field], top[field]
                pair = ((high.predicted - low.predicted) / scale,
                        (high.observed - low.observed) / scale)
                layers[(lead, _level(lower), _level(upper), quantity)].add(*pair)
                if field == "geopotential":
                    phi = pair
        tv_lower, tv_upper = _virtual_temperatures(bottom), _virtual_temperatures(top)
        if phi is not None and tv_lower is not None and tv_upper is not None:
            residual = tuple(value - RD * 0.5 * (below + above) * dlnp
                             for value, below, above in zip(phi, tv_lower, tv_upper))
            layers[(lead, _level(lower), _level(upper), "hydrostatic_residual")].add(*residual)
            counts["hydrostatic_residual_layers"] += 1


def _add_profile(group, scalars, layers, counts):
    first = next(group)
    seen = set()
    columns = defaultdict(dict)
    for index, row in enumerate(itertools.chain((first,), group)):
        if index >= MAX_PROFILE_ROWS:
            raise ValueError("Time and profile group exceeds the supported row limit.")
        identity = row.provider, row.identity
        if identity in seen:
            raise ValueError("Duplicate observation identity in a profile slice.")
        seen.add(identity)
        levels = columns[(row.provider, row.latitude, row.longitude)]
        quantities = levels.setdefault(row.pressure, {})
        if row.variable in quantities:
            # Distinct measurement IDs at identical coordinates/time/pressure
            # remain distinct scalar pairs. They are ambiguous for derivation.
            quantities[row.variable] = None
            counts["ambiguous_collocations"] += 1
        else:
            quantities[row.variable] = row
        scalars[(row.lead, _level(row.pressure), row.variable)].add(row.predicted, row.observed, row.controls)

    for levels in columns.values():
        for pressure, quantities in levels.items():
            levels[pressure] = {name: pair for name, pair in quantities.items() if pair is not None}
        for pressure, quantities in levels.items():
            t, q = quantities.get("temperature"), quantities.get("specific_humidity")
            if t is None or q is None:
                continue
            tv = _virtual_temperatures(quantities)
            if tv is None:
                counts["invalid_density_collocations"] += 1
                continue
            scale = pressure / RD
            t_controls, q_controls = dict(t.controls), dict(q.controls)
            controls = []
            for name in CONTROLS:
                if name not in t_controls or name not in q_controls:
                    continue
                control_tv = _air(t_controls[name], q_controls[name])
                if control_tv is not None:
                    controls.append((name, scale / control_tv))
            scalars[(t.lead, _level(pressure), DENSITY)].add(scale / tv[0], scale / tv[1], controls)

        _add_layers(levels, first.lead, layers, counts)


def verify_pairs(paths):
    """Aggregate one ordered recorded comparison per issue without retaining profiles."""
    scalars = defaultdict(_Cell)
    layers = defaultdict(_Errors)
    issues = set()
    counts = Counter()
    inputs = []
    for path in map(Path, paths):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular local pair file: {path}")
        expected = sha256(path)
        for _, group in itertools.groupby(_rows(path, issues, counts), key=lambda row: row.group):
            _add_profile(group, scalars, layers, counts)
        if sha256(path) != expected:
            raise ValueError(f"Pair artifact changed during verification: {path}")
        inputs.append(dict(path=str(path), sha256=expected))
    if not counts["profile_pairs"]:
        raise ValueError("No profile pairs were supplied.")
    empty = _Cell()
    return {
        "schema": "joint-profile-layer-verification-1",
        "diagnostic_only": True,
        "scientific_acceptance": False,
        "inputs": inputs,
        "counts": dict(counts),
        "issues_utc": [issue.isoformat() for issue in sorted(issues)],
        "definitions": {
            "lead_bin": "open left, closed right, 3-hour bins from +3 to +72",
            "pressure_bin": "nearest standard log-pressure reporting level, no interpolation of pairs",
            "error": "forecast minus observation",
            "density": "derived proxy on exactly collocated T/q, rho = p/[Rd*T*(1+(1/epsilon-1)*q)]",
            "layers": "adjacent measured pressures in the same provider/launch/time/location",
            "layer_log_pressure_span_bounds": [MIN_LAYER_LOG_PRESSURE_SPAN, MAX_LAYER_LOG_PRESSURE_SPAN],
            "shear": "(upper wind minus lower wind) / ln(lower pressure / upper pressure)",
            "hydrostatic_residual": "difference of model and observational residuals, "
                                    "R=delta(Phi)-Rd*mean(Tv)*ln(lower pressure / upper pressure)",
            "control_support": "each control compared to model on its own common pairs",
            "counts": "scalar or layer pairs, not independent weather episodes",
        },
        "profile_metrics": [
            dict(lead_hours=lead, pressure_hpa=pressure, variable=variable, units=unit,
                 **scalars.get((lead, pressure, variable), empty).result())
            for lead in range(3, 73, 3)
            for pressure in PRESSURE_HPA
            for variable, unit in SCALAR_UNITS.items()
        ],
        "layer_metrics": [
            dict(lead_hours=lead, lower_pressure_hpa=lower, upper_pressure_hpa=upper,
                 variable=variable, units=LAYER_UNITS[variable], model=errors.result())
            for (lead, lower, upper, variable), errors in sorted(layers.items())
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new diagnostic output file.")
    atomic_json(args.output, verify_pairs(args.pairs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
