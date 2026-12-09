"""Research controls and episode-based calibration for surface pressure in Pa."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from math import ceil, isfinite

import numpy as np
from scipy.stats import beta

from .analysis.observation_operator import SURFACE_ELEVATION_TOLERANCE_M
from .contracts import ObservationEvent, select_as_issued
from .grid import EARTH_RADIUS_M, SphereGrid, unit_xyz
from .observations import utc

LEAD_HOURS = tuple(range(0, 73, 3))


@dataclass(frozen=True)
class CellPressureObservation:
    """An admitted measurement collocated to a cell's lower boundary."""

    event: ObservationEvent
    cell: int
    pressure_pa: float


def admit_ghcnh_pressure(
    record: Mapping, *, grid: SphereGrid, elevation_m: np.ndarray,
    terrain_datum: str, max_distance_m: float,
) -> CellPressureObservation | None:
    """Admit a verified GHCNh record at matching height, without reduction.

    The instrument metadata and actual readiness must have been reconciled
    upstream. Nominal station elevation and estimated archive latency are
    insufficient. The distance limit is fixed by the collocation policy.
    """
    elevations = np.asarray(elevation_m)
    if (elevations.shape != (grid.n_cells,) or not terrain_datum
            or not isfinite(max_distance_m) or not 0 <= max_distance_m <= np.pi * EARTH_RADIUS_M):
        raise ValueError("Invalid pressure collocation geometry or policy.")
    if (record.get("provider") != "NOAA_GHCNh" or record.get("source") != "station"
            or record.get("variable") != "surface_pressure" or record.get("units") != "Pa"
            or record.get("valid") is not True or record.get("instrument_height_verified") is not True
            or record.get("height_reference") != "model_lower_boundary"
            or record.get("pressure_reference_datum") != terrain_datum
            or record.get("actual_available_at") is None
            or record.get("availability_basis") == "assumed_archive_latency_not_historical_receipt"):
        return None
    try:
        ready = utc(record["actual_available_at"])
        if utc(record["available_at"]) != ready:
            return None
        identity, revision = record["observation_id"], record["revision"]
        if not isinstance(identity, str) or type(revision) is not int:
            return None
        event = ObservationEvent(identity, "NOAA_GHCNh", utc(record["observed_at"]), ready, revision)
        lat, lon, height, value = (record[field] for field in (
            "latitude", "longitude", "pressure_reference_elevation_m", "value",
        ))
        if not (all(not isinstance(x, (bool, np.bool_)) and isfinite(x) for x in (lat, lon, height, value))
                and -90 <= lat <= 90 and -180 <= lon <= 180 and 10_000 <= value <= 120_000):
            return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    chord, cell = grid.tree.query(unit_xyz(lat, lon))
    distance = 2 * EARTH_RADIUS_M * np.arcsin(min(1.0, chord / 2))
    if (distance > max_distance_m or not isfinite(elevations[cell])
            or abs(elevations[cell] - height) > SURFACE_ELEVATION_TOLERANCE_M):
        return None
    return CellPressureObservation(event, int(cell), float(value))


def persistence_pressure(
    observations: Iterable[CellPressureObservation], *, n_cells: int,
    issue_time: datetime, input_cutoff: datetime,
) -> tuple[np.ndarray, np.ndarray]:
    """Freeze the latest admitted pressure in each cell for the full rollout.

    Callers must establish the cell, height reference, Pa and observation
    provenance before entry. This control performs no spatial infilling.
    """
    issue, cutoff = utc(issue_time), utc(input_cutoff)
    if cutoff > issue or type(n_cells) is not int or n_cells < 1:
        raise ValueError("Invalid pressure cutoff or cell count.")
    start = issue - timedelta(hours=12)
    by_event: dict[ObservationEvent, CellPressureObservation] = {}
    versions: dict[tuple[str, str, int], CellPressureObservation] = {}
    for item in observations:
        event = item.event
        if not start < utc(event.observed_at) <= cutoff or utc(event.available_at) > cutoff:
            continue
        if (type(item.cell) is not int or not 0 <= item.cell < n_cells
                or not isfinite(item.pressure_pa) or item.pressure_pa <= 0):
            raise ValueError("An admitted pressure observation needs a valid cell and positive Pa.")
        key = (event.source, event.observation_id, event.revision)
        if key in versions and versions[key] != item:
            raise ValueError("Conflicting versions of a pressure observation.")
        versions[key] = item
        by_event[event] = item

    values = np.full(n_cells, np.nan)
    for event in select_as_issued(by_event, issue):
        item = by_event[event]
        # The selector sorts by actual observation time and stable identity.
        values[item.cell] = item.pressure_pa
    shape = (len(LEAD_HOURS), n_cells)
    return np.broadcast_to(values, shape), np.broadcast_to(np.isfinite(values), shape)


@dataclass(frozen=True)
class PressureMatch:
    """Forecast and independently collocated lower reference at issue + lead."""

    issue_time: datetime
    lead_hours: int
    stratum: str
    reference_id: str
    forecast_pa: float
    reference_lower_pa: float


@dataclass(frozen=True)
class PressureEpisode:
    episode_id: str
    start: datetime
    stop: datetime
    matches: Sequence[PressureMatch]


@dataclass(frozen=True)
class PressureRisk:
    lead_hours: int
    stratum: str
    calibration_episodes: int
    margin_pa: float | None
    check_paired_episodes: int
    check_evaluable_episodes: int
    check_violations: int
    risk_upper: float | None
    status: str


@dataclass(frozen=True)
class PressureCalibration:
    rows: tuple[PressureRisk, ...]
    alpha: float
    confidence: float
    minimum_episodes: int

    def lower_bounds(
        self, forecast_pa: np.ndarray, forecast_support: np.ndarray,
        strata: Sequence[str], admitted_domain: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Form candidate bounds, limited to the caller's admitted domain."""
        forecast = np.asarray(forecast_pa)
        available = np.asarray(forecast_support)
        domain = np.asarray(admitted_domain)
        shape = (len(LEAD_HOURS), len(strata))
        if (forecast.shape != shape or forecast.dtype.kind not in "fiu"
                or available.shape != shape or available.dtype != np.bool_
                or domain.shape != shape or domain.dtype != np.bool_):
            raise ValueError("Expected pressure and two boolean masks by lead and cell.")
        if (available & (~np.isfinite(forecast) | (forecast <= 0))).any():
            raise ValueError("Supported forecasts require finite positive Pa.")
        margins = {(row.lead_hours, row.stratum): row.margin_pa
                   for row in self.rows if row.status == "pass"}
        bounds = np.full(shape, np.nan)
        for index, lead in enumerate(LEAD_HOURS):
            row_margins = np.asarray([margins.get((lead, name), np.nan) for name in strata])
            active = available[index] & domain[index] & np.isfinite(row_margins)
            bounds[index, active] = forecast[index, active].astype(np.float64) - row_margins[active]
        support = np.isfinite(bounds) & (bounds > 0)
        bounds[~support] = np.nan
        return bounds, support


def _episode_errors(episodes, strata):
    maxima = defaultdict(list)
    reference_ids = {}
    episode_ids = set()
    windows = []
    for episode in episodes:
        start, stop = utc(episode.start), utc(episode.stop)
        if not episode.episode_id or episode.episode_id in episode_ids or start >= stop:
            raise ValueError("Pressure episodes require distinct IDs and ordered UTC windows.")
        episode_ids.add(episode.episode_id)
        windows.append((start, stop))
        errors = {}
        seen = set()
        for match in episode.matches:
            issue = utc(match.issue_time)
            if (type(match.lead_hours) is not int or match.lead_hours not in LEAD_HOURS
                    or match.stratum not in strata or not match.reference_id):
                raise ValueError("Pressure match violates lead, stratum or reference identity.")
            if not start <= issue - timedelta(hours=12) or issue + timedelta(hours=72) >= stop:
                raise ValueError("Pressure episode must contain the full issue and rollout window.")
            if not all(isfinite(p) and p > 0 for p in (match.forecast_pa, match.reference_lower_pa)):
                raise ValueError("Pressure matches require finite positive Pa.")
            forecast, reference = float(match.forecast_pa), float(match.reference_lower_pa)
            ref = (issue + timedelta(hours=match.lead_hours), reference,
                   match.stratum, episode.episode_id)
            previous = reference_ids.setdefault(match.reference_id, ref)
            if previous != ref:
                raise ValueError("Conflicting or reused pressure reference across episodes.")
            match_key = (issue, match.lead_hours, match.reference_id)
            if match_key in seen:
                raise ValueError("Duplicate pressure match.")
            seen.add(match_key)
            key = (match.lead_hours, match.stratum)
            error = max(0.0, forecast - reference)
            least_forecast, worst_error = errors.get(key, (float("inf"), 0.0))
            errors[key] = (min(least_forecast, forecast), max(worst_error, error))
        for key, pair in errors.items():
            maxima[key].append(pair)
    windows.sort()
    if any(stop > next_start for (_, stop), (next_start, _) in zip(windows, windows[1:])):
        raise ValueError("Pressure episode windows must be disjoint.")
    return maxima, episode_ids, reference_ids, windows


def calibrate_pressure(
    calibration: Sequence[PressureEpisode], check: Sequence[PressureEpisode], *,
    strata: Sequence[str], alpha: float, confidence: float, minimum_episodes: int,
) -> PressureCalibration:
    """Fit non-interpolated one-sided margins and check their episode risk.

    Only complete forecast/reference pairs are accepted. A check episode with
    any nonpositive candidate bound is conservatively considered unevaluable
    for that lead and stratum. Check evidence never changes the fitted margin.
    """
    strata = tuple(strata)
    if not strata or any(not isinstance(s, str) or not s for s in strata) or len(set(strata)) != len(strata):
        raise ValueError("Declare distinct, nonempty pressure strata.")
    if not (0 < alpha < 1 and 0 < confidence < 1) or type(minimum_episodes) is not int or minimum_episodes < 1:
        raise ValueError("Declare the risk, confidence and minimum episode count.")
    fit, fit_ids, fit_refs, fit_windows = _episode_errors(calibration, strata)
    test, test_ids, test_refs, test_windows = _episode_errors(check, strata)
    if (fit_ids & test_ids or fit_refs.keys() & test_refs.keys()
            or (fit_windows and test_windows and fit_windows[-1][1] > test_windows[0][0])):
        raise ValueError("Pressure calibration must precede an independent check partition.")

    rows = []
    for lead in LEAD_HOURS:
        for stratum in strata:
            key = (lead, stratum)
            errors = sorted(error for _, error in fit.get(key, ()))
            m = len(errors)
            k = ceil((m + 1) * (1 - Decimal(str(alpha))))
            margin = errors[k - 1] if minimum_episodes <= m and k <= m else None
            check_pairs = test.get(key, ())
            evaluable = [] if margin is None else [
                error for least_forecast, error in check_pairs if least_forecast > margin
            ]
            n = len(evaluable)
            violated = sum(error > margin for error in evaluable)
            upper = None
            status = "unverified"
            if n:
                upper = 1.0 if violated == n else float(beta.ppf(confidence, violated + 1, n - violated))
                if n >= minimum_episodes and n == len(check_pairs):
                    status = "pass" if upper <= alpha else "risk_not_demonstrated"
            rows.append(PressureRisk(lead, stratum, m, margin, len(check_pairs), n, violated, upper, status))
    return PressureCalibration(tuple(rows), alpha, confidence, minimum_episodes)


def pressure_area_coverage(
    support: np.ndarray, eligible: np.ndarray, areas_m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return supported area, eligible area and coverage fraction per lead."""
    supported, eligible, areas = map(np.asarray, (support, eligible, areas_m2))
    if (areas.ndim != 1 or areas.dtype.kind not in "fiu" or not np.isfinite(areas).all()
            or (areas <= 0).any() or supported.shape != eligible.shape
            or supported.shape != (len(LEAD_HOURS), len(areas))
            or supported.dtype != np.bool_ or eligible.dtype != np.bool_):
        raise ValueError("Expected lead/cell boolean masks and positive finite cell areas.")
    numerator = (supported & eligible) @ areas.astype(np.float64)
    denominator = eligible @ areas.astype(np.float64)
    fraction = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return numerator, denominator, fraction
