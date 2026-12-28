"""Train-only monthly station means and pooled within-station/month anomaly scales."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .observation_data import NATIVE_VARIABLES, UNITS
from .observations import utc


class StationClimatology:
    """Station/month baselines with independent support counts for each variable."""

    SCHEMA = "station-monthly-climatology-2"
    SCALE_METHOD = "pooled_train_station_month_anomaly_population_std"

    def __init__(self, monthly_means: np.ndarray, stds: np.ndarray, metadata: dict | None = None,
                 monthly_counts: np.ndarray | None = None):
        monthly = np.asarray(monthly_means, dtype=np.float32)
        scales = np.asarray(stds, dtype=np.float32)
        if monthly.ndim != 3 or monthly.shape[0] != 12 or monthly.shape[2] != 6:
            raise ValueError("Monthly means must have shape [12, n_stations, 6].")
        if scales.shape != (6,) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Scales must have shape [6] with finite positive values.")
        if not np.isfinite(monthly).all():
            raise ValueError("Monthly climatological means must be finite.")
        self.monthly = monthly
        self.std = scales
        self.metadata = metadata or {}
        self.n_stations = monthly.shape[1]
        self.monthly_counts = monthly_counts
        if self.metadata.get("schema") == self.SCHEMA:
            if (monthly_counts is None or monthly_counts.shape != monthly.shape
                    or monthly_counts.dtype.kind not in "iu" or np.any(monthly_counts < 0)
                    or monthly_counts.sum(axis=(0, 1)).tolist() != self.metadata.get("train_counts")
                    or self.metadata.get("scale_method") != self.SCALE_METHOD
                    or self.metadata.get("units") != list(UNITS)
                    or self.metadata.get("variable_names") != list(NATIVE_VARIABLES)
                    or self.metadata.get("n_stations") != self.n_stations
                    or self.metadata.get("anomaly_stds") != scales.tolist()):
                raise ValueError("Inconsistent station anomaly normalization or support.")

    def sample(self, station_indices: np.ndarray | list[int] | slice, when: datetime | str) -> np.ndarray:
        return self.monthly[utc(when).month - 1, station_indices]

    def for_window(self, timestamps: list[datetime | str]) -> np.ndarray:
        """Return climatology array of shape [len(timestamps), n_stations, 6]."""
        return self.monthly[[utc(when).month - 1 for when in timestamps]]

    @classmethod
    def fit(cls, values: np.ndarray, mask: np.ndarray, timestamps: list[datetime],
            train_mask: np.ndarray) -> StationClimatology:
        """Fit each observed train hour once, without reading masked or held-out values into statistics."""
        if values.shape != mask.shape or values.ndim != 3 or values.shape[2] != 6:
            raise ValueError("Values and mask must have shape [hours, stations, 6].")
        if (mask.dtype != bool or train_mask.dtype != bool or train_mask.shape != (len(values),)
                or len(timestamps) != len(values) or not train_mask.any()):
            raise ValueError("Expected aligned timestamps, boolean support and nonempty train selection.")
        selected = np.flatnonzero(train_mask)
        times = [utc(timestamps[i]) for i in selected]
        if any(left >= right for left, right in zip(times, times[1:])):
            raise ValueError("Train hours must be strictly increasing and unique.")
        months = np.array([ts.month - 1 for ts in times])
        shape = (12, *values.shape[1:])
        counts = np.zeros(shape, dtype=np.int64)
        monthly = np.zeros(shape, dtype=np.float64)
        within_ss = np.zeros(6, dtype=np.float64)
        for month in range(12):
            indices = selected[months == month]
            if not len(indices):
                continue
            valid = mask[indices]
            block = np.where(valid, values[indices], 0.).astype(np.float64)
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite observed station measurement in train.")
            n = counts[month] = valid.sum(axis=0)
            # Center before summing. Constant groups must contribute exactly zero
            # even for high absolute pressure or a poorly representable decimal.
            reference = np.take_along_axis(block, valid.argmax(axis=0, keepdims=True), axis=0)[0]
            np.subtract(block, reference, where=valid, out=block)
            delta = np.divide(block.sum(axis=0), n, out=np.zeros_like(reference), where=n > 0)
            monthly[month] = reference + delta
            np.subtract(block, delta, where=valid, out=block)
            within_ss += np.square(block, out=block).sum(axis=(0, 1))

        station_counts = counts.sum(axis=0)
        total = station_counts.sum(axis=0)
        if np.any(total == 0) or np.any(within_ss <= 0):
            raise ValueError("Absent observations or zero train anomaly variance in a station variable.")
        scales = np.sqrt(within_ss / total).astype(np.float32)
        station_sums = (monthly * counts).sum(axis=0)
        global_mean = station_sums.sum(axis=0) / total
        # Retain raw dispersion for auditing only. No between-station or seasonal
        # variance is included in the scale used by the model.
        between_ss = (counts * np.square(monthly - global_mean)).sum(axis=(0, 1))
        raw_stds = np.sqrt((within_ss + between_ss) / total)
        # A fallback supplies an offset only. Counts remain zero, and missing
        # observations never enter either the normalization or the objective.
        station_mean = np.divide(station_sums, station_counts, where=station_counts > 0,
                                 out=np.broadcast_to(global_mean, station_counts.shape).copy())
        np.copyto(monthly, station_mean, where=counts == 0)
        meta = {
            "schema": cls.SCHEMA,
            "n_stations": values.shape[1],
            "variables": values.shape[2],
            "variable_names": list(NATIVE_VARIABLES),
            "units": list(UNITS),
            "scale_method": cls.SCALE_METHOD,
            "train_first_hour_utc": times[0].isoformat(),
            "train_last_hour_utc": times[-1].isoformat(),
            "train_hours": len(times),
            "train_counts": total.tolist(),
            "raw_stds": raw_stds.tolist(),
            "anomaly_stds": scales.tolist(),
            "fallback": "station_all_train_then_global_train_mean",
            "station_fallback_months": ((counts == 0) & (station_counts > 0)).sum(axis=(0, 1)).tolist(),
            "global_fallback_months": (12 * (station_counts == 0).sum(axis=0)).tolist(),
        }
        return cls(monthly, scales, meta, counts)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        support = {} if self.monthly_counts is None else {"monthly_counts": self.monthly_counts}
        np.savez_compressed(path, monthly=self.monthly, std=self.std,
                            metadata_json=json.dumps(self.metadata, allow_nan=False), **support)

    @classmethod
    def load(cls, path: str | Path) -> StationClimatology:
        """Read historical artifacts unchanged for audits. New training checks the schema."""
        with np.load(path, allow_pickle=False) as data:
            return cls(data["monthly"], data["std"], json.loads(str(data["metadata_json"])),
                       data.get("monthly_counts"))
