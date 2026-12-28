import numpy as np
import pytest

from global_weather.pipeline.io import sha256
from scripts.audit_wind_station_pressure import scan_sources, train_stats


def test_station_pressure_separates_elevation_from_weather():
    values = np.array([[101000, 81000], [99000, 79000], [93000, np.nan]])
    means, counts, raw, anom = train_stats(values, np.isfinite(values), np.array([0, 0, 1]))
    assert means[0].tolist() == [100000, 80000]
    assert counts[1].tolist() == [1, 0] and np.isnan(means[1, 1])
    assert raw == pytest.approx(np.nanstd(values))
    assert anom == pytest.approx(np.sqrt(4e6 / 5))
    assert raw > 10 * anom


def test_psv_trailing_pressure_and_height_are_distinct(tmp_path):
    path = tmp_path / "GHCNh_ABCDE123456_2026.psv"
    p = "station_level_pressure"
    path.write_text(
        f"STATION|DATE|ELEVATION|{p}|{p}_Quality_Code|{p}_Source_Code|{p}_Measurement_Code|{p}_Report_Type\n"
        + "".join(f"ABCDE123456|2026-05-14T{clock}:00|120.0|{pressure}|{qc}|220||FM12\n"
                  for clock, pressure, qc in [("02:00", 914, 1), ("02:15", 920, 1), ("02:40", 930, 2),
                                              ("03:00", 922, 1), ("03:15", 924, 1)]))
    key = "2026-05-14T03"
    levels, rows, _, _, _ = scan_sources({"id": "ABCDE123456"}, {2026: (tmp_path, {path.name: sha256(path)})},
                                        {"2026-05-14T02": False, key: True})
    assert levels == [120.]
    assert dict(rows) == {key: [92000, 92200]}
