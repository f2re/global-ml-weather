from datetime import datetime, timedelta, timezone
import gzip
import json

import pytest

from global_weather.pipeline.io import sha256
from global_weather.profile_layer_verification import SCALAR_UNITS
from scripts.verify_frozen_profile_changes import score_changes


def test_exact_twelve_hour_changes_exclude_ambiguous_coordinates(tmp_path):
    source = tmp_path / "pairs.jsonl.gz"
    issue = datetime(2025, 8, 10, tzinfo=timezone.utc)
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        for hour, temperature in ((3, 280), (15, 284), (27, 280)):
            when = (issue + timedelta(hours=hour)).isoformat()
            fields = [("temperature", temperature, 280), ("specific_humidity", .002, .002),
                      ("u", 5, 7)]
            if hour == 15:
                fields.append(("u", 10, 7))
            for index, (variable, observed, predicted) in enumerate(fields):
                stream.write(json.dumps({
                    "kind": "profile", "issue_time": issue.isoformat(), "observed_at": when,
                    "profile_id": f"launch-{hour}", "provider": "test",
                    "observation_id": f"{hour}-{index}", "latitude": 51, "longitude": 28,
                    "pressure_pa": 85000, "variable": variable, "units": SCALAR_UNITS[variable],
                    "observed": observed, "predicted": predicted,
                }) + "\n")

    verified_issue, report = score_changes(source, sha256(source))
    assert verified_issue == issue.isoformat()
    assert "u" not in report["metrics"]
    assert report["metrics"]["temperature"] == {
        "count": 2, "observed_change_rms": 4., "predicted_change_rms": 0., "change_rmse": 4.,
    }
    density = report["metrics"]["density_proxy"]
    assert density["count"] == 2
    assert density["observed_change_rms"] > 0.
    assert density["predicted_change_rms"] == 0.
    with pytest.raises(ValueError, match="file changed"):
        score_changes(source, "0" * 64)


def test_support_fingerprint_uses_observations_and_coordinates(tmp_path):
    issue = datetime(2025, 8, 10, tzinfo=timezone.utc)
    fingerprints = {}
    for name, predicted, latitude in (("first", 280, 51), ("changed_forecast", 282, 51),
                                      ("changed_support", 280, 52)):
        source = tmp_path / f"{name}.jsonl.gz"
        with gzip.open(source, "wt", encoding="utf-8") as stream:
            for hour in (3, 15):
                stream.write(json.dumps({
                    "kind": "profile", "issue_time": issue.isoformat(),
                    "observed_at": (issue + timedelta(hours=hour)).isoformat(),
                    "profile_id": str(hour), "provider": "test", "observation_id": str(hour),
                    "latitude": latitude, "longitude": 28, "pressure_pa": 85000,
                    "variable": "temperature", "units": SCALAR_UNITS["temperature"],
                    "observed": 280, "predicted": predicted,
                }) + "\n")
        _, report = score_changes(source, sha256(source))
        assert report["metrics"]["temperature"]["count"] == 1
        fingerprints[name] = report["observational_support_sha256"]
    assert fingerprints["first"] == fingerprints["changed_forecast"]
    assert fingerprints["first"] != fingerprints["changed_support"]
