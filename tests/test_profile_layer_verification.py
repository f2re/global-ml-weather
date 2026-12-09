from datetime import datetime, timedelta, timezone
import gzip
import json
import math

import pytest

from global_weather.pipeline.io import sha256
from global_weather.profile_layer_verification import DENSITY, verify_pairs
from global_weather.profile_physics import EPSILON, RD
from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES

ISSUE = datetime(2025, 1, 15, tzinfo=timezone.utc)


def pair(variable, pressure, predicted, observed, *, hours=24, lon=40, provider="test",
         climatology=None, profile="launch", issue=ISSUE):
    return {
        "issue_time": issue.isoformat(),
        "observed_at": (issue + timedelta(hours=hours)).isoformat(),
        "kind": "profile",
        "observation_id": f"{profile}/{variable}/{pressure}/{lon}/{hours}",
        "provider": provider,
        "profile_id": profile,
        "latitude": 10.0,
        "longitude": lon,
        "pressure_pa": pressure,
        "variable": variable,
        "units": PROFILE_UNITS[PROFILE_VARIABLES.index(variable)],
        "predicted": predicted,
        "observed": observed,
        "climatology": climatology,
    }


def archive(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return path


def metrics(report, variable, pressure=925, lead=24):
    return next(row for row in report["profile_metrics"]
                if (row["lead_hours"], row["pressure_hpa"], row["variable"]) == (lead, pressure, variable))


def test_collocated_temperature_humidity_density_and_layer_equations(tmp_path):
    p0, p1 = 92500, 85000
    dlnp = math.log(p0 / p1)
    coefficient = 1 / EPSILON - 1
    expected_thickness = RD * 0.5 * (280 * (1 + coefficient * 0.01) + 270 * (1 + coefficient * 0.002)) * dlnp
    source = archive(tmp_path / "example.pairs.jsonl.gz", [
        pair("temperature", p0, 282, 280, climatology=279),
        pair("specific_humidity", p0, .01, .01, climatology=.008),
        pair("u", p0, 1, 0), pair("v", p0, 0, -1),
        pair("geopotential", p0, 803, 800),
        pair("temperature", p1, 272, 270),
        pair("specific_humidity", p1, .002, .002),
        pair("u", p1, 3, 3), pair("v", p1, 2, 2),
        pair("geopotential", p1, 810 + expected_thickness, 800 + expected_thickness),
        # A valid scalar is also retained at a time not aligned to an output frame.
        pair("temperature", p0, 279, 278, hours=24.25),
    ])
    report = verify_pairs([source])
    assert report["inputs"][0]["sha256"] == sha256(source)
    assert report["scientific_acceptance"] is False
    assert report["counts"]["hydrostatic_residual_layers"] == 1
    assert len(report["profile_metrics"]) == 24 * 37 * 6
    rho = metrics(report, DENSITY)
    difference = p0 / (RD * (1 + coefficient * .01)) * (1 / 282 - 1 / 280)
    assert rho["model"]["count"] == 1
    assert rho["model"]["bias"] == pytest.approx(difference)
    assert rho["paired_controls"]["climatology"]["control"]["count"] == 1
    assert metrics(report, "temperature", lead=27)["model"]["count"] == 1
    assert metrics(report, DENSITY, lead=27)["model"]["count"] == 0
    rows = {row["variable"]: row["model"] for row in report["layer_metrics"]}
    assert rows["geopotential_thickness"]["bias"] == pytest.approx(7.0)
    assert rows["u_shear_per_neg_log_pressure"]["bias"] == pytest.approx(-1 / dlnp)
    assert rows["v_shear_per_neg_log_pressure"]["bias"] == pytest.approx(-1 / dlnp)
    expected_residual = 7 - RD * 2 * (1 + coefficient * .006) * dlnp
    assert rows["hydrostatic_residual"]["bias"] == pytest.approx(expected_residual)


def test_no_derived_pairs_across_locations_providers_or_pressure(tmp_path):
    data = [
        pair("temperature", 92500, 282, 280),
        pair("specific_humidity", 92500, .01, .01, lon=41),
        pair("specific_humidity", 92500, .01, .01, provider="different"),
        pair("specific_humidity", 92499, .01, .01),
        pair("u", 92500, 1, 0), pair("u", 85000, 3, 3, lon=41),
    ]
    report = verify_pairs([archive(tmp_path / "example.pairs.jsonl.gz", data)])
    assert metrics(report, "temperature")["model"]["count"] == 1
    assert metrics(report, "specific_humidity")["model"]["count"] == 3
    assert metrics(report, DENSITY)["model"]["count"] == 0
    assert not report["layer_metrics"]


def test_ambiguous_pair_omits_derivation_without_dropping_scalars(tmp_path):
    t1 = pair("temperature", 92500, 281, 280)
    t2 = dict(t1, observation_id="another-instrument", observed=279)
    q = pair("specific_humidity", 92500, .01, .01)
    report = verify_pairs([archive(tmp_path / "example.pairs.jsonl.gz", [t1, t2, q])])
    assert report["counts"]["ambiguous_collocations"] == 1
    assert metrics(report, "temperature")["model"]["count"] == 2
    assert metrics(report, DENSITY)["model"] == dict(count=0, mae=None, rmse=None, bias=None)


@pytest.mark.parametrize(("fields", "message"), [
    ({"units": "hPa"}, "inconsistent physical unit"),
    ({"observed_at": ISSUE.isoformat()}, "open-left"),
    ({"observed_at": "2025-01-16T00:00:00+03:00"}, "in UTC"),
    ({"pressure_pa": 92.5}, "pressure domain"),
    ({"predicted": True}, "nonnumeric"),
    ({"profile_id": ""}, "identity"),
])
def test_reject_malformed_accepted_pair(tmp_path, fields, message):
    row = pair("temperature", 92500, 281, 280)
    with pytest.raises(ValueError, match=message):
        verify_pairs([archive(tmp_path / "example.pairs.jsonl.gz", [dict(row, **fields)])])


def test_reject_unordered_profile_groups_duplicate_issues_and_observations(tmp_path):
    first = pair("temperature", 92500, 281, 280)
    last = pair("temperature", 92500, 282, 280, hours=25)
    with pytest.raises(ValueError, match="not ordered"):
        verify_pairs([archive(tmp_path / "unordered.pairs.jsonl.gz", [last, first])])
    with pytest.raises(ValueError, match="Duplicate observation"):
        verify_pairs([archive(tmp_path / "repeated.pairs.jsonl.gz", [first, first])])
    path = archive(tmp_path / "once.pairs.jsonl.gz", [first])
    with pytest.raises(ValueError, match="Issue already supplied"):
        verify_pairs([path, path])


def test_excludes_unstable_shear_at_nearly_equal_pressures(tmp_path):
    rows = [pair("u", 70_000., 10., 11.), pair("u", 69_999.9, 8., 12.)]
    report = verify_pairs([archive(tmp_path / "shear.pairs.jsonl.gz", rows)])
    assert metrics(report, "u", pressure=700)["model"]["count"] == 2
    assert report["counts"]["pressure_spans_outside_layer_bounds"] == 1
    assert not report["layer_metrics"]
