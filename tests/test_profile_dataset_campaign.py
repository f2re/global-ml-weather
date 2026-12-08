"""Exercise ProfileDataset campaign routing with synthetic metadata only."""
from datetime import timedelta
from hashlib import sha256
import json

import pytest

from global_weather.observation_data import campaign_bounds
from global_weather.profile_training import ProfileDataset, VARIABLES
from global_weather.vertical import PROFILE_UNITS


def _write_synthetic_archive(root, campaign):
    start, train_end, *_ = campaign_bounds(campaign or "legacy_2021_2022")
    manifest = {
        "schema": "measured-profile-pilot-1",
        "data_kind": "real",
        "software_fixture": True,
        "source_roles": {
            "input": "IGRA", "target": "IGRA", "normalization": "train IGRA", "static": None,
        },
        "norm_period": [start.isoformat(), train_end.isoformat()],
        "statistics": [
            {
                "variable": variable, "units": units, "count": 2, "mean": 1.0, "std": 1.0,
                "minimum_pressure_pa": 100.0, "maximum_pressure_pa": 100000.0,
            }
            for variable, units in zip(VARIABLES, PROFILE_UNITS)
        ],
    }
    if campaign is not None:
        manifest["campaign"] = campaign
    for name, reference_key, digest_key in (
        ("synthetic-source.jsonl", "source", "source_sha256"),
        ("synthetic-admission.json", "admission_manifest", "admission_sha256"),
        ("observations.sqlite", None, "database_sha256"),
    ):
        path = root / name
        blob = b"Synthetic fixture; no observation values\n"
        path.write_bytes(blob)
        manifest[digest_key] = sha256(blob).hexdigest()
        if reference_key:
            manifest[reference_key] = str(path)
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.mark.parametrize("campaign", [None, "extended_2023_2026"])
def test_campaign_controls_profile_issues_and_record_queries(tmp_path, monkeypatch, campaign):
    _write_synthetic_archive(tmp_path, campaign)
    dataset = ProfileDataset(tmp_path)
    start, train_end, val_end, end, _ = campaign_bounds(campaign or "legacy_2021_2022")
    calls = []

    def record_query(start, end, *, issue=None, split=None):
        calls.append((start, end, issue, split))
        return []

    monkeypatch.setattr(dataset, "records", record_query)
    for split, begin, stop in (
        ("train", start, train_end), ("validation", train_end, val_end), ("test", val_end, end)
    ):
        calls.clear()
        first, last = dataset.issues(split, 2)
        assert first == begin + timedelta(hours=54)
        assert last + timedelta(hours=114) < stop
        assert last + timedelta(hours=138) >= stop
        assert dataset.sample(first, 5) == ([], [])
        assert calls == [
            (first - timedelta(hours=12), first, first, split),
            (first, first + timedelta(hours=72), None, split),
        ]
        for issue in (first - timedelta(seconds=1), stop - timedelta(hours=114)):
            with pytest.raises(ValueError, match="split guard"):
                dataset.sample(issue, 5)
        assert len(calls) == 2


def test_extended_manifest_rejects_legacy_or_unknown_campaign_metadata(tmp_path):
    manifest = _write_synthetic_archive(tmp_path, "extended_2023_2026")
    path = tmp_path / "dataset.json"
    start, train_end, *_ = campaign_bounds()
    manifest["norm_period"] = [start.isoformat(), train_end.isoformat()]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="norm period"):
        ProfileDataset(tmp_path)

    manifest["campaign"] = "unknown"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown campaign"):
        ProfileDataset(tmp_path)


def test_extended_campaign_still_rechecks_source_hashes(tmp_path):
    _write_synthetic_archive(tmp_path, "extended_2023_2026")
    dataset = ProfileDataset(tmp_path)
    (tmp_path / "synthetic-source.jsonl").write_bytes(b"Changed synthetic fixture\n")
    with pytest.raises(ValueError, match="sources or prepared data changed"):
        dataset.verify()
