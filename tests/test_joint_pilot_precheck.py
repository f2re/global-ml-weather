"""Check the metadata-only joint development pilot inventory."""
from datetime import timedelta
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.joint_observation_data import HOUR, SCHEMA, common_windows
from global_weather.observation_data import NATIVE_VARIABLES, campaign_bounds
from global_weather.observations import utc
from global_weather.profile_training import VARIABLES


def _write_json(path, body):
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "experiments" / "coupled-blind-72h-20261207"
    spec = importlib.util.spec_from_file_location("precheck_pilot_issues", folder / "precheck-pilot-issues.py")
    precheck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(precheck)

    surface = tmp_path / "surface"
    profile = tmp_path / "profile"
    joint = tmp_path / "joint"
    for path in (surface, profile, joint):
        path.mkdir()
    start, train_end, validation_end, end, hours = campaign_bounds(precheck.CAMPAIGN)
    boundaries = {"train": (start, train_end), "validation": (train_end, validation_end),
                  "test": (validation_end, end)}
    stride = 30 * 24
    samples = common_windows(72, stride, boundaries=boundaries, archive_start=start)
    lead_hours = list(range(3, 73, 3))
    _write_json(joint / "dataset.json", {
        "schema": SCHEMA, "data_kind": "real", "input_hours": 12, "horizon_hours": 72,
        "issue_stride_hours": stride, "lead_hours": lead_hours, "samples": samples,
        "surface_root": str(surface), "profile_root": str(profile),
        "boundaries": {split: [a.isoformat(), b.isoformat()] for split, (a, b) in boundaries.items()},
    })
    _write_json(surface / "dataset.json", {
        "campaign": precheck.CAMPAIGN, "variables": list(NATIVE_VARIABLES),
        "stations": [{"id": "synthetic-fixture"}], "hourly_sha256": "1" * 64,
    })
    profile_identity = {"database_sha256": "2" * 64, "source_sha256": "3" * 64, "admission_sha256": "4" * 64}
    _write_json(profile / "dataset.json", {"campaign": precheck.CAMPAIGN, **profile_identity})
    profile_identity["dataset_manifest_sha256"] = sha256((profile / "dataset.json").read_bytes()).hexdigest()

    class Norms:
        payload = {"source_identity": profile_identity}

        @staticmethod
        def at(variable, pressure):
            return 0.0, 1.0, 100 <= pressure <= 100000

    monkeypatch.setattr(precheck, "load_normalization", lambda body: Norms())
    norm = tmp_path / "norm.json"
    config = tmp_path / "config.json"
    _write_json(norm, {"software_fixture": True})
    _write_json(config, {
        "mesh_level": 8, "hidden": 4, "max_train_issues": 2, "max_validation_issues": 1, "max_test_issues": 2,
        "rollout_hours": 72, "edge_chunk_size": 32768, "experiment_role": "mesh8_research_training",
        "physical_policy": {"architecture": "hydrostatic_flow", "humidity_qc": True,
                            "humidity_min_pressure_pa": 30000.0, "memory_budget_mib": 22528},
    })
    eligible = {
        split: [utc(row["issue"]) for row in samples if row["split"] == split][:count]
        for split, count in (("train", 3), ("validation", 2))
    }
    mask = np.zeros((hours, 1, len(NATIVE_VARIABLES)), dtype=bool)
    availability = np.zeros_like(mask, dtype=np.int64)
    with sqlite3.connect(profile / "observations.sqlite") as db:
        # Deliberately no measured value column or measured value in the JSON.
        db.execute("CREATE TABLE records (id TEXT PRIMARY KEY, observed TEXT, available TEXT, "
                   "split TEXT, variable INTEGER, record TEXT)")
        for split, issues in eligible.items():
            for issue in issues:
                hour = (issue - start) // HOUR
                mask[hour, 0, :] = True
                mask[hour + np.asarray(lead_hours), 0, :] = True
                for v in range(len(VARIABLES)):
                    for instant in (issue - timedelta(hours=1), issue + timedelta(hours=6)):
                        db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)", (
                            f"{instant}-{v}", instant.isoformat(), instant.isoformat(), split, v,
                            json.dumps({"pressure_pa": 50000.0}),
                        ))

    def save_masks():
        # Opening this key with allow_pickle=False raises, so the successful
        # precheck proves that only the two support arrays were opened.
        np.savez(surface / "hourly.npz", mask=mask, available_seconds=availability,
                 values=np.array(["unread synthetic sentinel"], dtype=object))

    save_masks()
    return SimpleNamespace(precheck=precheck, dataset=joint, norm=norm, config=config, eligible=eligible,
                           mask=mask, availability=availability, start=start, save_masks=save_masks)


def test_precheck_uses_default_selector_and_reports_segment_boundaries(pilot):
    report = pilot.precheck.inspect(pilot.dataset, pilot.norm, pilot.config)
    assert report["status"] == "structural_pass"
    assert report["selection"] == "default_joint_supported_issues"
    assert [utc(issue["utc"]) for issue in report["selected"]["train"]] == pilot.eligible["train"][::2]
    assert [utc(issue["utc"]) for issue in report["selected"]["validation"]] == pilot.eligible["validation"][:1]
    train = report["selected"]["train"][0]
    assert train["profile_possible_targets_per_6h_segment"][0] == [1] * 5
    assert not any(train["profile_possible_targets_per_6h_segment"][1])
    assert train["surface_targets_per_6h_segment"] == [[2] * 6] * 12


def test_precheck_reports_missing_surface_segment_and_late_causal_history(pilot, tmp_path):
    issue = pilot.eligible["train"][0]
    hour = (issue - pilot.start) // HOUR
    pilot.mask[[hour + 3, hour + 6]] = False
    pilot.availability[hour] = hour * 3600 + 1
    pilot.save_masks()

    output = tmp_path / "issues.json"
    assert pilot.precheck.main([
        "--dataset", str(pilot.dataset), "--norm", str(pilot.norm), "--config", str(pilot.config),
        "--output", str(output),
    ]) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "structural_risk"
    assert [risk["reason"] for risk in report["risks"]] == [
        "no_causal_surface_history", "empty_surface_training_segment",
    ]
    assert report["risks"][1]["end_leads_hours"] == [6]


def test_precheck_rejects_surface_support_beyond_development(pilot):
    _, _, validation_end, _, _ = campaign_bounds(pilot.precheck.CAMPAIGN)
    boundary = (validation_end - pilot.start) // HOUR
    pilot.mask[boundary, 0, 0] = True
    pilot.save_masks()
    assert pilot.precheck.inspect(pilot.dataset, pilot.norm, pilot.config)["status"] == "structural_pass"

    pilot.mask[boundary + 1, 0, 0] = True
    pilot.save_masks()
    with pytest.raises(ValueError, match="extends beyond development"):
        pilot.precheck.inspect(pilot.dataset, pilot.norm, pilot.config)


def test_precheck_preserves_rare_segment_under_limit_and_flags_starved_segment(pilot, tmp_path, monkeypatch):
    issue = pilot.eligible["train"][0]
    with sqlite3.connect(pilot.dataset.parent / "profile" / "observations.sqlite") as db:
        for i in range(120):
            db.execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)",
                (f"dense-extra-{i}", (issue + timedelta(hours=1)).isoformat(), issue.isoformat(),
                 "train", i % len(VARIABLES), json.dumps({"pressure_pa": 50000.0})),
            )
        db.execute(
            "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)",
            ("rare-seg3", (issue + timedelta(hours=20)).isoformat(), issue.isoformat(),
             "train", 0, json.dumps({"pressure_pa": 50000.0})),
        )
    cfg = json.loads(pilot.config.read_text(encoding="utf-8"))
    cfg["max_records_per_window"] = 30
    pilot.config.write_text(json.dumps(cfg), encoding="utf-8")

    report = pilot.precheck.inspect(pilot.dataset, pilot.norm, pilot.config)
    assert report["status"] == "structural_pass"
    train0 = report["selected"]["train"][0]
    assert train0["profile_raw_targets_per_6h_segment"][3] == 1
    assert train0["profile_metadata_targets_per_6h_segment"][3] == 1

    monkeypatch.setattr(pilot.precheck, "bounded_records", lambda rows, limit, **kw: rows[:limit])
    out = tmp_path / "starved.json"
    assert pilot.precheck.main([
        "--dataset", str(pilot.dataset), "--norm", str(pilot.norm), "--config", str(pilot.config),
        "--output", str(out),
    ]) == 2
    starved = json.loads(out.read_text(encoding="utf-8"))
    assert any(r["reason"] == "profile_segment_starved_by_limit" and 24 in r["end_leads_hours"]
               for r in starved["risks"])
