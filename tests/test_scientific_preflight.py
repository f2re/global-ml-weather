"""Exercise the preregistration gate without model inference or weather data."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import project_standard
import scientific_preflight

MANDATE = "GLOBAL-WEATHER-STD-1@1.0.0"
DRAFT = ROOT / "experiments/coupled-blind-72h-20261207.json"


def complete_passport():
    passport = json.loads(DRAFT.read_text(encoding="utf-8"))
    passport.update(
        git_sha="a" * 40,
        seed=0,
        data_sources=["synthetic-fixture"],
        test_issue_periods=[["2026-10-04T06:00:00Z", "2026-10-04T09:00:00Z"]],
        approval={"principal": "synthetic-fixture", "authorized": True},
    )
    passport["splits"].update(
        train=[["2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]],
        validation=[["2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"]],
        guard=[["2026-10-01T00:00:00Z", "2026-10-02T00:00:00Z"]],
        test=[["2026-10-02T00:00:00Z", "2026-10-09T00:00:01Z"]],
    )
    passport["resources"].update(gpu_count=1, vram_gib=24, gpu_hours_limit=1, wall_seconds_limit=3600)
    passport["thresholds"].update(
        cycle_latency_seconds=3600, availability=0.9, minimum_issuance_coverage=0.8,
        minimum_episodes=1, skill_climatology=0.1, skill_persistence=0.1,
        skill_joint_physical=0.05, skill_without_bridge=0.01,
        extreme_event_metrics=["synthetic extreme-event criterion"],
    )
    passport["scoring_support"]["arrival_time_basis"] = "historical_receipts"
    for field in scientific_preflight.DIGEST_FIELDS:
        parent, _, key = field.rpartition(".")
        target = scientific_preflight._get(passport, parent) if parent else passport
        target[key] = "b" * 64
    return passport


class ScientificPreflightTests(unittest.TestCase):
    def check(self, passport):
        return scientific_preflight.check(passport, mandate_revision=MANDATE)

    def test_complete_passport_only_reaches_independent_review(self):
        passport = complete_passport()
        self.assertEqual(self.check(passport), [])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "passport.json"
            path.write_text(json.dumps(passport), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(project_standard.main(["check-acceptance", str(path)]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "ready_for_independent_review")
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["scientific_acceptance"])

    def test_draft_returns_blocked(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(project_standard.main(["check-acceptance", str(DRAFT)]), 2)
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_sha256: expected SHA256", result["blockers"])

    def test_rejects_seen_period_and_validation_leakage(self):
        passport = complete_passport()
        passport["splits"]["test"][0][0] = "2025-12-31T21:00:00Z"
        errors = self.check(passport)
        self.assertIn("splits.validation overlaps splits.test", errors)
        self.assertIn("splits.test overlaps splits.previously_seen", errors)

    def test_half_open_support_must_include_first_input_and_last_target(self):
        for index, boundary in enumerate(("2026-10-02T00:00:01Z", "2026-10-09T00:00:00Z")):
            with self.subTest(boundary=boundary):
                passport = complete_passport()
                passport["splits"]["test"][0][index] = boundary
                self.assertTrue(any("exceeds test support" in item for item in self.check(passport)))

    def test_rejects_duplicate_issuance_and_malformed_claims(self):
        passport = complete_passport()
        passport["test_issue_periods"] *= 2
        passport["splits"]["train"][0][0] = "2023-01-01T00:00:00+03:00"
        passport["thresholds"]["availability"] = True
        passport["thresholds"]["skill_climatology"] = float("nan")
        passport["scientific_acceptance"] = True
        errors = self.check(passport)
        for expected in ("test_issue_periods:", "splits.train[0]:", "thresholds.availability:",
                         "thresholds.skill_climatology:", "scientific_acceptance:"):
            self.assertTrue(any(item.startswith(expected) for item in errors), errors)

    def test_rejects_late_training_duplicate_test_and_inconsistent_thresholds(self):
        passport = complete_passport()
        passport["splits"]["train"] = [["2026-11-01T00:00:00Z", "2026-11-02T00:00:00Z"]]
        passport["splits"]["test"] *= 2
        passport["thresholds"].update(
            minimum_episodes=2, cycle_latency_seconds=14_400, skill_without_bridge=-0.1,
        )
        errors = self.check(passport)
        for expected in ("splits.train must end", "splits.test: intervals overlap",
                         "thresholds.minimum_episodes", "thresholds.cycle_latency_seconds",
                         "thresholds.skill_without_bridge"):
            self.assertTrue(any(item.startswith(expected) for item in errors), errors)

    def test_explicitly_empty_exclusions_and_required_provenance_policies(self):
        passport = complete_passport()
        passport["splits"].update(guard=[], previously_seen=[])
        self.assertEqual(self.check(passport), [])
        del passport["scoring_support"]["paired_metrics"]
        del passport["stop_conditions"]
        self.assertEqual(self.check(passport), [
            "scoring_support.paired_metrics: required",
            "stop_conditions: specify a nonempty list",
        ])
