"""No-network, no-LLM structural and evidence workflow regression tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import science_team as team


class TestScienceTeam(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.trial = self.root / "trial"

    def test_contract_roles_and_cases(self):
        spec, _, _ = team.load()
        self.assertEqual(len(spec["roles"]), 9)
        self.assertEqual(len(spec["evaluations"]), 14)
        self.assertEqual(spec["architecture"]["model_verification"], "unverified")

    def test_prepare_no_rubric_and_missing_evidence(self):
        team.prepare("E01", self.trial)
        spec, _, _ = team.load()
        case = next(x for x in spec["evaluations"] if x["id"] == "E01")
        for v in team.VARIANTS:
            prompt = (self.trial / (v + ".txt")).read_text()
            self.assertIn(case["input"], prompt)
            self.assertTrue(all(x not in prompt for x in case["rubric"]))
        self.assertEqual(team.status(self.trial)["state"], "unverified")

    def test_unknown_case_and_duplicate_prepare(self):
        with self.assertRaises(ValueError):
            team.prepare("NOPE", self.trial)
        team.prepare("E01", self.trial)
        with self.assertRaises(FileExistsError):
            team.prepare("E01", self.trial)

    def test_stale_prompt_rejected(self):
        team.prepare("E01", self.trial)
        (self.trial / "team.txt").write_text("modified")
        with self.assertRaises(ValueError):
            team.status(self.trial)

    def test_record_review_and_tamper(self):
        team.prepare("E01", self.trial)
        response = self.root / "mock.txt"
        response.write_text("Synthetic fixture, not an LLM response.")
        team.record(self.trial, "team", response, "test-team", "mock")
        with self.assertRaises(ValueError):
            team.record(self.trial, "team", response, "other", "mock")
        with self.assertRaises(ValueError):
            team.record(self.trial, "baseline", response, "test-team", "mock")
        team.record(self.trial, "baseline", response, "test-baseline", "mock")
        rubric = [{"status": "unverified", "evidence": "synthetic fixture only"}] * 3
        path = self.root / "review-input.json"
        path.write_text(json.dumps({"reviewer_id": "test-team", "team": rubric, "baseline": rubric}))
        with self.assertRaises(ValueError):
            team.review(self.trial, path)
        path.write_text(json.dumps({"reviewer_id": "test-reviewer", "team": rubric, "baseline": rubric}))
        team.review(self.trial, path)
        result = team.status(self.trial)
        self.assertEqual(result["state"], "review_recorded")
        self.assertFalse(result["runtime_verified"])
        self.assertEqual(result["reported_scores"]["team"]["unverified"], 3)
        (self.trial / "team-raw.txt").write_text("modified")
        with self.assertRaises(ValueError):
            team.status(self.trial)


if __name__ == "__main__":
    unittest.main()
