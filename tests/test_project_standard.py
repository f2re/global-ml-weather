"""Offline standard tests; no model inference or remote operations."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import project_standard as standard


class StandardTests(unittest.TestCase):
    def test_catalog_paths_and_roles(self):
        cat, models, skills, roles = standard.load()
        self.assertEqual(len(models), 15)
        self.assertEqual(len(skills), 10)
        self.assertEqual(len(roles), 9)
        self.assertEqual(cat["active"]["reference"], "joint-physical")
        self.assertEqual(cat["active"]["target_candidate"], "coupled")
        self.assertIsNone(cat["active"]["operational"])

    def test_coupled_research_plan(self):
        p = standard.plan("weather-architecture", "coupled", "research")
        self.assertFalse(p["execution_authorized"])
        self.assertFalse(p["scientific_acceptance"])
        self.assertEqual(p["status"], "plan_only")
        self.assertEqual(p["owner"], "model-engineer")
        self.assertEqual(len(p["roles"]), len(set(p["roles"])))

    def test_legacy_requires_reproduction_opt_in(self):
        with self.assertRaises(ValueError):
            standard.plan("weather-training", "unified", "research", allow_legacy=True)
        with self.assertRaises(ValueError):
            standard.plan("weather-training", "unified", "reproduce")
        p = standard.plan("weather-training", "unified", "reproduce", allow_legacy=True)
        self.assertEqual(p["lifecycle"], "historical")

    def test_satellite_and_operational_gate(self):
        for model in ("satellite-s1", "satellite-s2", "satellite-s3"):
            with self.assertRaises(ValueError):
                standard.plan("weather-assimilation", model, "research")
        self.assertEqual(standard.plan("weather-assimilation", "satellite-s3", "smoke")["status"],
                         "plan_only")
        with self.assertRaises(ValueError):
            standard.plan("weather-operations", "joint-physical", "operational")

    def test_aliases_keep_identical_bytes(self):
        cat, _, _, _ = standard.load()
        for alias in cat["historical_config_aliases"]:
            path = ROOT / alias["path"]
            target = ROOT / alias["target"]
            self.assertTrue(path.is_symlink())
            self.assertEqual(path.read_bytes(), target.read_bytes())

    def test_unknown_route_rejected(self):
        with self.assertRaises(ValueError):
            standard.plan("invented", "coupled", "research")


if __name__ == "__main__":
    unittest.main()
