"""Local fixtures for the GHCNh UTC development boundary."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


HELPER = (Path(__file__).resolve().parents[1] / "experiments" / "coupled-blind-72h-20261207"
          / "prepare-pilot-development.py")
SPEC = importlib.util.spec_from_file_location("prepare_pilot_development", HELPER)
PILOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PILOT)


class TestPilotDevelopmentBoundary(unittest.TestCase):
    def test_stage_rejects_2026_measurement_in_2025_file(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            psv = root / "GHCNh_USW00012345_2025.psv"
            receipt = psv.with_suffix(".psv.receipt.json")
            development = root / "stage"
            development.mkdir()
            psv.write_text("DATE|temperature\n2026-01-01T00:00:00Z|sentinel\n", encoding="utf-8")
            receipt.write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "UTC year differs"):
                PILOT.stage_pair((psv, receipt), development, 2025)

    def test_date_fields_compare_utc_year_after_offset_conversion(self):
        with TemporaryDirectory() as temporary:
            psv = Path(temporary) / "GHCNh_USW00012345_2025.psv"
            psv.write_text("DATE|temperature\n2026-01-01T00:30:00+01:00|sentinel\n", encoding="utf-8")
            self.assertEqual(PILOT.verify_psv_year(psv, 2025), 1)

            psv.write_text("DATE|temperature\n2025-12-31T23:30:00-01:00|sentinel\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "UTC year differs"):
                PILOT.verify_psv_year(psv, 2025)

    def test_legacy_time_columns_are_supported_and_invalid_time_fails(self):
        with TemporaryDirectory() as temporary:
            psv = Path(temporary) / "GHCNh_USW00012345_2024.psv"
            header = "Year|Month|Day|Hour|Minute|temperature\n"
            psv.write_text(header + "2024|12|31|23|59|sentinel\n", encoding="utf-8")
            self.assertEqual(PILOT.verify_psv_year(psv, 2024), 1)

            psv.write_text(header + "2024|12|31|24|0|sentinel\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid GHCNh observation time"):
                PILOT.verify_psv_year(psv, 2024)
