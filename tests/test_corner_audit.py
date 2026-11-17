"""The corner preflight must enumerate the real P1 clients and use board coordinates."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from corner_audit import _corners, audit_population  # noqa: E402

DEV_CLIENTS = ["heldout_custom_same", "heldout_handheld_1bit", "heldout_mobile_dark"]


class CornerAuditTests(unittest.TestCase):
    def test_corner_convention_uses_the_ten_by_twenty_lattice(self):
        lattice = SimpleNamespace(origin=(10.0, 20.0), u=(5.0, 0.0), v=(0.0, -3.0))
        self.assertEqual(_corners(lattice), [
            (10.0, 20.0), (60.0, 20.0), (10.0, -40.0), (60.0, -40.0)])

    def test_small_population_is_affine_and_excludes_review_clients(self):
        report = audit_population(groups=4)
        rows, summary = report["rows"], report["summary"]
        self.assertEqual(summary["cases"], len(rows))
        self.assertTrue(all(row["affine"] for row in rows))
        self.assertEqual(summary["held_out_clients"], DEV_CLIENTS)
        self.assertTrue(all(not row["client"].startswith("review_") for row in rows))
        self.assertEqual(summary["by_split"]["development"]["cases"], 12)
        self.assertEqual(summary["corner_occluder_unmeasured_cases"], 0)
        self.assertGreaterEqual(summary["all_four_corners_rate"], 0.95)
        self.assertIn(summary["verdict"],
                      {"corner-population-valid", "corner-population-subset"})
        for row in rows:
            self.assertEqual(len(row["corners_px"]), 4)
            self.assertEqual(len(row["inside"]), 4)

    def test_committed_summary_records_the_full_population(self):
        summary = json.loads((ROOT / "docs/corner-audit-v3.json").read_text())
        self.assertEqual(summary["status"], "corner-population-valid")
        self.assertEqual(summary["held_out_clients"], DEV_CLIENTS)
        self.assertEqual(summary["summary"]["cases"], 328)
        self.assertEqual(summary["summary"]["all_four_corners_in_frame"], 326)
        self.assertEqual(summary["summary"]["corner_occluder_overlap_cases"], 0)
        self.assertEqual(len(summary["not_all_in_frame"]), 2)
        self.assertTrue(all(row["client"] == "heldout_custom_same"
                            for row in summary["not_all_in_frame"]))


if __name__ == "__main__":
    unittest.main()
