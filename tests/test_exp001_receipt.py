"""Re-derive the committed EXP-001 receipt from its per-case evidence."""

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from exp001_corner_probe import (P95_TOLERANCE_CELLS, P1_SCORED, P1_TOTAL,
                                 summarize)  # noqa: E402

RECEIPT = ROOT / "docs/exp001-corner-probe.json"
MEAN_TOLERANCE_CELLS = 0.25


class Exp001ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_population_is_326_of_328_with_two_named_failures(self):
        population = self.data["population"]
        self.assertEqual(population["total_cases"], P1_TOTAL)
        self.assertEqual(population["scored_cases"], P1_SCORED)
        self.assertEqual(len(self.data["cases"]), P1_SCORED)
        self.assertEqual(len({case["sample_id"] for case in self.data["cases"]}), P1_SCORED)
        failures = self.data["coverage_failures"]
        self.assertEqual([failure["sample_id"] for failure in failures], [
            "development-30261065-v1-heldout_custom_same",
            "development-30261080-v1-heldout_custom_same",
        ])
        for failure in failures:
            self.assertEqual(failure["inside_count"], 3)
            self.assertAlmostEqual(failure["effective_cell_px"], 16.83558994197292)
        self.assertFalse({failure["sample_id"] for failure in failures} &
                         {case["sample_id"] for case in self.data["cases"]})

    def test_every_case_has_four_targets_and_two_prediction_rows(self):
        for case in self.data["cases"]:
            self.assertEqual(len(case["target_corners_px"]), 4)
            self.assertEqual(len(case["seeds"]), 2)
            self.assertEqual(set(case["seeds"]), {"20261026", "20261027"})
            for row in case["seeds"].values():
                self.assertEqual(len(row["predicted_corners_px"]), 4)
                self.assertEqual(len(row["corner_errors_cells"]), 4)
                self.assertTrue(all(math.isfinite(value) and value >= 0
                                    for value in row["corner_errors_cells"]))
            self.assertGreater(case["effective_cell_px"], 0)

    def test_per_seed_metrics_recompute_from_cases(self):
        for seed in self.data["seeds"]:
            errors = [case["seeds"][str(seed["seed"])]["corner_errors_cells"]
                      for case in self.data["cases"]]
            recomputed = summarize(errors)
            for key in ("corner_mean", "corner_p95", "corner_max",
                        "case_mean", "case_p95", "case_max"):
                self.assertTrue(math.isclose(seed["metrics"][key], recomputed[key],
                                             rel_tol=0, abs_tol=1e-8), (seed["seed"], key))
            self.assertEqual(recomputed["corner_count"], 1304)
            self.assertEqual(recomputed["case_count"], 326)

    def test_pooled_metrics_recompute_from_cases(self):
        errors = [case["seeds"][str(seed["seed"])]["corner_errors_cells"]
                  for case in self.data["cases"] for seed in self.data["seeds"]]
        recomputed = summarize(errors)
        for key in ("corner_mean", "corner_p95", "corner_max",
                    "case_mean", "case_p95", "case_max"):
            self.assertTrue(math.isclose(self.data["aggregate"][key], recomputed[key],
                                         rel_tol=0, abs_tol=1e-8), key)
        self.assertEqual(recomputed["corner_count"], 2608)
        self.assertEqual(recomputed["case_count"], 652)

    def test_verdict_is_fail_and_exp002_stays_blocked(self):
        verdict = self.data["verdict"]
        self.assertEqual(verdict["mechanism"], "direct quad regression (mechanism 1)")
        self.assertFalse(verdict["pass"])
        self.assertFalse(verdict["exp002_unblocked"])
        self.assertTrue(verdict["second_mechanism_required"])
        self.assertEqual(verdict["pass_by_seed"], [False, False])
        for seed in self.data["seeds"]:
            self.assertGreater(seed["metrics"]["corner_mean"], MEAN_TOLERANCE_CELLS)
            self.assertGreater(seed["metrics"]["corner_p95"], P95_TOLERANCE_CELLS)

    def test_references_keep_their_metric_boundaries(self):
        refs = self.data["references"]
        self.assertAlmostEqual(refs["fixed_read_true_lattice"]["value"], 0.974763)
        self.assertAlmostEqual(refs["fixed_read_predicted_lattice"]["value"], 0.037152)
        self.assertAlmostEqual(refs["learned_head_own_lattice"]["value"], 0.439024)
        self.assertAlmostEqual(refs["m55_hand_geometry"]["value"], 0.3293)
        self.assertIn("2/28", refs["m55_hand_geometry"]["population"])
        for reference in refs.values():
            self.assertFalse(reference["comparable_to_corner_error"])
            self.assertIn("source", reference)


if __name__ == "__main__":
    unittest.main()
