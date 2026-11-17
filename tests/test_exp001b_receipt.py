"""Re-derive the committed EXP-001b receipt from its committed per-case evidence.

The receipt is the experiment's evidence of record.  These tests recompute every
published summary from the per-case rows, check that the pre-registered reading
follows from those summaries, and pin the population to EXP-001's own 326 scored
cases so a refinement claim can never be read on a re-selected subset.
"""

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from exp001_corner_probe import P1_SCORED, P1_TOTAL, summarize  # noqa: E402
from exp001b_render_compare import (BAR_MEAN, BAR_P95, ITERATIONS,  # noqa: E402
                                    reading)

RECEIPT = ROOT / "docs/exp001b-render-compare.json"
EXP001 = ROOT / "docs/exp001-corner-probe.json"
SUMMARY_KEYS = ("corner_mean", "corner_p95", "corner_max",
                "case_mean", "case_p95", "case_max")


class Exp001bReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_population_is_exp001s_326_cases_with_two_named_failures(self):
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
        self.assertFalse({failure["sample_id"] for failure in failures} &
                         {case["sample_id"] for case in self.data["cases"]})
        # Identical cases, targets and scales to the mechanism-1 receipt.
        mechanism_1 = json.loads(EXP001.read_text(encoding="utf-8"))
        self.assertEqual([case["sample_id"] for case in self.data["cases"]],
                         [case["sample_id"] for case in mechanism_1["cases"]])
        for case, previous in zip(self.data["cases"], mechanism_1["cases"]):
            self.assertEqual(case["target_corners_px"], previous["target_corners_px"])
            self.assertEqual(case["effective_cell_px"], previous["effective_cell_px"])

    def test_every_case_carries_the_full_iteration_curve(self):
        for case in self.data["cases"]:
            self.assertEqual(len(case["target_corners_px"]), 4)
            self.assertEqual(len(case["seeds"]), 2)
            self.assertEqual(set(case["seeds"]), {"20261026", "20261027"})
            for row in case["seeds"].values():
                self.assertEqual(len(row["predicted_corners_px"]), ITERATIONS)
                self.assertEqual(len(row["corner_errors_cells"]), ITERATIONS)
                for predicted, errors in zip(row["predicted_corners_px"],
                                             row["corner_errors_cells"]):
                    self.assertEqual(len(predicted), 4)
                    self.assertEqual(len(errors), 4)
                    self.assertTrue(all(math.isfinite(value) and value >= 0
                                        for value in errors))

    def test_every_iteration_summary_recomputes_from_the_cases(self):
        for seed in self.data["seeds"]:
            for index in range(ITERATIONS):
                errors = [case["seeds"][str(seed["seed"])]["corner_errors_cells"][index]
                          for case in self.data["cases"]]
                recomputed = summarize(errors)
                self.assertEqual(recomputed["corner_count"], 1304)
                self.assertEqual(recomputed["case_count"], P1_SCORED)
                for key in SUMMARY_KEYS:
                    self.assertTrue(math.isclose(seed["by_iteration"][str(index)][key],
                                                 recomputed[key], rel_tol=0, abs_tol=1e-8),
                                    (seed["seed"], index, key))
            final, coarse = (seed["by_iteration"][str(ITERATIONS - 1)],
                             seed["by_iteration"]["0"])
            for key in SUMMARY_KEYS:
                self.assertTrue(math.isclose(seed["metrics"][key], final[key],
                                             rel_tol=0, abs_tol=1e-8))
                self.assertTrue(math.isclose(seed["metrics_coarse"][key], coarse[key],
                                             rel_tol=0, abs_tol=1e-8))

    def test_pooled_iteration_summaries_recompute_from_the_cases(self):
        for index in range(ITERATIONS):
            errors = [case["seeds"][str(seed["seed"])]["corner_errors_cells"][index]
                      for case in self.data["cases"] for seed in self.data["seeds"]]
            recomputed = summarize(errors)
            self.assertEqual(recomputed["corner_count"], 2608)
            for key in SUMMARY_KEYS:
                self.assertTrue(math.isclose(self.data["aggregate"][str(index)][key],
                                             recomputed[key], rel_tol=0, abs_tol=1e-8),
                                (index, key))

    def test_the_reading_follows_from_the_measured_metrics(self):
        for seed in self.data["seeds"]:
            expected = reading(seed["metrics"], seed["metrics_coarse"])
            self.assertEqual(seed["verdict"]["reading"], expected)
            self.assertEqual(seed["verdict"]["pass"], expected == "refine-passes")
            self.assertEqual(seed["verdict"]["exp002_unblocked"],
                             expected == "refine-passes")
            self.assertEqual(seed["verdict"]["candidate_b_retired"],
                             expected == "refine-fails")
            self.assertAlmostEqual(seed["verdict"]["mean_bar_cells"], BAR_MEAN)
            self.assertAlmostEqual(seed["verdict"]["p95_bar_cells"], BAR_P95)
        readings = [seed["verdict"]["reading"] for seed in self.data["seeds"]]
        aggregate = self.data["verdict"]
        self.assertEqual(aggregate["reading_by_seed"], readings)
        self.assertEqual(aggregate["pass_by_seed"],
                         [seed["verdict"]["pass"] for seed in self.data["seeds"]])
        if "refine-fails" in readings:
            expected = "refine-fails"
        elif "refine-moves-without-clearing" in readings:
            expected = "refine-moves-without-clearing"
        else:
            expected = "refine-passes"
        self.assertEqual(aggregate["reading"], expected)
        self.assertEqual(aggregate["pass"], expected == "refine-passes")

    def test_mechanism_one_baseline_stays_the_committed_exp001_numbers(self):
        baseline = self.data["mechanism_1_baseline"]
        reference = json.loads(EXP001.read_text(encoding="utf-8"))
        for seed in reference["seeds"]:
            published = baseline[str(seed["seed"])]
            for key in ("corner_mean", "corner_p95", "corner_max"):
                self.assertTrue(math.isclose(published[key], seed["metrics"][key],
                                             rel_tol=0, abs_tol=1e-9))
        reference_block = self.data["references"]["mechanism_1"]
        self.assertTrue(reference_block["comparable_to_corner_error"])
        self.assertEqual(reference_block["per_seed"], baseline)


if __name__ == "__main__":
    unittest.main()
