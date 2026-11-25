"""EXP-051's units: the reliability table, the trajectory read, and the three-band health rule."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp051_fit_health as health  # noqa: E402


class LossAndCalibrationTests(unittest.TestCase):
    def test_a_confident_and_correct_head_has_near_zero_loss(self):
        probabilities = np.array([[0.999, 0.001], [0.001, 0.999]])
        labels = np.array([[True, False], [False, True]])
        known = np.ones((2, 2), bool)
        self.assertLess(health.log_loss(probabilities, labels, known), 0.01)

    def test_a_wrong_and_confident_head_pays_for_it(self):
        probabilities = np.array([[0.001]])
        labels = np.array([[True]])
        self.assertGreater(health.log_loss(probabilities, labels, np.ones((1, 1), bool)), 5.0)

    def test_a_calibrated_head_reports_zero_error(self):
        # In each bin the predicted probability equals the observed rate by construction.
        probabilities = np.array([[0.2]*10+[0.8]*10]).reshape(1, -1)
        labels = np.array([[True]*2+[False]*8+[True]*8+[False]*2]).reshape(1, -1)
        table = health.calibration(probabilities, labels, np.ones_like(labels, bool), bins=10)
        self.assertLess(table["expected_calibration_error"], 0.01)
        self.assertEqual(sum(row["count"] for row in table["bins"]), 20)

    def test_the_bins_always_close_to_the_cell_count(self):
        rng = np.random.default_rng(3)
        probabilities = rng.random((20, 10))
        labels = probabilities > 0.5
        table = health.calibration(probabilities, labels, np.ones((20, 10), bool))
        self.assertEqual(sum(row["count"] for row in table["bins"]), 200)
        self.assertTrue(0.0 <= table["expected_calibration_error"] <= 1.0)


class TrajectoryTests(unittest.TestCase):
    def write(self, values, term="occupancy"):
        directory = tempfile.mkdtemp()
        path = Path(directory)/"curve.jsonl"
        path.write_text("\n".join(json.dumps({"step": index+1, "terms": {term: value}})
                                  for index, value in enumerate(values)) + "\n", encoding="utf-8")
        return directory

    def test_a_falling_term_is_reported_as_descending(self):
        run = self.write([10.0-9.0*index/99 for index in range(100)])
        block = health.trajectory(run)
        self.assertTrue(block["present"])
        self.assertTrue(block["descending"])
        self.assertEqual(block["points"], 100)
        self.assertEqual(set(block["deciles"]),
                         {"0%", "11%", "22%", "33%", "44%", "56%", "67%", "78%", "89%", "100%"})

    def test_a_flat_term_is_not_descending(self):
        block = health.trajectory(self.write([2.0]*100))
        self.assertFalse(block["descending"])
        self.assertAlmostEqual(block["trend_percent"], 0.0, places=6)

    def test_a_curve_without_the_term_is_refused_rather_than_guessed(self):
        block = health.trajectory(self.write([1.0, 2.0], term="semantic"))
        self.assertFalse(block["present"])


class DecisionTests(unittest.TestCase):
    def health(self, mix, heldout, trend, descending):
        return {"mix": {"per_cell_error": mix}, "heldout": {"per_cell_error": heldout},
                "trajectory": {"trend_percent": trend, "descending": descending},
                "heldout_calibration": {"expected_calibration_error": 0.02}}

    def test_a_still_descending_term_is_budget_limited(self):
        self.assertEqual(health.decide(self.health(0.05, 0.08, -12.0, True))["verdict"],
                         "budget-limited")

    def test_a_flat_term_and_a_poor_mix_is_fit_limited(self):
        self.assertEqual(health.decide(self.health(0.07, 0.08, -0.5, False))["verdict"],
                         "fit-limited")

    def test_a_flat_term_and_a_fitted_mix_is_corpus_limited(self):
        self.assertEqual(health.decide(self.health(0.02, 0.09, -0.5, False))["verdict"],
                         "corpus-limited")

    def test_the_held_out_error_is_stated_against_the_requirement(self):
        decision = health.decide(self.health(0.02, 0.0870657, -0.5, False))
        self.assertEqual(decision["ratio_to_requirement"], 100.0)
        self.assertEqual(decision["gap_ratio"], round(0.0870657/0.02, 6))

    def test_the_plan_declares_two_fits_and_one_hundred_two_reads(self):
        declared = health.plan()
        self.assertEqual(len(declared["checkpoints"]), 2)
        self.assertEqual(declared["declared_board_reads"], 102)
        self.assertEqual(declared["mix_cases"], 36)
        self.assertEqual(declared["requirement"], 0.000870657)


if __name__ == "__main__":
    unittest.main()
