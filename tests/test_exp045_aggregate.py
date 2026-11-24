"""EXP-045's aggregate: the pairing and prediction logic, tested on fixtures before the read."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp045_aggregate as agg  # noqa: E402


class PairTests(unittest.TestCase):
    def test_boards_pair_by_case_and_deltas_are_signed(self):
        control = [{"case": "a", "client": "c1", "f1": 0.80, "exact": False},
                   {"case": "b", "client": "c2", "f1": 0.60, "exact": False}]
        lever = [{"case": "a", "client": "c1", "f1": 0.70, "exact": False},
                 {"case": "b", "client": "c2", "f1": 0.65, "exact": True}]
        boards, unpaired = agg.pair(control, lever)
        self.assertEqual(unpaired, [])
        self.assertAlmostEqual(boards["a"]["delta"], -0.10, places=6)
        self.assertAlmostEqual(boards["b"]["delta"], 0.05, places=6)
        self.assertTrue(boards["b"]["lever_exact"])

    def test_a_missing_board_is_reported_not_silently_dropped(self):
        boards, unpaired = agg.pair([{"case": "a", "client": "c1", "f1": 0.8, "exact": False}], [])
        self.assertEqual(unpaired, ["a"])
        self.assertIsNone(boards["a"]["delta"])


class PredictionTests(unittest.TestCase):
    def test_a_missed_clause_is_named(self):
        outcome = agg.prediction_outcome(0.72, -0.03, 3, "stage-over-learned", 0.89, "refused")
        self.assertTrue(outcome["prediction_held"])
        missed = agg.prediction_outcome(0.80, -0.03, 9, "learned-over-stage", 0.89, "refused")
        self.assertFalse(missed["prediction_held"])
        self.assertTrue(any("lever" in clause for clause in missed["missed_clauses"]))
        self.assertTrue(any("preference" in clause for clause in missed["missed_clauses"]))

    def test_the_next_object_branches_on_the_rule(self):
        self.assertIn("learned-lattice baseline", agg.next_object(True, "stage-over-learned")["object"])
        self.assertIn("occupancy head", agg.next_object(False, "learned-over-stage")["object"])
        self.assertIn("lattice-regression", agg.next_object(False, "stage-over-learned")["object"])


if __name__ == "__main__":
    unittest.main()
