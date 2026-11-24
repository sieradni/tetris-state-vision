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

    def test_the_next_object_branches_on_the_rule_and_the_ceiling(self):
        bar = 0.862637
        self.assertIn("learned-lattice baseline",
                      agg.next_object(True, "stage-over-learned", 0.90, bar)["object"])
        self.assertIn("occupancy head",
                      agg.next_object(False, "learned-over-stage", 0.90, bar)["object"])
        self.assertIn("lattice-regression",
                      agg.next_object(False, "stage-over-learned", 0.90, bar)["object"])
        # A ceiling below the bar says the head, not the lattice, is the binding term.
        self.assertIn("occupancy head",
                      agg.next_object(False, "stage-over-learned", 0.79, bar)["object"])


class CommittedResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.body = json.loads((ROOT/"docs"/"evidence"/"exp045-canonicalizer"/"result.json")
                              .read_text(encoding="utf-8"))

    def test_the_pair_is_the_two_committed_reads(self):
        paired = self.body["paired"]
        self.assertAlmostEqual(paired["control_f1"], 0.756720, places=6)
        self.assertAlmostEqual(paired["lever_f1"], 0.675567, places=6)
        self.assertAlmostEqual(paired["delta_f1"], -0.081153, places=6)
        self.assertEqual(paired["boards"], 15)
        self.assertEqual(paired["boards_with_positive_delta"], 1)
        self.assertEqual(paired["unpaired"], [])
        self.assertTrue(paired["stage_reproduced"])
        self.assertTrue(paired["stage_per_board_matches_live"])

    def test_the_rule_refuses_the_learned_lattice_and_the_stage_keeps_rank(self):
        decision = self.body["decision"]
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["verdict"], "refused")
        self.assertEqual(decision["preference"], "stage-over-learned")
        self.assertAlmostEqual(self.body["paired"]["delta_vs_replacement"], -0.187070, places=6)

    def test_the_oracle_clause_is_recorded_as_missed(self):
        outcome = self.body["card_outcome"]
        self.assertFalse(outcome["prediction_held"])
        self.assertTrue(any("oracle" in clause for clause in outcome["missed_clauses"]))
        self.assertAlmostEqual(self.body["oracle"]["f1"], 0.797222, places=6)

    def test_the_next_object_follows_the_measured_ceiling(self):
        self.assertIn("occupancy head", self.body["next_object"]["object"])


if __name__ == "__main__":
    unittest.main()
