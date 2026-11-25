"""EXP-046's aggregate: pairing, prediction and the pre-declared next-object branch."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp046_aggregate as agg  # noqa: E402


class PairTests(unittest.TestCase):
    def test_boards_pair_by_case_and_deltas_are_signed(self):
        control = [{"case": "a", "client": "c1", "f1": 0.80, "exact": False},
                   {"case": "b", "client": "c2", "f1": 0.60, "exact": False}]
        lever = [{"case": "a", "client": "c1", "f1": 0.82, "exact": False},
                 {"case": "b", "client": "c2", "f1": 0.65, "exact": True}]
        boards, unpaired = agg.pair(control, lever)
        self.assertEqual(unpaired, [])
        self.assertAlmostEqual(boards["a"]["delta"], 0.02, places=6)
        self.assertTrue(boards["b"]["lever_exact"])

    def test_a_missing_board_is_reported_not_silently_dropped(self):
        boards, unpaired = agg.pair([{"case": "a", "client": "c1", "f1": 0.8, "exact": False}], [])
        self.assertEqual(unpaired, ["a"])
        self.assertIsNone(boards["a"]["delta"])


class PredictionTests(unittest.TestCase):
    def test_a_missed_clause_is_named(self):
        held = agg.prediction_outcome(0.79, 0.033, 9, "head-over-control", "refused")
        self.assertTrue(held["prediction_held"])
        missed = agg.prediction_outcome(0.85, 0.093, 12, "head-over-control", "refused")
        self.assertFalse(missed["prediction_held"])
        self.assertTrue(any("head" in clause for clause in missed["missed_clauses"]))


class NextObjectTests(unittest.TestCase):
    def test_the_branch_is_declared_not_chosen_after_the_numbers(self):
        bar = agg.DECLARED["replacement_bar"]
        replaced = agg.next_object({"verdict": "replaced"}, 0.11, 0.05)
        self.assertIn("release-gate arithmetic", replaced["object"])
        above = agg.next_object({"verdict": "refused"}, 0.03, 0.10)
        self.assertIn("spatial occupancy head", above["object"])
        below = agg.next_object({"verdict": "refused"}, -0.03, 0.12)
        self.assertIn("wall protocol", below["object"])
        self.assertLess(0.79, bar)


class CommittedResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.body = json.loads((ROOT/"docs"/"evidence"/"exp046-occupancy-head"/"result.json")
                              .read_text(encoding="utf-8"))

    def test_the_pair_is_the_two_committed_reads(self):
        paired = self.body["paired"]
        self.assertAlmostEqual(paired["control_f1"], 0.756720, places=6)
        self.assertAlmostEqual(paired["lever_f1"], 0.667463, places=6)
        self.assertAlmostEqual(paired["delta_f1"], -0.089257, places=6)
        self.assertEqual(paired["boards"], 15)
        self.assertEqual(paired["boards_with_positive_delta"], 2)
        self.assertEqual(paired["unpaired"], [])
        self.assertTrue(paired["paired_initialization"]["passed"])
        self.assertEqual(paired["paired_initialization"]["differing"], [])

    def test_the_rule_refuses_the_hidden_head_and_the_linear_head_keeps_rank(self):
        decision = self.body["decision"]
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["verdict"], "refused")
        self.assertEqual(decision["preference"], "control-over-head")
        self.assertTrue(self.body["decision"]["gates_green"])
        self.assertAlmostEqual(self.body["paired"]["delta_f1"],
                               self.body["paired"]["lever_f1"]-self.body["paired"]["control_f1"],
                               places=6)

    def test_the_prediction_is_recorded_as_missed_on_four_clauses(self):
        outcome = self.body["card_outcome"]
        self.assertFalse(outcome["prediction_held"])
        missed = " ".join(outcome["missed_clauses"])
        for phrase in ("head 0.667463", "delta -0.089257", "positive boards", "preference"):
            self.assertIn(phrase, missed)

    def test_the_hidden_head_is_worse_at_every_lattice(self):
        self.assertAlmostEqual(self.body["oracle"]["f1"], 0.683636, places=6)
        self.assertLess(self.body["oracle"]["f1"], 0.756720)
        self.assertAlmostEqual(self.body["arithmetic"]["stage"]["per_cell_error"], 0.185667,
                               places=6)

    def test_the_next_object_is_the_declared_wall_branch(self):
        self.assertIn("wall protocol", self.body["next_object"]["object"])


if __name__ == "__main__":
    unittest.main()
