"""EXP-046's pre-registration and rule, pinned before the fit exists."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_head_read as head  # noqa: E402
import reader_trial_read as read  # noqa: E402
from tetris_vision.model import ModelConfig, architecture_name  # noqa: E402

DECLARED = read.TRIALS["EXP-046"]["head"]


def gates(**overrides):
    base = {name: {"passed": True} for name in
            ("corpus_valid", "run_complete", "population_identity", "label_integrity",
             "stage_sane", "source_identity", "paired_initialization")}
    for name, passed in overrides.items():
        base[name] = {"passed": passed}
    return base


class DeclarationTests(unittest.TestCase):
    def test_the_bars_are_the_programme_bars_and_not_renegotiable(self):
        self.assertEqual(DECLARED["replacement_bar"], 0.862637)
        self.assertEqual(DECLARED["claim_bar"], 0.867703)
        self.assertEqual(DECLARED["jump_floor"], 0.020)
        self.assertEqual(DECLARED["control_f1"], 0.756720)

    def test_the_expected_architecture_is_derived_from_the_declared_config(self):
        config = ModelConfig(dimension=DECLARED["trunk_dimension"], component_capacity=64,
                             head_hidden=DECLARED["head_hidden"])
        self.assertEqual(architecture_name(config), DECLARED["expected_architecture"])

    def test_the_sanity_gate_is_a_collapse_guard_between_measured_controls(self):
        # V-244: the genuine stage is 1.695097 cells; the wrong-convention control is 9.574522.
        self.assertGreater(DECLARED["sanity_ceiling_cells"], 1.695097)
        self.assertLess(DECLARED["sanity_ceiling_cells"], DECLARED["sanity_control_cells"])

    def test_the_prediction_is_registered_with_its_clauses(self):
        predicted = DECLARED["predicted"]
        self.assertEqual(predicted["verdict"], "refused")
        self.assertEqual(predicted["preference"], "head-over-control")
        self.assertLessEqual(predicted["range"][0], predicted["range"][1])
        self.assertLessEqual(predicted["delta"][0], predicted["delta"][1])


class DecisionTests(unittest.TestCase):
    def test_below_the_replacement_bar_is_refused(self):
        decision = head.decide_head({"f1_at_zero": 0.80}, gates(), DECLARED)
        self.assertEqual(decision["verdict"], "refused")
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["preference"], "head-over-control")
        self.assertAlmostEqual(decision["vs_replacement"], 0.80-0.862637, places=6)

    def test_at_the_replacement_bar_replaces_and_at_the_claim_bar_claims(self):
        replaced = head.decide_head({"f1_at_zero": 0.862637}, gates(), DECLARED)
        self.assertEqual(replaced["verdict"], "replaced")
        self.assertTrue(replaced["accepted"])
        claimed = head.decide_head({"f1_at_zero": 0.867703}, gates(), DECLARED)
        self.assertEqual(claimed["verdict"], "claimed")
        self.assertTrue(claimed["accepted"])

    def test_a_red_gate_blocks_acceptance_but_not_the_bar_call(self):
        decision = head.decide_head({"f1_at_zero": 0.87}, gates(paired_initialization=False), DECLARED)
        self.assertEqual(decision["verdict"], "claimed")
        self.assertFalse(decision["accepted"])
        self.assertFalse(decision["gates_green"])
        self.assertIn("gates_red", decision["reasons"])

    def test_the_preference_uses_the_paired_floor_both_ways(self):
        self.assertEqual(head.decide_head({"f1_at_zero": 0.79}, gates(), DECLARED)["preference"],
                         "head-over-control")
        self.assertEqual(head.decide_head({"f1_at_zero": 0.73}, gates(), DECLARED)["preference"],
                         "control-over-head")
        self.assertEqual(head.decide_head({"f1_at_zero": 0.757}, gates(), DECLARED)["preference"],
                         "tie")


if __name__ == "__main__":
    unittest.main()
