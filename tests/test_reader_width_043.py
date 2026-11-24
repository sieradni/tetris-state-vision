"""EXP-043's pre-registration and the reader's width extension, pinned before any receipt."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_capacity_read as reader  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")


def card():
    start = CARDS.index("## EXP-043 ")
    rest = CARDS[start+len("## EXP-043 "):]
    following = rest.find("\n## EXP-")
    return CARDS[start:] if following < 0 else CARDS[start:start+len("## EXP-043 ")+following]


class CardTests(unittest.TestCase):
    def test_the_card_declares_both_candidate_widths_and_one_variable(self):
        text = card()
        self.assertIn("**One variable:** `--trunk-dimension`", text)
        self.assertIn("`192` control", text)
        self.assertIn("`240` lever", text)
        self.assertIn("exactly `192` and `240`", text)

    def test_the_card_names_the_baseline_population_and_rule(self):
        text = card()
        for fragment in ("`0.862637`", "`0.867703`", "`15` held-out", "`v4m`", "`20261026`",
                         "**Decision rule (fixed now):**", "accepted", "rejected"):
            self.assertIn(fragment, text)

    def test_the_card_fills_every_workflow_field(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)
        self.assertRegex(text.split("- Kill:", 1)[1].splitlines()[0], r"\d")

    def test_the_card_prices_the_receipts_it_will_produce(self):
        text = card()
        for path in ("runs/exp043-base-profile-job.json", "runs/exp043-d240-profile-job.json",
                     "runs/exp043-base-fit-job.json", "runs/exp043-d240-fit-job.json",
                     "runs/exp043-read-base.json", "runs/exp043-read-d240.json",
                     "docs/evidence/exp043-trunkwidth/result.json"):
            self.assertIn(f"`{path}`", text)

    def test_the_card_answers_the_seven_direction_questions(self):
        text = card()
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.entry = read.TRIALS["EXP-043"]
        self.width = self.entry["width"]

    def test_the_registry_declares_exactly_two_widths(self):
        self.assertEqual(self.width["values"], [192, 240])
        self.assertEqual(self.width["control"], 192)
        self.assertEqual(self.width["lever"], 240)
        self.assertEqual(self.width["variable"], "trunk_dimension")

    def test_the_registry_binds_each_arm_to_its_run_and_read(self):
        self.assertEqual(self.width["arms"]["192"], "runs/exp043-base")
        self.assertEqual(self.width["arms"]["240"], "runs/exp043-d240")
        self.assertEqual(self.width["journal"]["240"], "runs/exp043-read-d240.json")
        self.assertEqual(self.width["journal"]["192"], "runs/exp043-read-base.json")

    def test_the_registry_holds_the_bars_and_the_matched_conditions(self):
        self.assertEqual(self.width["replacement_bar"], 0.862637)
        self.assertEqual(self.width["claim_bar"], 0.867703)
        self.assertEqual(self.width["instrument_ceiling"], 0.918894)
        self.assertEqual(self.width["reference_f1"], 0.847703)
        self.assertEqual(self.width["seed"], 20261026)
        self.assertEqual(self.width["corpus"], "v4m")
        self.assertTrue(self.width["native_capture"])
        self.assertIsNone(self.width["init_weights_from"])

    def test_the_declared_prediction_is_a_range_and_not_a_verdict(self):
        predicted = self.width["predicted"]
        self.assertEqual(predicted["verdict"], "refused")
        self.assertEqual(len(predicted["range"]), 2)
        self.assertLess(predicted["range"][0], predicted["range"][1])
        self.assertEqual(len(predicted["delta"]), 2)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.declared = read.TRIALS["EXP-043"]["width"]
        self.arguments = {"trunk_dimension": 240, "seed": 20261026, "corpus": "v4m"}

    def test_the_control_arm_must_carry_the_published_name(self):
        gate = reader.width_gate(self.declared, 192, {"dimension": 192},
                                 {**self.arguments, "trunk_dimension": 192},
                                 "TetrisStateNet-M3", 256)
        self.assertTrue(gate["passed"], gate)

    def test_the_lever_arm_must_carry_the_derived_wider_name(self):
        gate = reader.width_gate(self.declared, 240, {"dimension": 240}, self.arguments,
                                 "TetrisStateNet-M3-W48x96x192x256-D240", 256)
        self.assertTrue(gate["passed"], gate)

    def test_a_widened_config_reported_under_the_published_name_is_refused(self):
        gate = reader.width_gate(self.declared, 240, {"dimension": 240}, self.arguments,
                                 "TetrisStateNet-M3", 256)
        self.assertFalse(gate["passed"])

    def test_a_knob_that_does_not_match_the_arm_is_refused(self):
        gate = reader.width_gate(self.declared, 240, {"dimension": 240},
                                 {**self.arguments, "trunk_dimension": 192},
                                 "TetrisStateNet-M3-W48x96x192x256-D240", 256)
        self.assertFalse(gate["passed"])

    def test_a_different_corpus_or_budget_is_refused(self):
        for arguments, steps in (({**self.arguments, "corpus": "v3"}, 256),
                                 ({**self.arguments, "seed": 7}, 256),
                                 (self.arguments, 128)):
            gate = reader.width_gate(self.declared, 240, {"dimension": 240}, arguments,
                                     "TetrisStateNet-M3-W48x96x192x256-D240", steps)
            self.assertFalse(gate["passed"], (arguments, steps))

    def test_an_undeclared_width_is_refused_before_a_read(self):
        with self.assertRaises(SystemExit):
            reader.declared_block("EXP-043", 256)

    def test_a_capacity_trial_still_resolves_without_an_arm(self):
        declared, arm = reader.declared_block("EXP-042", None)
        self.assertIsNone(arm)
        self.assertEqual(declared["component_capacity"], 64)


if __name__ == "__main__":
    unittest.main()
