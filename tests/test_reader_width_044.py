"""EXP-044's pre-registration: the longer schedule at the same two widths, before any receipt."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_capacity_read as reader  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")


def card():
    start = CARDS.index("## EXP-044 ")
    rest = CARDS[start+len("## EXP-044 "):]
    following = rest.find("\n## EXP-")
    return CARDS[start:] if following < 0 else CARDS[start:start+len("## EXP-044 ")+following]


class CardTests(unittest.TestCase):
    def test_the_card_declares_one_variable_and_exactly_two_widths(self):
        text = card()
        self.assertIn("**One variable:** `--trunk-dimension`", text)
        self.assertIn("`192` control", text)
        self.assertIn("`240` lever", text)
        self.assertIn("exactly `192` and `240`", text)
        self.assertIn("no third width", text)
        self.assertIn("no seed change", text)

    def test_the_card_names_the_budget_baseline_population_and_seed(self):
        text = card()
        for fragment in ("`1,024` steps", "`0.862637`", "`0.867703`", "`15` held-out",
                         "`v4m`", "`20261026`"):
            self.assertIn(fragment, text)

    def test_the_card_states_a_direction_and_a_size(self):
        text = card()
        self.assertIn("Prediction:", text)
        self.assertIn("`0.70-0.78`", text)
        self.assertIn("`+0.005` to `+0.040`", text)
        self.assertIn("at least `9` of `15` boards", text)

    def test_the_card_fills_every_workflow_field(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)
        self.assertRegex(text.split("- Kill:", 1)[1].splitlines()[0], r"\d")

    def test_the_card_prices_the_receipts_it_will_produce(self):
        text = card()
        for path in ("runs/exp044-base-profile-job.json", "runs/exp044-d240-profile-job.json",
                     "runs/exp044-base-fit-job.json", "runs/exp044-d240-fit-job.json",
                     "runs/exp044-read-base.json", "runs/exp044-read-d240.json",
                     "docs/evidence/exp044-trunkwidth-longer/result.json"):
            self.assertIn(f"`{path}`", text)

    def test_the_card_answers_the_seven_direction_questions(self):
        text = card()
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.entry = read.TRIALS["EXP-044"]
        self.width = self.entry["width"]

    def test_the_budget_is_the_declared_longer_one(self):
        self.assertEqual(self.entry["steps"], 1024)
        self.assertEqual(self.entry["budgets"]["fit"]["work_items"], 1024)
        self.assertGreaterEqual(self.entry["fit_internal_wall"], 2800)

    def test_the_widths_are_exp043_s_pair_unchanged(self):
        self.assertEqual(self.width["values"], [192, 240])
        self.assertEqual(self.width["control"], 192)
        self.assertEqual(self.width["lever"], 240)
        self.assertEqual(self.width["variable"], "trunk_dimension")

    def test_the_bars_and_conditions_are_the_same_fifteen_boards(self):
        self.assertEqual(self.width["replacement_bar"], 0.862637)
        self.assertEqual(self.width["claim_bar"], 0.867703)
        self.assertEqual(self.width["reference_f1"], 0.847703)
        self.assertEqual(self.width["seed"], 20261026)
        self.assertEqual(self.width["corpus"], "v4m")
        self.assertTrue(self.width["native_capture"])
        self.assertIsNone(self.width["init_weights_from"])

    def test_the_prediction_is_numeric_and_directional(self):
        predicted = self.width["predicted"]
        self.assertEqual(predicted["verdict"], "refused")
        self.assertLess(predicted["delta"][0], predicted["delta"][1])
        self.assertIn(predicted["positive_boards"], range(1, 16))
        self.assertIn("control_range", predicted)

    def test_the_width_floor_is_the_claim_floor(self):
        self.assertEqual(self.width["width_floor"], 0.020)

    def test_the_registry_binds_each_arm_to_its_own_receipts(self):
        self.assertEqual(self.width["arms"]["240"], "runs/exp044-d240")
        self.assertEqual(self.width["journal"]["192"], "runs/exp044-read-base.json")
        self.assertEqual(self.width["journal"]["240"], "runs/exp044-read-d240.json")


class ReaderTests(unittest.TestCase):
    def test_the_width_gate_requires_the_longer_budget(self):
        declared = read.TRIALS["EXP-044"]["width"]
        arguments = {"trunk_dimension": 240, "seed": 20261026, "corpus": "v4m"}
        self.assertTrue(reader.width_gate(declared, 240, {"dimension": 240}, arguments,
                                          "TetrisStateNet-M3-W48x96x192x256-D240", 1024, expected_steps=1024)["passed"])
        # The same arm at the 256-step budget is not this trial.
        self.assertFalse(reader.width_gate(declared, 240, {"dimension": 240}, arguments,
                                           "TetrisStateNet-M3-W48x96x192x256-D240", 256, expected_steps=1024)["passed"])


if __name__ == "__main__":
    unittest.main()
