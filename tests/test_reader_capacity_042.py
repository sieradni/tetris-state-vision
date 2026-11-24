"""EXP-042's pre-registration: a v4-native capacity pilot, registered before any receipt."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")


def card():
    start = CARDS.index("## EXP-042 ")
    rest = CARDS[start+len("## EXP-042 "):]
    following = rest.find("\n## EXP-")
    return CARDS[start:] if following < 0 else CARDS[start:start+len("## EXP-042 ")+following]


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_workflow_field(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)
        self.assertRegex(text.split("- Kill:", 1)[1].splitlines()[0], r"\d")

    def test_the_card_prices_the_v4_native_path_and_both_bars(self):
        text = card()
        for fragment in ("`--native-capture`", "`0.862637`", "`0.867703`", "`0.918894`",
                         "`256` steps", "`1,500` s", "`<= 0.8` GiB", "`v4m`", "`15`"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card()
        for answer in ("**mechanism**", "**information**", "**generalization**",
                       "**population**", "**kill criterion**", "**cost**",
                       "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_records_the_prediction_before_the_run(self):
        text = card()
        self.assertIn("Predicted `refused` at `0.55-0.80`", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_pilot(self):
        trial = read.TRIALS["EXP-042"]
        self.assertEqual(trial["steps"], 256)
        self.assertEqual(trial["verdict_rule"], "capacity")
        capacity = trial["capacity"]
        self.assertEqual(capacity["corpus"], "v4m")
        self.assertTrue(capacity["native_capture"])
        self.assertEqual(capacity["capture_max_side"], 512)
        self.assertIsNone(capacity["init_weights_from"])
        self.assertEqual(capacity["replacement_bar"], 0.862637)
        self.assertEqual(capacity["claim_bar"], 0.867703)
        self.assertEqual(capacity["seed"], 20261026)

    def test_the_budgets_are_the_priced_ones(self):
        budgets = read.TRIALS["EXP-042"]["budgets"]
        self.assertEqual(budgets["fit"]["work_items"], 256)
        self.assertEqual(budgets["fit"]["wall_seconds"], 1600)
        self.assertEqual(budgets["profile"]["work_items"], 2)
        self.assertEqual(budgets["read"]["work_items"], 30)


class InstrumentTests(unittest.TestCase):
    def plan(self):
        result = subprocess.run([sys.executable, "scripts/reader_capacity_read.py",
                                 "--trial", "EXP-042", "--plan"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_the_plan_names_the_trial_and_its_bars(self):
        plan = self.plan()
        self.assertEqual(plan["trial"], "EXP-042")
        self.assertEqual(plan["bars"]["replacement"], 0.862637)
        self.assertEqual(plan["bars"]["claim"], 0.867703)

    def test_the_plan_carries_the_native_policy(self):
        plan = self.plan()
        self.assertTrue(plan["declared"]["native_capture"])
        self.assertEqual(plan["declared"]["capture_max_side"], 512)
        self.assertEqual(plan["declared"]["corpus"], "v4m")

    def test_the_native_gate_is_declared(self):
        source = (ROOT/"scripts"/"reader_capacity_read.py").read_text(encoding="utf-8")
        self.assertIn('gates["native"]', source)
        self.assertIn("max_input_pixels_seen", source)


if __name__ == "__main__":
    unittest.main()
