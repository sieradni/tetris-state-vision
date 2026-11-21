"""Pin EXP-025's pre-registration and its full-budget appearance contract."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import reader_trial_read as read
from m2_curriculum import RANDOM_INK_CORPUS
from percell_gate import CELL_F1_THRESHOLD

CARDS = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")


def card_text():
    start = CARDS.index("## EXP-025 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class Expo25CardTests(unittest.TestCase):
    def test_the_card_declares_both_populations_and_the_full_budget(self):
        text = card_text()
        for fragment in ("`1,024`", "`v4r`", "`0.70`", "mix `0.72`", "held-out `0.71`",
                         "`appearance_identity`", "`retention`", "retire"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_declares_its_own_disk_and_cost(self):
        text = card_text()
        self.assertIn("0.35` GiB", text)
        self.assertIn("4,400", text)

    def test_the_card_names_the_lifecycle_limit(self):
        text = card_text()
        self.assertIn("not a resume", text)
        self.assertIn("V-241", text)


class Expo25RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_declared_numbers(self):
        trial = read.TRIALS["EXP-025"]
        self.assertEqual(trial["steps"], 1024)
        self.assertEqual(trial["verdict_rule"], "retention")
        self.assertEqual(trial["appearance"]["corpus"], RANDOM_INK_CORPUS)
        self.assertEqual(trial["appearance"]["min_randomized_fraction"], 0.5)
        self.assertEqual(trial["budgets"]["fit"], {"memory_mib": 4096, "wall_seconds": 2600,
                                                   "work_items": 1024, "threads": 1})
        self.assertEqual(trial["budgets"]["read"]["work_items"], 66)

    def test_the_plan_exposes_the_full_budget(self):
        self.assertEqual(read.CELL_BAR, CELL_F1_THRESHOLD)
        plan = read.plan(20261026, "EXP-025")
        self.assertEqual(plan["fit"]["steps"], 1024)
        self.assertEqual(plan["fit"]["corpus"], "v4r")
        self.assertEqual(plan["verdict_rule"], "retention")
        self.assertEqual(len(plan["populations"]["heldout_cases"]), 15)


class Expo25DecisionTests(unittest.TestCase):
    def _gates(self, passed=True):
        names = ("corpus_valid", "run_complete", "label_integrity", "population_identity",
                 "exclusion_budget", "appearance_identity")
        return {name: {"passed": passed, "detail": ""} for name in names}

    def _population(self, value):
        return {"f1_at_zero": value, "true_positive": 1, "false_positive": 0, "false_negative": 0}

    def test_both_above_the_bar_pass(self):
        decision = read.decide(self._population(0.72), self._population(0.71),
                               self._gates(), "EXP-025")
        self.assertEqual(decision["verdict"], "pass")

    def test_a_mix_shortfall_is_transfer_only(self):
        decision = read.decide(self._population(0.66), self._population(0.72),
                               self._gates(), "EXP-025")
        self.assertEqual(decision["verdict"], "transfer-only")

    def test_both_short_is_neither(self):
        decision = read.decide(self._population(0.68), self._population(0.69),
                               self._gates(), "EXP-025")
        self.assertEqual(decision["verdict"], "neither")

    def test_a_failed_gate_refuses(self):
        decision = read.decide(self._population(0.72), self._population(0.72),
                               self._gates(False), "EXP-025")
        self.assertEqual(decision["verdict"], "refused")


if __name__ == "__main__":
    unittest.main()
