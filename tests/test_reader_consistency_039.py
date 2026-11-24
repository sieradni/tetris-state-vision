"""EXP-039's self-consistency contract is executable before its receipt exists."""
import json
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-039 "
    assert head in text, "EXP-039 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-039"]


def instrument():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_consistency_read
    return reader_consistency_read


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_section(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_kill_is_numeric_and_names_the_standing_read(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.867703", kill)
        self.assertIn("0.847703", kill)
        self.assertIn("consistent-fails", kill)

    def test_the_card_names_the_grid_arithmetic_and_the_unreachable_board(self):
        text = card()
        self.assertIn("81", text)
        self.assertIn("2.828427", text)
        self.assertIn("13.005", text)
        self.assertIn("dev-6912-v1", text)
        self.assertIn("no larger grid is searched", text)
        self.assertIn("pre-registered before any EXP-039 receipt exists", text)

    def test_the_card_requires_an_identity_cell_and_a_label_free_selection(self):
        text = " ".join(card().split())
        self.assertIn("1e-9", text)
        self.assertIn("No training, no threshold swept, no crossing fitted, and no held-out offset, "
                      "label or client identity is read during selection", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_the_cards_numbers(self):
        block = declared()["consistency"]
        self.assertEqual(block["baseline_f1"], 0.847703)
        self.assertEqual(block["jump_floor"], 0.02)
        self.assertEqual(block["grid_half_cells"], 2.0)
        self.assertEqual(block["grid_step_cells"], 0.5)
        self.assertEqual(block["source_weights_sha256"][:8], "a9fcba2c")
        self.assertEqual(declared()["budgets"]["read"]["work_items"], 1230)


class GridTests(unittest.TestCase):
    def test_the_grid_is_the_declared_ninety_one_by_nine(self):
        candidates = instrument().grid()
        self.assertEqual(len(candidates), 81)
        self.assertEqual(len(set(candidates)), 81)
        self.assertIn((0.0, 0.0), candidates)
        self.assertIn((2.0, 2.0), candidates)
        self.assertIn((-2.0, -2.0), candidates)

    def test_the_grid_steps_are_the_declared_half_cell(self):
        candidates = sorted({shift[0] for shift in instrument().grid()})
        self.assertEqual(candidates, [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])

    def test_reach_separates_the_one_board_the_grid_cannot_see(self):
        module = instrument()
        self.assertFalse(module.reachable((3.206, 12.604)))
        self.assertTrue(module.reachable((-0.099, 2.019)))
        self.assertFalse(module.reachable((0.0, 2.9)))


class ScoreTests(unittest.TestCase):
    def test_a_certain_read_scores_near_zero_and_a_torn_read_scores_log_two(self):
        import torch
        module = instrument()
        self.assertLess(abs(module.self_consistency(torch.tensor([12.0, -12.0]))), 1e-4)
        self.assertAlmostEqual(module.self_consistency(torch.tensor([0.0, 0.0])),
                               -math.log(2.0), places=6)

    def test_confidence_is_monotone(self):
        import torch
        module = instrument()
        values = [module.self_consistency(torch.tensor([z, -z])) for z in (0.0, 0.5, 1.0, 2.0)]
        self.assertEqual(values, sorted(values))

    def test_the_selection_takes_the_highest_score(self):
        module = instrument()
        candidates = module.grid()
        scores = [0.0]*len(candidates)
        scores[candidates.index((1.0, -0.5))] = 1.0
        self.assertEqual(candidates[module.select(scores, candidates)], (1.0, -0.5))

    def test_a_tie_goes_to_the_smaller_shift_then_the_first(self):
        module = instrument()
        candidates = module.grid()
        scores = [0.0]*len(candidates)
        scores[candidates.index((2.0, 2.0))] = 1.0
        scores[candidates.index((0.5, 0.0))] = 1.0
        self.assertEqual(candidates[module.select(scores, candidates)], (0.5, 0.0))
        again = candidates[module.select([0.0]*len(candidates), candidates)]
        self.assertEqual(again, (0.0, 0.0))  # the prior is uniform, so every tie prefers the smallest shift


class DecideTests(unittest.TestCase):
    def test_an_arm_under_the_bar_fails_with_its_margin(self):
        decision = instrument().decide(0.847703, 0.860000)
        self.assertEqual(decision["verdict"], "consistent-fails")
        self.assertAlmostEqual(decision["margin"], 0.007703)

    def test_an_arm_over_the_bar_wins(self):
        decision = instrument().decide(0.847703, 0.867703)
        self.assertEqual(decision["verdict"], "consistent-beats")
        self.assertAlmostEqual(decision["gain"], 0.02)

    def test_the_identity_arm_is_under_the_bar(self):
        decision = instrument().decide(0.847703, 0.847703)
        self.assertEqual(decision["verdict"], "consistent-fails")
        self.assertAlmostEqual(decision["margin"], 0.02)


class PlanTests(unittest.TestCase):
    def test_the_plan_resolves_the_population_and_the_grid_without_torch(self):
        plan = instrument().plan()
        self.assertEqual(plan["populations"]["heldout"], 15)
        self.assertEqual(plan["grid"]["candidates"], 81)
        self.assertEqual(plan["grid"]["reach_cells"], 2.828427)
        self.assertEqual(plan["baseline_f1"], 0.847703)


if __name__ == "__main__":
    unittest.main()
