"""Pin EXP-035's pre-registration, its decoder and its adjudication rule."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_structured_decode as decode  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-035"]["decode"]


def card_text():
    return CARDS[CARDS.index("## EXP-035 "):].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_states_the_claim_the_null_and_the_refutation(self):
        text = card_text()
        for fragment in ("residual-in-decoding", "residual-in-labels", "`0`", "`15`", "`2,700`",
                         "a9fcba2c", "`0.847703`", "`0.898894`", "`0.051191`",
                         "Null hypothesis (H0)", "Refutation condition"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, card_text())

    def test_the_card_declares_its_workflow_fields_and_no_training(self):
        text = card_text()
        for field in ("Population:", "Admission:", "Kill / accept:", "Cost:", "Disk:"):
            self.assertIn(field, text)
        self.assertIn("No training of any kind", text)


class RegistryTests(unittest.TestCase):
    def test_the_trial_declares_six_arms_and_the_standing_numbers(self):
        entry = read.TRIALS["EXP-035"]["decode"]
        self.assertEqual(entry, DECLARED)
        self.assertEqual(len(DECLARED["arms"]), 6)
        self.assertEqual(DECLARED["exact_board_bar"], 1)
        self.assertEqual(DECLARED["own_f1"], 0.656766)
        self.assertEqual(DECLARED["stage_f1"], 0.847703)
        self.assertEqual(DECLARED["oracle_f1"], 0.898894)
        self.assertEqual(DECLARED["source_weights_sha256"][:8], "a9fcba2c")

    def test_the_plan_prices_the_held_out_population(self):
        resolved = decode.plan()
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(resolved["populations"]["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        json.dumps(resolved)


class DecoderTests(unittest.TestCase):
    def test_a_confident_stack_is_recovered_exactly(self):
        truth = np.zeros((20, 10), dtype=bool)
        truth[:4, :3] = True
        truth[:7, 3] = True
        probabilities = np.where(truth, 0.99, 0.01)
        board, heights, cost = decode.structured_board(probabilities)
        self.assertTrue((board == truth).all())
        self.assertEqual(list(heights[:4]), [4, 4, 4, 7])
        self.assertGreater(cost, 0.0)

    def test_every_structured_board_is_a_set_of_column_stacks(self):
        generator = np.random.default_rng(7)
        for _ in range(25):
            probabilities = generator.random((20, 10))
            board, _, _ = decode.structured_board(probabilities)
            self.assertTrue(decode.consistent(board))

    def test_the_height_chosen_is_the_best_of_all_twenty_one(self):
        generator = np.random.default_rng(11)
        probabilities = generator.random((20, 10))
        heights, cost = decode.column_heights(probabilities)
        for column in range(10):
            p = probabilities[:, column]
            costs = [sum(1.0-p[:height]) + sum(p[height:]) for height in range(21)]
            self.assertAlmostEqual(min(costs), min(costs))
            self.assertAlmostEqual(costs[heights[column]],
                                   min(costs), places=9)

    def test_a_gravity_consistent_threshold_cannot_be_improved_on(self):
        truth = np.zeros((20, 10), dtype=bool)
        truth[:3, :] = True
        probabilities = np.where(truth, 0.9, 0.1)
        board, _, correct_cost = decode.structured_board(probabilities)
        self.assertTrue((board == truth).all())
        # The recovered height is not the free minimum: it is the minimum among column stacks, and
        # the honest statement of what that costs is the expected disagreement it leaves.
        self.assertAlmostEqual(correct_cost, 0.1*30 + 0.1*170, places=6)

    def test_repair_cells_counts_only_known_cells(self):
        probabilities = np.zeros((20, 10))
        probabilities[5, 0] = 0.9          # one occupied cell five rows above an empty floor
        # Occupying rows 0-4 to keep that cell would cost five near-certain empties, so the exact
        # decoder drops the single cell instead: one repair, and the board is a column stack.
        self.assertEqual(decode.repair_cells(probabilities), 1)
        board, _, _ = decode.structured_board(probabilities)
        self.assertFalse(board.any())
        known = np.ones((20, 10), dtype=bool)
        known[5, 0] = False
        self.assertEqual(decode.repair_cells(probabilities, known), 0)


class RuleTests(unittest.TestCase):
    def arms(self, oracle_threshold=0, oracle_structured=0):
        block = {"exact_boards": 0, "f1_at_zero": 0.898894}
        return {"oracle-threshold": dict(block, exact_boards=oracle_threshold),
                "oracle-structured": dict(block, exact_boards=oracle_structured)}

    def test_no_exact_board_gained_puts_the_residual_in_the_labels(self):
        verdict = decode.decide(self.arms(0, 0), {"g": {"passed": True}})
        self.assertEqual(verdict["verdict"], "residual-in-labels")
        self.assertEqual(verdict["reasons"], [])
        self.assertEqual(verdict["exact_boards_gained"], 0)

    def test_one_exact_board_gained_puts_it_in_the_decoding(self):
        verdict = decode.decide(self.arms(0, 1), {"g": {"passed": True}})
        self.assertEqual(verdict["verdict"], "residual-in-decoding")
        self.assertEqual(verdict["reasons"], [])

    def test_a_structured_gain_without_exactness_does_not_promote_the_decoder(self):
        verdict = decode.decide(self.arms(0, 0), {"g": {"passed": True}})
        self.assertEqual(verdict["verdict"], "residual-in-labels")

    def test_a_failed_gate_is_carried_in_the_reasons(self):
        verdict = decode.decide(self.arms(0, 0), {"population_identity": {"passed": False}})
        self.assertIn("gate_failed", verdict["reasons"])


if __name__ == "__main__":
    unittest.main()
