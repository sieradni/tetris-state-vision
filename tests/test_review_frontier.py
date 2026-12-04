"""The review-frontier instrument's contracts: selection, the arm's fit and the gate's rule.

The measured numbers live in the run receipt and in docs/REVIEW_FRONTIER_RESULT.md; these
tests pin the declared rules those numbers are read under, and they need no torch.
"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import review_frontier as frontier  # noqa: E402


class SelectCellsTests(unittest.TestCase):
    def test_uncertainty_takes_the_least_confident_cells(self):
        logits = [-4.0, -0.1, 3.0, 0.2, -2.0]
        self.assertEqual(frontier.select_cells(logits, 2, "uncertainty", 7), [1, 3])

    def test_uniform_is_seeded_and_takes_the_declared_count(self):
        logits = list(range(40))
        first = frontier.select_cells(logits, 4, "uniform", 20261026)
        second = frontier.select_cells(logits, 4, "uniform", 20261026)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(len(set(first)), 4)
        self.assertNotEqual(first, frontier.select_cells(logits, 4, "uniform", 20261027))

    def test_a_budget_is_a_count_of_cells_on_the_board(self):
        with self.assertRaises(ValueError):
            frontier.select_cells([1.0], 2, "uniform", 1)
        with self.assertRaises(ValueError):
            frontier.select_cells([1.0], 1, "oracle", 1)


class ReviewRowsTests(unittest.TestCase):
    def board(self, split="training", reviewer=True, truth=(1, 0, 1)):
        return {"split": split, "reviewer": reviewer, "logits": [3.0, -2.0, 0.5],
                "labels": list(truth)}

    def test_a_deciding_board_is_never_reviewed(self):
        with self.assertRaises(ValueError):
            frontier.review_rows([self.board(split="development")], 1, "uniform", 1)

    def test_a_corpus_board_without_the_reviewer_flag_is_refused(self):
        with self.assertRaises(ValueError):
            frontier.review_rows([self.board(reviewer=False)], 1, "uniform", 1)

    def test_the_reviewer_labels_come_from_truth_at_the_selected_cells(self):
        rows = frontier.review_rows([self.board()], 1, "uncertainty", 5)
        self.assertEqual(rows["cells"], 1)
        self.assertEqual(rows["logits"], [0.5])
        self.assertEqual(rows["labels"], [1.0])


class HeadFitTests(unittest.TestCase):
    def test_an_empty_record_fits_the_head_from_the_corpus_term_alone(self):
        logits = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
        labels = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
        head = frontier.fit_head(logits, labels)
        self.assertEqual(head["masked_cells"], 0)
        self.assertEqual(head["masked_weight"], 0.0)
        self.assertTrue(0.0 < head["slope"] < 10.0)
        self.assertTrue(-2.0 < head["offset"] < 2.0)

    def test_a_recorded_correction_moves_the_heads_offset(self):
        logits = [0.0] * 40
        labels = [0.0] * 40
        plain = frontier.fit_head(logits, labels)
        pulled = frontier.fit_head(logits, labels, [0.0] * 6, [1.0] * 6)
        self.assertGreater(pulled["offset"], plain["offset"])
        self.assertEqual(pulled["masked_cells"], 6)
        self.assertEqual(pulled["masked_weight"], frontier.MASKED_TERM_WEIGHT)

    def test_a_misaligned_pair_is_refused(self):
        with self.assertRaises(ValueError):
            frontier.fit_head([0.0, 1.0], [0.0])


class FrontierTests(unittest.TestCase):
    def test_per_cell_f1_at_the_zero_crossing(self):
        # One true positive, one false positive and no miss: 2*1/(2*1+1+0) = 2/3.
        self.assertAlmostEqual(frontier.per_cell_f1([1.0, -1.0, 1.0], [1, 0, 0]), 2.0/3.0)

    def test_no_scorable_cell_is_refused(self):
        with self.assertRaises(ValueError):
            frontier.per_cell_f1([-1.0], [0])

    def rows(self, uniform, uncertainty, budgets=frontier.BUDGETS):
        rows = []
        for budget in budgets:
            for seed in frontier.SEEDS:
                value = uniform[budget] if budget in uniform else 0.0
                rows.append({"strategy": "uniform", "budget_per_board": budget, "seed": seed,
                             "reviewed_cells": frontier.REVIEW_BOARDS_PER_SEED*budget,
                             "delta": value})
                value = uncertainty[budget] if budget in uncertainty else 0.0
                rows.append({"strategy": "uncertainty", "budget_per_board": budget, "seed": seed,
                             "reviewed_cells": frontier.REVIEW_BOARDS_PER_SEED*budget,
                             "delta": value})
        return rows

    def test_the_winner_is_the_measured_one_and_the_gain_is_reported(self):
        uniform = {budget: 0.004 for budget in frontier.BUDGETS}
        uncertainty = {budget: 0.008 for budget in frontier.BUDGETS}
        decision = frontier.decide(self.rows(uniform, uncertainty), 0.75, "uncertainty")
        self.assertEqual(decision["verdict"]["winner"], "uncertainty")
        self.assertTrue(decision["winner_consistent_with_default"])
        gain = decision["verdict"]["selection_gain"]["uncertainty"]["mean_gain_over_uniform"]
        self.assertAlmostEqual(gain, 0.004)

    def test_a_ceiling_below_the_floor_names_the_reason(self):
        decision = frontier.decide(self.rows({}, {}), 0.75)
        verdict = decision["verdict"]
        self.assertFalse(verdict["reached"])
        self.assertIsNone(verdict["budget_cells"])
        self.assertIn("below the", verdict["reason"])
        self.assertIn("slope", verdict["reason"])

    def test_the_gate_is_reached_only_with_every_seed_positive(self):
        mixed = self.rows({}, {})
        for row in mixed:
            if row["strategy"] == "uncertainty" and row["budget_per_board"] == 32:
                row["delta"] = -0.001 if row["seed"] == frontier.SEEDS[0] else 0.030
        decision = frontier.decide(mixed, 0.75)
        self.assertFalse(decision["verdict"]["reached"])
        self.assertFalse(decision["verdict"]["paired_block_pass"])

    def test_a_slope_needs_two_budgets(self):
        with self.assertRaises(ValueError):
            frontier.slope_of([{"reviewed_cells": 12, "mean_delta": 0.01}])


class PlanTests(unittest.TestCase):
    def test_the_plan_declares_a_simulated_reviewer_and_no_real_capture(self):
        declared = frontier.plan()
        self.assertTrue(declared["simulation"])
        self.assertEqual(declared["reviewer"], "simulated audit-split truth")
        self.assertEqual(declared["real_captures"], 0)
        self.assertGreaterEqual(declared["deciding"]["boards"], 2)
        self.assertIsInstance(declared["deciding"]["cells"], str)
        self.assertEqual(declared["corpus"]["boards"], 36)
        self.assertEqual(declared["budgets_per_board"][0], 1)
        self.assertEqual(declared["review"]["boards_per_seed"], 12)

    def test_the_gate_floor_is_the_repository_bar(self):
        self.assertEqual(frontier.GATE_FLOOR, 0.020)
        self.assertEqual(frontier.plan()["gate_floor"], 0.020)

    def test_the_plan_prints_without_torch(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            frontier.main(["--plan", "--report", str(ROOT/"runs"/"ignored.json")])
        printed = json.loads(stream.getvalue())
        self.assertTrue(printed["simulation"])
        self.assertFalse((ROOT/"runs"/"ignored.json").exists())


if __name__ == "__main__":
    unittest.main()
