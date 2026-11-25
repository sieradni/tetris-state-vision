"""EXP-050's units: the error-structure account, the priced decoder's accounting, and the rule."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp050_checkpoint_audit as audit  # noqa: E402


def board_from(occupied, rows=20, columns=10):
    """A `20x10` boolean board from `(row, column)` pairs, in the instrument's floor-first order."""
    board = np.zeros((rows, columns), bool)
    for row, column in occupied:
        board[row, column] = True
    return board


def full_stack(columns=10, height=4):
    """A floor-supported stack: row 0 is the floor, so the stack fills rows `0..height-1`."""
    return board_from([(row, column) for column in range(columns) for row in range(height)])


class ErrorStructureTests(unittest.TestCase):
    def test_a_single_wrong_cell_is_one_isolated_cluster(self):
        labels = full_stack()
        board = labels.copy()
        board[10, 5] = True
        structure = audit.error_structure(board, labels, np.ones_like(labels))
        self.assertEqual(structure["errors"], 1)
        self.assertEqual(structure["clusters"], 1)
        self.assertEqual(structure["isolated_errors"], 1)
        self.assertEqual(structure["adjacent_errors"], 0)
        self.assertEqual(structure["adjacent_fraction"], 0.0)
        self.assertEqual(structure["floating_cell_errors"], 1)

    def test_adjacent_errors_form_one_cluster_and_report_as_adjacent(self):
        labels = full_stack()
        board = labels.copy()
        board[5, 3] = True
        board[5, 4] = True
        structure = audit.error_structure(board, labels, np.ones_like(labels))
        self.assertEqual(structure["errors"], 2)
        self.assertEqual(structure["clusters"], 1)
        self.assertEqual(structure["largest_cluster"], 2)
        self.assertEqual(structure["adjacent_errors"], 2)
        self.assertEqual(structure["adjacent_fraction"], 1.0)

    def test_an_error_inside_the_stack_is_not_a_floating_one(self):
        labels = full_stack()
        board = labels.copy()
        board[1, 5] = False                     # a hole punched into a supported stack
        structure = audit.error_structure(board, labels, np.ones_like(labels))
        self.assertEqual(structure["errors"], 1)
        self.assertEqual(structure["floating_cell_errors"], 0)

    def test_unknown_cells_never_count_as_errors(self):
        labels = full_stack()
        board = labels.copy()
        board[12, 0] = True
        known = np.ones_like(labels)
        known[12, 0] = False
        self.assertEqual(audit.error_structure(board, labels, known)["errors"], 0)

    def test_a_clean_board_reports_zero_everywhere(self):
        labels = full_stack()
        self.assertEqual(audit.error_structure(labels, labels, np.ones_like(labels)),
                         {"errors": 0, "isolated_errors": 0, "clusters": 0, "largest_cluster": 0,
                          "adjacent_errors": 0, "adjacent_fraction": 0.0,
                          "errors_on_occupied_cells": 0, "wrong_cells": [],
                          "floating_cell_errors": 0})


class SupportArmTests(unittest.TestCase):
    def test_a_floating_cell_the_constraint_can_see_is_removed(self):
        labels = full_stack()
        logits = np.full(labels.shape, -6.0)
        logits[labels] = 6.0
        logits[5, 2] = 4.0                      # confident, floating, and cheaper to delete than join
        arm = audit.support_arm(logits, labels, np.ones_like(labels))
        self.assertTrue(arm["feasible"])
        self.assertEqual(arm["errors_before"], 1)
        self.assertEqual(arm["errors_after"], 0)
        self.assertEqual(arm["repaired"], 1)
        self.assertEqual(arm["introduced"], 0)
        self.assertTrue(arm["exact"])

    def test_the_arm_accounts_for_every_cell_it_moves(self):
        rng = np.random.default_rng(7)
        labels = full_stack()
        logits = np.where(labels, 2.0, -2.0) + rng.normal(0.0, 3.0, labels.shape)
        arm = audit.support_arm(logits, labels, np.ones_like(labels))
        self.assertEqual(arm["errors_after"],
                         arm["errors_before"]-arm["repaired"]+arm["introduced"])
        self.assertTrue(arm["feasible"])

    def test_the_decoded_board_satisfies_the_invariant(self):
        import exp047_exactness_price as price

        rng = np.random.default_rng(11)
        labels = full_stack()
        logits = np.where(labels, 1.0, -1.0) + rng.normal(0.0, 4.0, labels.shape)
        arm = audit.support_arm(logits, labels, np.ones_like(labels))
        self.assertTrue(price.supported([bool(value) for value in arm["board"].reshape(-1)]))


class PriceAndDecisionTests(unittest.TestCase):
    def summary(self, per_cell, exact_rate, exact_boards=0):
        return {"per_cell_error": per_cell, "f1_at_zero": 0.9, "exact_boards": exact_boards,
                "support": {"exact_rate": exact_rate, "exact_boards": exact_boards,
                            "per_cell_error": 0.05, "errors_after": 1}}

    def test_the_ratio_is_the_only_column_comparable_to_the_gate(self):
        block = audit.price_block(self.summary(0.0870657, 0.0))
        self.assertEqual(block["ratio"], 100.0)
        self.assertEqual(block["requirement"], audit.REQUIREMENT)

    def test_meeting_the_gate_needs_both_the_error_and_the_exact_rate(self):
        self.assertEqual(audit.decide(audit.price_block(self.summary(0.0008, 0.9)),
                                      self.summary(0.0008, 0.9))["verdict"], "incumbent-short")
        self.assertEqual(audit.decide(audit.price_block(self.summary(0.0008, 0.95)),
                                      self.summary(0.0008, 0.95))["verdict"],
                         "incumbent-meets-requirement")

    def test_a_decoder_that_reaches_the_gate_is_named_as_such(self):
        self.assertEqual(audit.decide(audit.price_block(self.summary(0.09, 1.0, 15)),
                                      self.summary(0.09, 1.0, 15))["verdict"],
                         "incumbent-constraint-reaches")

    def test_the_plan_declares_six_checkpoints_and_ninety_reads(self):
        declared = audit.plan()
        self.assertEqual(len(declared["checkpoints"]), 6)
        self.assertEqual(declared["declared_board_reads"], 90)
        self.assertEqual(declared["requirement"], 0.000870657)
        self.assertTrue(declared["no_fit"] and declared["no_checkpoint_produced"])


if __name__ == "__main__":
    unittest.main()
