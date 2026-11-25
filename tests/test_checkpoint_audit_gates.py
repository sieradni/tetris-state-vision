"""EXP-052's units: the gate arithmetic that V-285 got wrong, tested before a run instead of after."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp052_checkpoint_audit as audit  # noqa: E402


def record(cells_wrong=2, tp=40, fp=1, fn=1, exact=False, repaired=0, introduced=0):
    errors_after = cells_wrong-repaired+introduced
    return {"case": "dev-0-v0", "client": "c", "lattice": "own",
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "cells_wrong": cells_wrong, "known_cells": 200, "exact_board": exact,
            "structure": {"errors": cells_wrong, "clusters": 1 if cells_wrong else 0,
                          "isolated_errors": cells_wrong, "largest_cluster": 1,
                          "adjacent_errors": 0, "errors_on_occupied_cells": cells_wrong,
                          "wrong_cells": [], "floating_cell_errors": 0},
            "support": {"feasible": True, "errors_before": cells_wrong, "errors_after": errors_after,
                        "repaired": repaired, "introduced": introduced, "exact": exact}}


def checkpoint(rows, name="d240-1024"):
    summary = {"cases": 15, "known_cells": 3000, "cells_wrong": 30, "per_cell_error": 0.01,
               "exact_boards": 0, "f1_at_zero": 0.9, "support": {"exact_boards": 0, "exact_rate": 0.0,
                                                                 "per_cell_error": 0.01,
                                                                 "errors_before": 30,
                                                                 "errors_after": 30, "repaired": 0,
                                                                 "introduced": 0,
                                                                 "repaired_fraction": 0.0},
               "structure": {"errors": 30}}
    return {"name": name, "records": {"own": rows, "stage": rows},
            "own": summary, "stage": summary,
            "identity": {"weights_sha256": "a9fcba2c124b00", "sha_prefix_ok": True},
            "price": {"requirement": audit.REQUIREMENT, "per_cell_error": 0.01,
                      "ratio": round(0.01/audit.REQUIREMENT, 6)}}


class GateArithmeticTests(unittest.TestCase):
    def test_the_consistency_gate_passes_when_false_cells_close_to_the_error_count(self):
        # V-285: the gate summed the true positives into the error count and could never pass.
        blocks = audit.gates([checkpoint([record()])], [], {"board_reads": 90})
        self.assertTrue(blocks["threshold_consistency"]["passed"],
                        blocks["threshold_consistency"]["detail"])

    def test_the_consistency_gate_refuses_an_error_count_that_adds_the_true_positives(self):
        blocks = audit.gates([checkpoint([record(cells_wrong=42)])], [], {"board_reads": 90})
        self.assertFalse(blocks["threshold_consistency"]["passed"])

    def test_an_exact_board_carrying_wrong_cells_is_refused(self):
        blocks = audit.gates([checkpoint([record(cells_wrong=1, exact=True)])], [], {"board_reads": 90})
        # The consistency gate owns this contradiction; the structure gate owns the repair account.
        self.assertFalse(blocks["threshold_consistency"]["passed"])
        self.assertTrue(blocks["structure_reported"]["passed"])

    def test_an_infeasible_decoded_board_is_refused(self):
        rows = [record()]
        rows[0]["support"]["feasible"] = False
        self.assertFalse(audit.gates([checkpoint(rows)], [], {"board_reads": 90})["support_feasible"]["passed"])

    def test_a_price_whose_ratio_does_not_follow_from_its_own_numbers_is_refused(self):
        broken = checkpoint([record()])
        broken["price"]["ratio"] = 99.0
        self.assertFalse(audit.gates([broken], [], {"board_reads": 90})["incumbent_priced"]["passed"])

    def test_the_repair_account_must_close(self):
        rows = [record(cells_wrong=4, repaired=2, introduced=0)]
        rows[0]["support"]["errors_after"] = 1        # 4 - 2 + 0 is 2, not 1
        self.assertFalse(audit.gates([checkpoint(rows)], [], {"board_reads": 90})["structure_reported"]["passed"])


class ReissueTests(unittest.TestCase):
    def test_the_reissue_names_the_instrument_it_replaces(self):
        self.assertEqual(audit.DECLARED["replaces"], "EXP-050")
        self.assertEqual(audit.TRIAL, "EXP-052")

    def test_the_plan_is_the_same_read_as_the_instrument_it_replaces(self):
        declared = audit.plan()
        self.assertEqual(len(declared["checkpoints"]), 6)
        self.assertEqual(declared["declared_board_reads"], 90)
        self.assertEqual(declared["requirement"], 0.000870657)


if __name__ == "__main__":
    unittest.main()
