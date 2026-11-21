"""Pin EXP-029's pre-registration, its paired-lattice claim and the 0.02 rule."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-029"]["lattice"]
FLOOR = DECLARED["jump_floor"]


def card_text():
    start = CARDS.index("## EXP-029 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_paired_read_and_its_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`geometry-bound`", "`read-bound`", "`lattice_identity`",
                         "`15`", "`36`", "`1,800`", "`<= 0.02` GiB", "a9fcba2c",
                         "console_tv_v4", "mobile_dark_v4", "mobile_light_v4", "`0.656766`"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**",
                       "**population**", "**kill criterion**", "**cost**",
                       "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_carries_the_workflow_fields(self):
        text = card_text()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)


class RegistryTests(unittest.TestCase):
    def test_the_trial_declares_its_source_and_conditions(self):
        entry = read.TRIALS["EXP-029"]
        self.assertEqual(entry["lattice"], DECLARED)
        self.assertEqual(tuple(DECLARED["conditions"]), ("own", "oracle"))
        self.assertEqual(DECLARED["source_run"], "runs/exp026-fit")
        self.assertEqual(DECLARED["jump_floor"], 0.02)
        self.assertEqual(DECLARED["source_weights_sha256"][:8], "a9fcba2c")

    def test_the_plan_resolves_both_declared_populations(self):
        resolved = shown.plan()
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(resolved["populations"]["training"], 36)
        self.assertEqual(resolved["populations"]["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(resolved["populations_detail"]["heldout_cases"][0]["split"],
                         "development")
        json.dumps(resolved)

    def test_the_report_keys_cover_the_declared_contract(self):
        required = {"trial", "identity", "lattice", "populations", "own", "oracle", "delta",
                    "arithmetic", "gates", "decision", "status", "limitations"}
        body = {"trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read",
                "lattice", "populations", "budgets", "own", "oracle", "displacement", "delta",
                "arithmetic", "gates", "decision", "status", "limitations"}
        self.assertTrue(required <= body)
        self.assertEqual(set(shown.REPORT_KEYS), body)


class InstrumentTests(unittest.TestCase):
    def test_the_forced_lattice_is_the_declared_basis_for_every_stage(self):
        import torch
        basis = [[0.1, 0.2], [0.05, 0.0], [0.0, -0.04]]
        raw = torch.zeros(3, 4)
        forced = shown.force(basis)(raw)
        self.assertEqual(tuple(forced.shape), (3, 3, 2))
        for index in range(3):
            self.assertEqual([list(axis) for axis in forced[index]], basis)

    def test_a_shift_of_one_target_cell_measures_one_cell(self):
        import torch
        from types import SimpleNamespace

        prepared = SimpleNamespace(padded_size=(100, 200))
        origin, u, v = [0.1, 0.6], [0.05, 0.0], [0.0, -0.02]
        same = shown.cell_displacement([origin, u, v], [origin, u, v], prepared)
        self.assertAlmostEqual(same, 0.0, places=9)
        shifted = [0.15, 0.6]
        moved = shown.cell_displacement([shifted, u, v], [origin, u, v], prepared)
        self.assertAlmostEqual(moved, 1.0, places=6)
        both = shown.cell_displacement([[0.15, 0.58], u, v], [origin, u, v], prepared)
        self.assertGreater(both, 1.0)
        # The metric is symmetric in the two axes: one cell up is one cell too.
        up = shown.cell_displacement([[0.1, 0.58], u, v], [origin, u, v], prepared)
        self.assertAlmostEqual(up, 1.0, places=6)

    def test_the_two_verdicts_are_separated_at_the_declared_floor(self):
        gates = {"g": {"passed": True}}
        above = shown.decide({"f1_at_zero": 0.60}, {"f1_at_zero": 0.60+FLOOR}, gates)
        below = shown.decide({"f1_at_zero": 0.60}, {"f1_at_zero": 0.60+FLOOR-0.001}, gates)
        self.assertEqual(above["verdict"], "geometry-bound")
        self.assertEqual(below["verdict"], "read-bound")
        self.assertEqual(below["reasons"], ["jump_below_floor"])
        self.assertAlmostEqual(above["delta"], FLOOR, places=9)

    def test_the_arithmetic_reports_the_per_cell_error_behind_exactness(self):
        report = {"false_positive": 234, "false_negative": 182, "known_cells": 3000,
                  "cases": 15, "exact_boards": 0}
        block = shown.arithmetic(report, report)
        self.assertAlmostEqual(block["own"]["per_cell_error"], round(416/3000, 6))
        self.assertAlmostEqual(block["own"]["labelled_cells_per_board"], 200.0)
        self.assertEqual(block["own"]["exact_boards"], 0)


class DurableFindingTests(unittest.TestCase):
    """The finding is pinned in the documents a future session reads first.

    EXP-029 exists because a committed diagnostic was never joined to the claim it bounds. These
    assertions make losing the answer a suite failure rather than a rediscovery.
    """

    def test_the_binding_documents_carry_the_measured_lattice_term(self):
        expected = {
            "docs/EXP029_LATTICE_READ.md": ("`0.898894`", "`+0.242128`", "`2.989956`"),
            "docs/EXACTNESS_ARITHMETIC.md": ("(1 - e) ** n", "`0.026%`", "`0.17%`", "0.6/28"),
            "docs/DIRECTION.md": ("EXP-029", "`0.898894`",
                                  "conditional on a three-cell misregistration"),
            "docs/CORE_GOALS.md": ("`0.898894`", "`2.99` cells"),
            "docs/PLAN.md": ("2b. Canonicalizer", "`0.898894`"),
            "docs/MODEL_DESIGN.md": ("`<= 0.17%`", "`0.898894`"),
            "docs/CONTINUATION_STATE.md": ("EXP-029", "`geometry-bound`"),
            "AGENTS.md": ("Reads, lattices and exactness", "`0.242`", "`0.026%`"),
            "README.md": ("`0.898894`", "EXACTNESS_ARITHMETIC"),
            "docs/BUG_LOG.md": ("V-242", "V-243"),
        }
        for path, fragments in expected.items():
            text = (ROOT/path).read_text(encoding="utf-8")
            for fragment in fragments:
                self.assertIn(fragment, text, f"{path} lost {fragment!r}")

    def test_the_committed_aggregate_holds_the_receipted_numbers(self):
        body = json.loads((ROOT/"docs/evidence/exp029-lattice/result.json").read_text(
            encoding="utf-8"))
        self.assertEqual(body["decision"]["verdict"], "geometry-bound")
        self.assertAlmostEqual(body["conditions"]["own"]["heldout"]["f1_at_zero"], 0.656766)
        self.assertAlmostEqual(body["conditions"]["oracle"]["heldout"]["f1_at_zero"], 0.898894)
        self.assertAlmostEqual(body["delta"]["heldout"], 0.242128)
        self.assertAlmostEqual(body["displacement"]["mean_own_displacement_cells"], 2.989956)
        self.assertTrue(all(gate["passed"] for gate in body["gates"].values()))


if __name__ == "__main__":
    unittest.main()
