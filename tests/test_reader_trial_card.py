"""EXP-018's pre-registration, pinned as a contract rather than as prose.

A pre-registered card is only a promise until something fails when it is weakened.  These tests
read the committed card and the code it names, and fail if a required section, a declared
population, a budget, a report key or a launch flag disappears from either side.  They do not run
the trial: no training, no receipt, no metric.
"""
import inspect
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import m2_stream_v4 as trial_v4  # noqa: E402
import reader_trial_read as trial  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
REQUIRED_SECTIONS = (
    "- Hypothesis:", "- Population:", "- Arms and controls:", "- Metric:", "- Kill:",
    "- Correctness and coverage gates", "- Analysis plan:", "- Invalidation and exclusion:",
    "- Cheapest instrument:", "- Cost:", "- Disk:", "- Control:", "- Decision:",
    "- Reading a pass:", "- Reading a fail:",
)


def card_text():
    """The EXP-018 block, from its heading to the next card or the end of the file."""
    start = CARDS.index("## EXP-018 ")
    rest = CARDS[start+3:]
    end = rest.find("\n## EXP-")
    return CARDS[start:] if end < 0 else CARDS[start:start+3+end]


class CardSectionTests(unittest.TestCase):
    def test_the_card_exists_once(self):
        self.assertEqual(CARDS.count("## EXP-018 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_card_body_is_frozen_and_records_its_own_result(self):
        # The card was entered before any receipt existed, and its declared body must stay exactly
        # that: no result, no receipt and no outcome may be smuggled into a declared section. Once
        # the pre-registered run has happened the card carries one appended Result paragraph, and
        # that paragraph must name a receipt and one of the four declared verdicts - otherwise the
        # card is either pre-empting its run or leaving it unrecorded.
        text = card_text()
        self.assertIn("before any EXP-018 receipt exists", text)
        body, _, tail = text.partition("- Reading a fail:")
        self.assertNotIn("**Result", body)
        self.assertLessEqual(tail.count("**Result"), 1)
        if "**Result" in tail:
            result = tail[tail.index("**Result"):]
            self.assertIn("runs/exp018-", result)
            self.assertIn("git_dirty", result)
            self.assertTrue(any(f"`{verdict}`" in result
                                for verdict in ("pass", "not-learned", "no-transfer", "refused")),
                            "a recorded result must use one of the card's declared verdicts")

    def test_the_card_names_the_bar_that_the_code_uses(self):
        self.assertEqual(trial.CELL_BAR, 0.70)
        self.assertIn(f"`{trial.CELL_BAR:.2f}`", card_text())
        self.assertIn("scripts/percell_gate.py", card_text())


class PopulationTests(unittest.TestCase):
    def test_the_plan_enumerates_both_declared_populations(self):
        contract = trial.plan()
        self.assertEqual(contract["populations"]["training"], 36)
        self.assertEqual(contract["populations"]["heldout"], 20)
        self.assertEqual(contract["heldout_clients"],
                         ["console_tiny_v4", "console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_the_held_out_split_is_declared_held_out_and_disjoint(self):
        rows = trial.heldout_population()
        self.assertTrue(rows)
        self.assertTrue(all(row["held_out"] for row in rows))
        self.assertTrue(all(row["split"] == "development" for row in rows))
        training = trial.training_population()
        self.assertTrue(all(row["split"] == "training" for row in training))

    def test_the_card_states_the_same_populations(self):
        text = card_text()
        for token in ("`36`", "`20`", "mobile_dark_v4", "console_tiny_v4", "12` groups x `3` views"):
            self.assertIn(token, text)


class BudgetTests(unittest.TestCase):
    def test_the_declared_budgets_match_the_code(self):
        budgets = trial.BUDGETS
        self.assertEqual(budgets["fit"]["work_items"], trial.FIT_STEPS)
        self.assertEqual(budgets["read"]["work_items"], 36+20+20)
        self.assertEqual(budgets["fit"]["wall_seconds"], 3600)
        self.assertEqual(budgets["read"]["wall_seconds"], 1800)
        for name, block in budgets.items():
            with self.subTest(budget=name):
                self.assertEqual(block["threads"], 1)
                self.assertLessEqual(block["memory_mib"], 8*1024)
                self.assertLessEqual(block["wall_seconds"], 6*3600)

    def test_the_card_states_the_same_budgets(self):
        text = card_text()
        for token in ("`4,096` MiB", "`600` s", "`3,600` s", "`1,800` s", "`512` work items",
                      "`76` work items", "`2` work items", "`6,000` s", "`512` steps"):
            self.assertIn(token, text)

    def test_the_fit_fits_the_trainers_own_limits(self):
        # The trainer refuses steps>4096 and its own wall>1800; the card must stay inside both.
        self.assertLessEqual(trial.FIT_STEPS, 4096)
        self.assertLessEqual(trial.FIT_INTERNAL_WALL, 1800)
        self.assertIn("--wall-seconds 1800", card_text())


class HookTests(unittest.TestCase):
    def test_the_trainer_accepts_the_declared_corpus(self):
        import train_m2_stream as trainer

        parser_source = inspect.getsource(trainer.arguments)
        self.assertIn('"v4b"', parser_source)
        parsed = trainer.arguments(["--output", "runs/_card_contract", "--model", "accuracy",
                                    "--corpus", "v4b", "--steps", "512",
                                    "--admission", "runs/exp018-profile"])
        self.assertEqual((parsed.corpus, parsed.steps, parsed.model), ("v4b", 512, "accuracy"))

    def test_the_curriculum_routes_v4b_and_replays_identically(self):
        from m2_curriculum import CORPORA, replay_case, sample_for

        self.assertIn("v4b", CORPORA)
        case = sample_for(0, 0, "training", 20261026, corpus="v4b")
        self.assertEqual(case.record["space"], "v4b")
        self.assertEqual(case.record["corpus"], "v4b")
        again = replay_case(case.record, split="training", corpus="v4b")
        self.assertEqual(again.record["image_pixels_sha256"], case.record["image_pixels_sha256"])

    def test_the_read_instrument_declares_every_key_it_promises(self):
        contract = trial.plan()
        self.assertEqual(tuple(contract["report_keys"]), trial.REPORT_KEYS)
        self.assertEqual(tuple(contract["population_keys"]), trial.POPULATION_KEYS)
        text = card_text()
        for key in ("f1_at_zero", "f1_best_swept", "f1_label_free_per_board", "coverage_curve",
                    "by_client", "exact_boards", "board_exact_rate", "f1_all_empty_baseline"):
            with self.subTest(key=key):
                self.assertIn(key, trial.POPULATION_KEYS+trial.REPORT_KEYS)
                self.assertIn(key, text)

    def test_the_read_instrument_has_the_declared_cli(self):
        source = inspect.getsource(trial.main)
        for flag in ("--run", "--output", "--plan", "--seed"):
            self.assertIn(flag, source)

    def test_the_plan_mode_runs_without_torch_being_loaded(self):
        import contextlib
        import io

        before = "torch" in sys.modules
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(trial.main(["--plan"]), 0)
        if not before:
            self.assertNotIn("torch", sys.modules)

    def test_the_verdicts_are_the_four_the_card_names(self):
        green = {"gate": {"passed": True}}
        self.assertEqual(trial.decide({"f1_at_zero": 0.9}, {"f1_at_zero": 0.9}, green)["verdict"],
                         "pass")
        self.assertEqual(trial.decide({"f1_at_zero": 0.5}, {"f1_at_zero": 0.9}, green)["verdict"],
                         "not-learned")
        self.assertEqual(trial.decide({"f1_at_zero": 0.9}, {"f1_at_zero": 0.4, "true_positive": 2,
                                                           "false_positive": 1,
                                                           "false_negative": 6}, green)["verdict"],
                         "no-transfer")
        self.assertEqual(trial.decide({"f1_at_zero": 0.9}, {"f1_at_zero": 0.9},
                                      {"gate": {"passed": False}})["verdict"], "refused")
        text = card_text()
        for verdict in ("`pass`", "`not-learned`", "`no-transfer`", "`refused`"):
            self.assertIn(verdict, text)


class WiringTests(unittest.TestCase):
    """The two defect classes the launch found, pinned so they cannot come back."""

    def test_the_curriculum_imports_survive_the_frozen_archive(self):
        # The trainer re-executes from an archive whose sys.path holds the package, so a bare
        # `from holdout_v4 import ...` raises inside the job even though it works from scripts/ (V-228).
        import ast

        source = (ROOT/"scripts"/"m2_curriculum.py").read_text(encoding="utf-8")
        bare = {"holdout", "holdout_v4", "clients", "clients_v4", "render_v3", "render_v4",
                "play", "corpus_validity", "state", "shapes", "observe", "layout"}
        offenders = [node.module for node in ast.walk(ast.parse(source))
                     if isinstance(node, ast.ImportFrom) and node.module in bare]
        self.assertEqual(offenders, [], "the curriculum must import src modules through a package")

    def test_an_unreadable_evaluation_case_is_counted_not_averaged(self):
        import train_m2_stream as trainer

        rows = [
            {"loss": 2.0, "exact_locked_board": True, "cell_accuracy": 0.9,
             "mean_geometry_error_cells": 0.1, "exact_known_layers": 2, "known_layers": 2},
            {"loss": 4.0, "exact_locked_board": None, "cell_accuracy": None,
             "mean_geometry_error_cells": None, "exact_known_layers": 0, "known_layers": 0},
        ]
        summary = trainer.probe_summary(rows)
        self.assertEqual(summary["unscored_cases"], 1)
        self.assertEqual(summary["exact_locked_boards"], 1)
        self.assertEqual(summary["cell_accuracy"], 0.9)
        self.assertEqual(summary["mean_geometry_error_cells"], 0.1)
        empty = trainer.probe_summary([rows[1]])
        self.assertIsNone(empty["cell_accuracy"])
        self.assertEqual(empty["unscored_cases"], 1)

    def test_the_v4_square_profile_is_exactly_the_declared_square(self):
        # The resource admission prices a 512**2 warm step; the admitted clients render 512x465, so
        # the profile drawing itself must be centred on the declared square (V-230).
        case = trial_v4.sample_case_v4(0, 0, "training", 20261026, space="v4b",
                                       profile_square=True, square_side=512)
        self.assertEqual(case.frame.image.size, (512, 512))
        self.assertIs(case.record["profile_square"], True)
        self.assertEqual(case.record["image_size"], [512, 512])
        with self.assertRaises(ValueError):
            trial_v4.sample_case_v4(0, 1, "training", 20261026, space="v4b", profile_square=True)

    def test_the_read_counts_a_board_the_reader_cannot_score(self):
        # A board with no known cell is an exclusion the gates price, never a scored board and never
        # a vacuous exact match.
        report = trial.population_report("control", [], [{"case": "dev-1-v2",
                                                          "client": "console_tiny_v4",
                                                          "reason": "no known cell"}])
        self.assertEqual(report["cases"], 1)
        self.assertEqual(report["excluded"], 1)
        self.assertEqual(report["excluded_clients"], ["console_tiny_v4"])
        self.assertIsNone(report["f1_at_zero"])
        self.assertEqual(report["exact_boards"], 0)


class ArithmeticTests(unittest.TestCase):
    def test_cell_counts_and_f1_are_the_declared_quantity(self):
        self.assertEqual(trial.cell_counts([2.0, -1.0, 0.5, -2.0], [True, False, True, False]),
                         (2, 0, 0))
        self.assertEqual(trial.cell_counts([1.0, 1.0], [True, False]), (1, 1, 0))
        self.assertEqual(trial.f1(2, 1, 1), 0.6666666666666666)
        self.assertIsNone(trial.f1(0, 0, 0))

    def test_the_sweep_reports_best_and_its_threshold(self):
        boards = [{"logits": [3.0, 2.0, -2.0], "labels": [True, True, False],
                   "label_free_shift": 0.0}]
        best, threshold = trial.swept_best(boards)
        self.assertEqual(best, 1.0)
        self.assertIn(threshold, trial.SWEEP)

    def test_the_label_free_shift_is_used_per_board(self):
        boards = [{"logits": [5.0, 4.0, 1.0, 0.0], "labels": [True, True, False, False],
                   "label_free_shift": 2.5}]
        self.assertEqual(tuple(trial._pooled(boards, None)), trial.cell_counts(
            boards[0]["logits"], boards[0]["labels"], 2.5))

    def test_coverage_abstains_rather_than_guessing(self):
        records = [{"confidence": 2.0, "exact": True, "degenerate": False, "known_cells": 200},
                   {"confidence": 0.1, "exact": False, "degenerate": False, "known_cells": 200},
                   {"confidence": 5.0, "exact": False, "degenerate": True, "known_cells": 200}]
        curve = {row["floor"]: row for row in trial.coverage_curve(records)}
        self.assertEqual(curve[0.0]["coverage"], 0.666667)
        self.assertEqual(curve[0.0]["exactness"], 0.5)
        self.assertEqual(curve[3.0]["coverage"], 0.0)
        self.assertIsNone(curve[3.0]["exactness"])


if __name__ == "__main__":
    unittest.main()
