"""The review frontier as a standalone tool: paths, parameters, defaults and misuse (EXP-127)."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_frontier  # noqa: E402


def run(argv):
    """`main(argv)`'s exit code and both streams; a usage refusal exits from argparse."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = review_frontier.main(argv)
        except SystemExit as stop:
            code = 0 if stop.code is None else stop.code
    return code, out.getvalue(), err.getvalue()


class PlanContract(unittest.TestCase):
    def test_the_default_plan_is_uncertainty_over_a_simulation(self):
        plan = review_frontier.plan()
        self.assertEqual(plan["selection_default"], "uncertainty")
        self.assertEqual(plan["strategies"], ["uniform", "uncertainty"])
        self.assertTrue(plan["simulation"])
        self.assertEqual(plan["real_captures"], 0)
        self.assertIn("simulat", plan["reviewer"])
        self.assertIn("ablation", plan["reviewer_note"])
        self.assertEqual(plan["budgets_per_board"], [1, 2, 4, 8, 16, 32])
        self.assertEqual(plan["review"]["boards_per_seed"], 12)
        self.assertEqual(plan["review"]["seeds"], [20261026, 20261027, 20261028])

    def test_a_consumer_parameter_changes_the_plan(self):
        plan = review_frontier.plan(budgets=(4, 8), seeds=(7,), boards=3, select="uniform")
        self.assertEqual(plan["budgets_per_board"], [4, 8])
        self.assertEqual(plan["review"]["seeds"], [7])
        self.assertEqual(plan["review"]["boards_per_seed"], 3)
        self.assertEqual(plan["selection_default"], "uniform")
        self.assertEqual(plan["strategies"], ["uniform", "uncertainty"])

    def test_plan_prints_the_consumer_values(self):
        with tempfile.TemporaryDirectory() as directory:
            report = pathlib.Path(directory) / "nested" / "deeper" / "plan.json"
            code, out, err = run(["--plan", "--report", str(report), "--budget", "4",
                                  "--budget", "8", "--seed", "7", "--boards", "3",
                                  "--select", "uniform"])
            self.assertEqual((code, err), (0, ""))
            printed = json.loads(out)
            self.assertEqual(printed["budgets_per_board"], [4, 8])
            self.assertEqual(printed["selection_default"], "uniform")
            self.assertEqual(printed["review"]["boards_per_seed"], 3)
            self.assertFalse(report.exists(), "a plan must not write the report")

    def test_help_names_the_flags_the_default_and_the_simulation(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as refused:
                review_frontier.main(["--help"])
        self.assertEqual(refused.exception.code, 0)
        text = out.getvalue()
        for flag in ("--run", "--report", "--budget", "--seed", "--boards", "--select",
                     "--plan"):
            self.assertIn(flag, text)
        self.assertIn("uncertainty", text)
        self.assertIn("default", text)
        self.assertIn("simulation", text)
        self.assertIn("never a claim", text)


class MisuseContract(unittest.TestCase):
    def misuse(self, argv, *expected):
        code, out, err = run(argv)
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertNotIn("Traceback", err)
        for fragment in expected:
            self.assertIn(fragment, err)
        return err

    def report(self, directory):
        return str(pathlib.Path(directory) / "nested" / "frontier.json")

    def test_an_unknown_select_rule_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.misuse(["--plan", "--report", self.report(directory), "--select", "greedy"],
                        "invalid choice", "uncertainty")

    def test_an_unknown_flag_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.misuse(["--plan", "--report", self.report(directory), "--budget-cells", "4"],
                        "unrecognized arguments", "--budget-cells")

    def test_a_missing_checkpoint_is_refused_actionably(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = pathlib.Path(directory) / "no-such-fit"
            self.misuse(["--plan", "--report", self.report(directory), "--run", str(missing)],
                        "review_frontier: error:", "does not exist", "--run DIR")

    def test_a_single_budget_cannot_measure_a_slope(self):
        with tempfile.TemporaryDirectory() as directory:
            self.misuse(["--plan", "--report", self.report(directory), "--budget", "8"],
                        "review_frontier: error:", "two distinct", "--budget twice")

    def test_zero_budgets_and_boards_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.misuse(["--plan", "--report", self.report(directory), "--budget", "4",
                         "--budget", "0"], "a reviewed-cell budget must be 1..32", "got 0")
            self.misuse(["--plan", "--report", self.report(directory), "--boards", "0"],
                        "reviewer boards per seed must be 1..12", "got 0")
            self.misuse(["--plan", "--report", self.report(directory), "--boards", "13"],
                        "reviewer boards per seed must be 1..12", "got 13")

    def test_an_unwritable_report_is_refused_before_the_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            blocker = pathlib.Path(directory) / "a-file"
            blocker.write_text("not a directory", encoding="utf-8")
            self.misuse(["--report", str(blocker / "report.json")],
                        "review_frontier: error:", "cannot be created")


class RunContract(unittest.TestCase):
    def test_a_malformed_checkpoint_fails_with_a_message_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = pathlib.Path(directory) / "broken-fit"
            broken.mkdir()
            with mock.patch.object(review_frontier, "_run",
                                   side_effect=ValueError("the read's checkpoint directory "
                                                          f"{broken} cannot be loaded: no "
                                                          "state_dict")):
                code, out, err = run(["--report", str(pathlib.Path(directory) / "r.json"),
                                      "--run", str(broken)])
        self.assertEqual(code, 2)
        self.assertIn("review_frontier: error:", err)
        self.assertIn("cannot be loaded", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
