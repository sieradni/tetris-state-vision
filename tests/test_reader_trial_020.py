"""EXP-020's pre-registration: the budget-only trial, pinned as a contract.

EXP-019 decided `not-learned` with every gate green and zero exclusions, so EXP-020 changes exactly
one declared number - the step budget - and holds the population, the construction-time admission
rule, the gates, the bar, the decision rule and the control identical. These tests fail if the budget
arithmetic stops covering every declared step, if the population or rule drifts from EXP-019's, or if
the card claims a comparability it does not have. They do not run the trial.
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_trial_read as trial  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
REQUIRED_SECTIONS = (
    "- Hypothesis:", "- Population:", "- Admission:", "- Arms and controls:", "- Metric:", "- Kill:",
    "- Correctness and coverage gates", "- Analysis plan:", "- Invalidation and exclusion:",
    "- Cheapest instrument:", "- Cost:", "- Disk:", "- Control:", "- Decision:",
    "- Reading a pass:", "- Reading a fail:",
)
# Priced from `runs/exp019-fit-job.json` (512 steps in 1,886.686 s of job wall, 3.52 s/step median)
# and the isolated one-thread forward/backward measurement (3.732 s). The slowest measured step is
# 3.9 s, the four development probes cost 28.5 s each, and startup/final writes cost 90 s.
MEASURED_STEP_SECONDS = 3.9
PROBE_SECONDS = 28.5
OVERHEAD_SECONDS = 90
DECLARED_STEPS = 1024


def card_text():
    start = CARDS.index("## EXP-020 ")
    end = CARDS.find("\n## EXP-0", start + len("## EXP-020 "))
    return CARDS[start:] if end < 0 else CARDS[start:end]


class CardTests(unittest.TestCase):
    def test_the_card_exists_once(self):
        self.assertEqual(CARDS.count("## EXP-020 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_declared_body_is_frozen_until_the_run_records_itself(self):
        text = card_text()
        self.assertIn("before any EXP-020 receipt exists", text)
        body, _, tail = text.partition("- Reading a fail:")
        self.assertNotIn("**Result", body)
        self.assertLessEqual(tail.count("**Result"), 1)
        if "**Result" in tail:
            result = tail[tail.index("**Result"):]
            self.assertIn("runs/exp020-", result)
            self.assertIn("git_dirty", result)
            self.assertTrue(any(f"`{verdict}`" in result
                                for verdict in ("pass", "not-learned", "no-transfer", "refused")))

    def test_the_declared_stop_covers_every_declared_step_at_the_measured_cost(self):
        declared = trial.TRIALS["EXP-020"]
        probes = DECLARED_STEPS//128
        worst = DECLARED_STEPS*MEASURED_STEP_SECONDS + probes*PROBE_SECONDS + OVERHEAD_SECONDS
        self.assertLessEqual(worst, declared["fit_internal_wall"],
                             "the declared stop cannot cover 1,024 steps at the measured cost")
        self.assertLess(declared["fit_internal_wall"], declared["budgets"]["fit"]["wall_seconds"])
        self.assertEqual(declared["steps"], DECLARED_STEPS)
        self.assertEqual(declared["budgets"]["fit"]["work_items"], DECLARED_STEPS)

    def test_the_runner_ceiling_fits_under_its_own_hard_cap(self):
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        self.assertLess(trial.TRIALS["EXP-020"]["budgets"]["fit"]["wall_seconds"], hours*3600)

    def test_the_card_states_the_arithmetic_it_was_priced_from(self):
        text = card_text()
        for fragment in ("1,886.686", "3.52", "3.9", "4,311.6", "4,800", "6,000",
                         "21,600", "--wall-seconds 4800", "--steps 1024",
                         "--admission runs/exp020-profile", "3,922.5"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)

    def test_only_the_budget_is_declared_as_the_variable(self):
        text = card_text()
        self.assertIn("exactly one declared number", text)
        self.assertIn("no learning-rate schedule lever", text)
        self.assertIn("`1,024`", text)

    def test_the_comparability_claim_is_explicit(self):
        text = card_text()
        self.assertIn("not comparable to EXP-018", text)
        self.assertIn("comparable to EXP-019", text)
        self.assertIn("three", text)


class PopulationTests(unittest.TestCase):
    def test_the_population_is_identical_to_exp019s(self):
        old = trial.plan(20261026, "EXP-019")
        new = trial.plan(20261026, "EXP-020")
        for key in ("populations", "heldout_clients", "cell_bar", "sweep", "coverage_floors"):
            with self.subTest(key=key):
                self.assertEqual(new[key], old[key])
        self.assertEqual(new["populations"]["read_population_rule"], old["populations"]["read_population_rule"])

    def test_the_rule_is_still_the_readers_ten_pixel_floor(self):
        rule = trial.read_population_rule("EXP-020")
        self.assertEqual(rule["cell_floor_px"], 10)
        self.assertEqual(rule["below_floor"], [{"client": "console_tiny_v4", "band_px": 3.2}])
        self.assertEqual(rule["admitted"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_the_deciding_population_still_has_no_board_empty_by_construction(self):
        rule = {row["client"]: row for row in trial.read_population_rule("EXP-020")["clients"]}
        rows = trial.heldout_population(trial="EXP-020")
        self.assertEqual(len(rows), 15)
        for row in rows:
            with self.subTest(client=row["client"]):
                self.assertTrue(rule[row["client"]]["admitted"])
                self.assertTrue(row["held_out"])

    def test_the_read_budget_is_unchanged(self):
        old = trial.TRIALS["EXP-019"]["budgets"]["read"]
        new = trial.TRIALS["EXP-020"]["budgets"]["read"]
        self.assertEqual(new, old)
        self.assertEqual(new["work_items"], 66)


class IsolationTests(unittest.TestCase):
    def test_the_earlier_trials_are_untouched(self):
        self.assertEqual(trial.TRIALS["EXP-019"]["steps"], 512)
        self.assertEqual(trial.TRIALS["EXP-019"]["fit_internal_wall"], 2400)
        self.assertEqual(trial.TRIALS["EXP-019"]["budgets"]["fit"]["wall_seconds"], 3000)
        self.assertEqual(trial.TRIALS["EXP-018"]["fit_internal_wall"], 1800)
        self.assertEqual(trial.plan(20261026, "EXP-018")["populations"]["heldout"], 20)
        self.assertEqual(trial.plan(20261026, "EXP-019")["populations"]["heldout"], 15)

    def test_the_default_trial_stays_exp018(self):
        self.assertEqual(trial.TRIAL, "EXP-018")

    def test_the_trainer_field_bound_admits_the_declared_stop(self):
        source = (ROOT/"scripts"/"train_m2_stream.py").read_text(encoding="utf-8")
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        bound = hours*3600
        self.assertIn(f"0 < args.wall_seconds <= {bound}", source)
        self.assertLessEqual(trial.TRIALS["EXP-020"]["fit_internal_wall"], bound)


if __name__ == "__main__":
    unittest.main()
