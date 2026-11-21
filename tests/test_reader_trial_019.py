"""EXP-019's pre-registration, pinned as a contract rather than as prose.

EXP-019 is the budget and admission correction of EXP-018: its fit stop is priced from what corpus
`v4b` measurably costs, and its deciding population is built from the clients the reader can actually
label.  These tests fail if either declaration drifts from the card, if the arithmetic stops covering
every declared step, or if the correction quietly becomes a different (easier, or re-pinned) trial.
They do not run the trial: no training, no receipt, no metric.
"""
import json
import math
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
# The measured v4b step cost the card prices from: `runs/exp018-fit-job.json` (488 steps in 1,842.387
# s, median per-step 3.52 s) and the isolated one-thread forward/backward (3.732 s).  The card prices
# at the slowest measured rate, so a slower step than this is a new measurement, not a margin.
MEASURED_STEP_SECONDS = 3.9
PROBE_SECONDS = 28.5
OVERHEAD_SECONDS = 90
DECLARED_STEPS = 512
TRAINER_BOUND_SECONDS = 3600


def card_text():
    """The EXP-019 block, from its heading to the next card or the end of the file."""
    start = CARDS.index("## EXP-019 ")
    end = CARDS.find("\n## EXP-0", start + len("## EXP-019 "))
    return CARDS[start:] if end < 0 else CARDS[start:end]


class CardTests(unittest.TestCase):
    def test_the_card_exists_once(self):
        self.assertEqual(CARDS.count("## EXP-019 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_declared_body_is_frozen_until_the_run_records_itself(self):
        # Same instrument as EXP-018's card: no result may be smuggled into a declared section, and a
        # recorded result must be one appended paragraph naming a receipt and a declared verdict.
        text = card_text()
        self.assertIn("before any EXP-019 receipt exists", text)
        body, _, tail = text.partition("- Reading a fail:")
        self.assertNotIn("**Result", body)
        self.assertLessEqual(tail.count("**Result"), 1)
        if "**Result" in tail:
            result = tail[tail.index("**Result"):]
            self.assertIn("runs/exp019-", result)
            self.assertIn("git_dirty", result)
            self.assertTrue(any(f"`{verdict}`" in result
                                for verdict in ("pass", "not-learned", "no-transfer", "refused")))

    def test_the_declared_stop_covers_every_declared_step_at_the_measured_cost(self):
        declared = trial.TRIALS["EXP-019"]
        worst = (DECLARED_STEPS*MEASURED_STEP_SECONDS          # every step at the slowest measured rate
                 + 4*PROBE_SECONDS                             # probes at 128/256/384/512
                 + OVERHEAD_SECONDS)                           # startup, final triads, snapshot
        self.assertLessEqual(worst, declared["fit_internal_wall"],
                             "the declared fit stop cannot cover 512 steps at the measured cost")
        self.assertLess(declared["fit_internal_wall"], declared["budgets"]["fit"]["wall_seconds"],
                        "the runner ceiling must exceed the trainer stop")
        self.assertLessEqual(declared["fit_internal_wall"], TRAINER_BOUND_SECONDS,
                             "the trainer refuses a wall above its own field bound")
        self.assertEqual(declared["steps"], DECLARED_STEPS)

    def test_the_card_states_the_arithmetic_it_was_priced_from(self):
        text = card_text()
        for fragment in ("3.52", "3.9", "1,996.8", "2,200.8", "--wall-seconds 2400", "3,000",
                         "--admission runs/exp019-profile", "exactly\n  `512` steps"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)

    def test_the_trainer_field_bound_admits_the_declared_stop(self):
        # The field bound is the runner's own hard ceiling, not a card's stop; it must admit every
        # declared stop in the registry and never be the thing that prices a card.
        import re
        source = (ROOT/"scripts"/"train_m2_stream.py").read_text(encoding="utf-8")
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        bound = hours*3600
        self.assertIn(f"0 < args.wall_seconds <= {bound}", source)
        self.assertIn(f"wall budget (0,{bound}]", source)
        for name, declared in trial.TRIALS.items():
            if "fit" not in declared["budgets"]:
                # A read-only trial (EXP-027) declares no training stop, so there is nothing for
                # the trainer's field bound to admit. Its read budget is still bounded below.
                self.assertLessEqual(declared["budgets"]["read"]["wall_seconds"], bound)
                continue
            with self.subTest(trial=name):
                self.assertLessEqual(declared["fit_internal_wall"], bound)
                self.assertLessEqual(declared["budgets"]["fit"]["wall_seconds"], bound)

    def test_the_recorded_result_names_its_verdict_receipts_and_clean_head(self):
        text = card_text()
        self.assertIn("**Result (2026-11-21, `not-learned`", text)
        result = text[text.index("**Result (2026-11-21"):]
        for fragment in ("runs/exp019-read.json", "runs/exp019-fit-job.json",
                         "git_dirty: false", "0` exclusions"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, result)

    def test_the_claim_change_is_stated_rather_than_implied(self):
        text = card_text()
        self.assertIn("console_tiny_v4", text)
        self.assertIn("narrower", text)
        self.assertIn("comparable to EXP-018", text)


class PopulationTests(unittest.TestCase):
    def test_the_plan_enumerates_the_read_admissible_population(self):
        contract = trial.plan(20261026, "EXP-019")
        self.assertEqual(contract["populations"]["training"], 36)
        self.assertEqual(contract["populations"]["heldout"], 15)
        self.assertEqual(contract["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(contract["budgets"]["read"]["work_items"], 36 + 15 + 15)

    def test_the_rule_is_the_readers_own_label_floor(self):
        rule = trial.read_population_rule("EXP-019")
        self.assertEqual(rule["cell_floor_px"], 10)
        self.assertEqual(trial.READ_CELL_FLOOR_PX, 10)
        below = {row["client"]: row["band_px"] for row in rule["below_floor"]}
        self.assertEqual(below, {"console_tiny_v4": 3.2})
        for row in rule["clients"]:
            with self.subTest(client=row["client"]):
                self.assertEqual(row["admitted"], row["band_px"] >= trial.READ_CELL_FLOOR_PX)

    def test_the_deciding_population_has_no_board_that_is_empty_by_construction(self):
        # Every held-out row's client is admitted by the declared rule, so an exclusion in the read is
        # a property of the drawn data and not a guaranteed failure of the population.
        rule = {row["client"]: row for row in trial.read_population_rule("EXP-019")["clients"]}
        for row in trial.heldout_population(trial="EXP-019"):
            with self.subTest(client=row["client"]):
                self.assertTrue(rule[row["client"]]["admitted"])
                self.assertGreaterEqual(rule[row["client"]]["band_px"], trial.READ_CELL_FLOOR_PX)
                self.assertTrue(row["held_out"])

    def test_the_held_out_clients_never_appear_in_the_training_mix(self):
        from clients_v4 import TRAIN_CLIENTS_V4B
        training = {client.name for client in TRAIN_CLIENTS_V4B}
        self.assertEqual(set(trial.plan(20261026, "EXP-019")["heldout_clients"]) & training, set())

    def test_the_exclusion_budget_can_actually_pass(self):
        rows = trial.heldout_population(trial="EXP-019")
        self.assertEqual(len(rows), 15)
        # The gate allows ceil(10% of the population); zero excluded is expected by construction, and
        # a single real exclusion is still inside the budget rather than already over it.
        self.assertGreaterEqual(0.1*len(rows), 1)


class IsolationTests(unittest.TestCase):
    def test_exp018_declarations_are_untouched(self):
        # EXP-018 is a historical record: its card, its 20-board population and its 1,800 s stop stay
        # exactly as they were, so its receipts remain reproducible.
        contract = trial.plan(20261026, "EXP-018")
        self.assertEqual(contract["trial"], "EXP-018")
        self.assertEqual(contract["populations"]["heldout"], 20)
        self.assertEqual(contract["fit"]["internal_wall_seconds"], 1800)
        self.assertEqual(contract["budgets"]["fit"]["wall_seconds"], 3600)
        self.assertIsNone(contract["populations"]["read_population_rule"]["cell_floor_px"])
        self.assertEqual(contract["populations"]["read_population_rule"]["below_floor"], [])

    def test_the_default_trial_stays_exp018(self):
        self.assertEqual(trial.TRIAL, "EXP-018")
        self.assertEqual(trial.plan(20261026)["populations"]["heldout"], 20)

    def test_the_read_carries_the_trial_into_its_report_contract(self):
        source = (ROOT/"scripts"/"reader_trial_read.py").read_text(encoding="utf-8")
        self.assertIn('"--trial"', source)
        self.assertIn("TRIALS[trial][\"steps\"]", source)
        self.assertIn("TRIALS[trial][\"budgets\"]", source)


if __name__ == "__main__":
    unittest.main()
