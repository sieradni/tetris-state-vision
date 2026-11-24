"""EXP-022's pre-registration: the budget test with the reader's floor on the training stream.

EXP-021 completed two segments and then became invalid on its own terms: step `928` drew
`handheld_light_v4` at `9.988` prepared pixels, below the reader's own `10` px label floor, so the
trainer refused the case. EXP-022 changes no scientific quantity - `1,024` constant-rate steps, same
seed, read population, rule, gates, bar, control and read - and corrects the one construction rule
that produced the refusal. These tests fail if the card loses the finding or its arithmetic, if the
catalogue stops pinning the samplers, if the population drifts, or if the card invents a verdict for
the attempt it replaces. They do not run the trial.
"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_trial_read as trial  # noqa: E402
import source_snapshot  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
REQUIRED_SECTIONS = (
    "- Hypothesis:", "- Population:", "- Admission:", "- Arms and controls:", "- Metric:", "- Kill:",
    "- Correctness and coverage gates", "- Analysis plan:", "- Invalidation and exclusion:",
    "- Cheapest instrument:", "- Cost:", "- Disk:", "- Control:", "- Decision:",
    "- Reading a pass:", "- Reading a fail:",
)
MEASURED_STEP_SECONDS = 3.9
PROBE_SECONDS = 28.5
SEGMENT_OVERHEAD_SECONDS = 60
DECLARED_STEPS = 1024
SEGMENT_CAP = 256
CATALOGUE = "896db04da6219a5773a7c7d392d02fc210174bd128aa7c6f60e13498c79a0b61"
EXP019_CHECKPOINT = "15d043aa9f767bd1b12750da8250413185387fe6bb9f25a03ea57239a66a190c"


def card_text():
    start = CARDS.index("## EXP-022 ")
    end = CARDS.find("\n## EXP-0", start + len("## EXP-022 "))
    return CARDS[start:] if end < 0 else CARDS[start:end]


def live_catalogue():
    root = ROOT.resolve()
    source = root/"src/tetris_vision" if (root/"src/tetris_vision").is_dir() else root/"tetris_vision"
    paths = {}
    for path in source.rglob("*.py"):
        if "__pycache__" not in path.parts:
            paths["tetris_vision/"+path.relative_to(source).as_posix()] = path
    for name in source_snapshot.SCRIPTS:
        paths["scripts/"+name] = root/"scripts"/name
    for name in ("pyproject.toml", "uv.lock"):
        paths[name] = root/name
    return source_snapshot.catalogue_digest({key: source_snapshot.sha(path)
                                             for key, path in paths.items()})


class CardTests(unittest.TestCase):
    def test_the_card_exists_once(self):
        self.assertEqual(CARDS.count("## EXP-022 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_declared_body_is_frozen_until_the_run_records_itself(self):
        text = card_text()
        self.assertIn("before any EXP-022 receipt exists", text)
        body, _, tail = text.partition("- Reading a fail:")
        self.assertNotIn("**Result", body)
        self.assertLessEqual(tail.count("**Result"), 1)
        if "**Result" in tail:
            result = tail[tail.index("**Result"):]
            self.assertIn("runs/exp022-", result)
            self.assertIn("git_dirty", result)
            self.assertTrue(any(f"`{verdict}`" in result
                                for verdict in ("pass", "not-learned", "no-transfer", "refused")))

    def test_the_card_records_the_refusal_it_corrects_without_a_verdict(self):
        text = card_text()
        for fragment in ("9.988", "step `928`", "134.011", "347,099,136",
                         "status, no number and no verdict", "exit `1`"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)
        self.assertIn("EXP-021", text)
        self.assertIn("EXP-021", CARDS)

    def test_no_scientific_quantity_is_declared_as_changed(self):
        text = card_text()
        self.assertIn("model, optimizer, data-generation or budget number", text)
        self.assertIn("`1,024`", text)
        self.assertIn("no learning-rate schedule lever", text)
        self.assertIn("not comparable to EXP-018", text)
        self.assertIn("directly comparable to EXP-019", text)

    def test_the_segment_arithmetic_is_stated_and_covers_every_step(self):
        text = card_text()
        for fragment in ("256 + 256 + 256 + 256", "1,115.4", "1,018.1", "4,461.6", "4,072.5",
                         "1,300", "1,600", "6,400", "9,400"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)

    def test_the_declared_stop_covers_a_segment_at_the_measured_cost(self):
        declared = trial.TRIALS["EXP-022"]
        worst = (SEGMENT_CAP*MEASURED_STEP_SECONDS + 2*PROBE_SECONDS + SEGMENT_OVERHEAD_SECONDS)
        self.assertLessEqual(worst, declared["fit_internal_wall"])
        self.assertLess(declared["fit_internal_wall"], declared["budgets"]["fit"]["wall_seconds"])
        self.assertEqual(declared["steps"], DECLARED_STEPS)
        self.assertEqual(declared["budgets"]["fit"]["work_items"], SEGMENT_CAP)
        self.assertEqual(SEGMENT_CAP*4, DECLARED_STEPS)

    def test_the_runner_ceiling_fits_under_its_own_hard_cap(self):
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        self.assertLess(trial.TRIALS["EXP-022"]["budgets"]["fit"]["wall_seconds"], hours*3600)

    def test_the_trainer_field_bound_admits_the_declared_stop(self):
        source = (ROOT/"scripts"/"train_m2_stream.py").read_text(encoding="utf-8")
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        self.assertIn(f"0 < args.wall_seconds <= {hours*3600}", source)
        self.assertLessEqual(trial.TRIALS["EXP-022"]["fit_internal_wall"], hours*3600)

    def test_the_card_keeps_the_catalogue_it_was_run_under(self):
        # EXP-023 declares a new corpus (`v4a`), so the live source has legitimately moved past the
        # catalogue EXP-022's receipts name.  The card keeps that digest as history; the live-drift
        # guard now lives in EXP-023's card, which pins the catalogue before its own run.
        text = card_text()
        self.assertIn(CATALOGUE, text)
        self.assertNotEqual(live_catalogue(), CATALOGUE)
        self.assertIn("## EXP-023 ", CARDS)
        allowance = json.loads((ROOT/"docs"/"catalogue-allowances.json").read_text(encoding="utf-8"))
        self.assertEqual(live_catalogue(), allowance["live"], allowance["reason"])

    def test_the_card_declares_the_two_reproducibility_checks(self):
        text = card_text()
        self.assertIn("1..927", text)
        self.assertIn(EXP019_CHECKPOINT, text)

    def test_the_card_requires_the_corrected_scan_before_the_first_segment(self):
        text = card_text()
        self.assertIn("scan_stream_admission.py", text)
        self.assertIn("`0` sub-floor drawings", text)
        self.assertIn("Resumption is", text)


class PopulationTests(unittest.TestCase):
    def test_the_read_population_is_identical_to_every_earlier_trial(self):
        old = trial.plan(20261026, "EXP-019")
        new = trial.plan(20261026, "EXP-022")
        for key in ("populations", "heldout_clients", "cell_bar", "sweep", "coverage_floors"):
            with self.subTest(key=key):
                self.assertEqual(new[key], old[key])
        self.assertEqual(new["populations"]["read_population_rule"],
                         old["populations"]["read_population_rule"])

    def test_the_rule_is_still_the_readers_ten_pixel_floor(self):
        rule = trial.read_population_rule("EXP-022")
        self.assertEqual(rule["cell_floor_px"], 10)
        self.assertEqual(rule["below_floor"], [{"client": "console_tiny_v4", "band_px": 3.2}])
        self.assertEqual(rule["admitted"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_the_read_budget_is_unchanged(self):
        new = trial.TRIALS["EXP-022"]["budgets"]["read"]
        self.assertEqual(new, trial.TRIALS["EXP-019"]["budgets"]["read"])
        self.assertEqual(new["work_items"], 66)


class IsolationTests(unittest.TestCase):
    def test_the_earlier_trials_are_untouched(self):
        self.assertEqual(trial.TRIALS["EXP-021"]["steps"], 1024)
        self.assertEqual(trial.TRIALS["EXP-021"]["fit_internal_wall"], 1300)
        self.assertEqual(trial.TRIALS["EXP-021"]["budgets"]["fit"]["wall_seconds"], 1600)
        self.assertEqual(trial.TRIALS["EXP-020"]["fit_internal_wall"], 4800)
        self.assertEqual(trial.TRIALS["EXP-020"]["budgets"]["fit"]["wall_seconds"], 6000)
        self.assertEqual(trial.TRIALS["EXP-019"]["fit_internal_wall"], 2400)
        self.assertEqual(trial.TRIALS["EXP-019"]["budgets"]["fit"]["wall_seconds"], 3000)

    def test_the_default_trial_stays_exp018(self):
        self.assertEqual(trial.TRIAL, "EXP-018")


if __name__ == "__main__":
    unittest.main()
