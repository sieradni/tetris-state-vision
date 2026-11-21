"""EXP-021's pre-registration: EXP-020's experiment, finished as one resumable trajectory.

EXP-020 asked the right question and produced no result: its fit was killed by the runner's wall
clock after the machine suspended (`wall_timeout`, exit `124`, no summary, committed snapshot at step
`192`). EXP-021 changes no scientific variable - the step budget stays `1,024` at the same constant
rate, with the same population, rule, gates, bar, control and read - and executes the remaining `832`
steps as four bounded segments that continue that snapshot. These tests fail if the segment
arithmetic stops covering its steps, if the resumption claim loses its pinned source catalogue or its
trajectory-neutral gate, if the population or rule drifts, or if the card invents a verdict for the
attempt it finishes. They do not run the trial.
"""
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
# Priced from `runs/exp019-fit-job.json` (512 steps in 1,886.686 s, median 3.52 s/step) and the
# isolated one-thread forward/backward (3.732 s). Slowest measured step 3.9 s; each completion probe
# 28.5 s; per-segment startup, snapshot and writes 60 s.
MEASURED_STEP_SECONDS = 3.9
PROBE_SECONDS = 28.5
SEGMENT_OVERHEAD_SECONDS = 60
DECLARED_STEPS = 1024
BANKED_STEP = 192
SEGMENT_CAP = 256
SNAPSHOT_CATALOGUE = "6b9b0a2fc4e2beedfa0e532bc5d8558727954124839c7ae22ada43a1e03a7477"


def card_text():
    start = CARDS.index("## EXP-021 ")
    end = CARDS.find("\n## EXP-0", start + len("## EXP-021 "))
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
        self.assertEqual(CARDS.count("## EXP-021 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_declared_body_is_frozen_until_the_run_records_itself(self):
        text = card_text()
        self.assertIn("before any EXP-021 receipt exists", text)
        body, _, tail = text.partition("- Reading a fail:")
        self.assertNotIn("**Result", body)
        self.assertLessEqual(tail.count("**Result"), 1)
        if "**Result" in tail:
            result = tail[tail.index("**Result"):]
            self.assertIn("runs/exp021-", result)
            self.assertIn("git_dirty", result)
            self.assertTrue(any(f"`{verdict}`" in result
                                for verdict in ("pass", "not-learned", "no-transfer", "refused")))

    def test_the_card_names_the_attempt_it_finishes_without_a_verdict(self):
        text = card_text()
        for fragment in ("8021.305", "exit_code: 124", "`245`", "797.0", "step `192`", "wall_timeout",
                         "no gate status, no number, no verdict"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)
        self.assertIn("EXP-020", text)
        self.assertIn("before any EXP-020 receipt exists", CARDS)

    def test_no_scientific_variable_is_declared_as_changed(self):
        text = card_text()
        self.assertIn("changes no scientific variable", text)
        self.assertIn("`1,024`", text)
        self.assertIn("no learning-rate schedule lever", text)
        self.assertIn("not comparable to EXP-018", text)
        self.assertIn("comparable to EXP-019", text)

    def test_the_segment_arithmetic_is_stated_and_covers_every_segment(self):
        text = card_text()
        for fragment in ("832", "448", "704", "960", "1,115.4", "1,018.1", "3,684.3", "3,368.1",
                         "1,300", "1,600", "8,800"):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, text)

    def test_the_declared_stop_covers_a_segment_at_the_measured_cost(self):
        declared = trial.TRIALS["EXP-021"]
        worst = SEGMENT_CAP*MEASURED_STEP_SECONDS + 2*PROBE_SECONDS + SEGMENT_OVERHEAD_SECONDS
        self.assertLessEqual(worst, declared["fit_internal_wall"],
                             "the declared stop cannot cover a 256-step segment at the measured cost")
        self.assertLess(declared["fit_internal_wall"], declared["budgets"]["fit"]["wall_seconds"])
        self.assertEqual(declared["steps"], DECLARED_STEPS)
        self.assertEqual(declared["budgets"]["fit"]["work_items"], SEGMENT_CAP)

    def test_the_declared_segments_reach_the_declared_target_and_not_beyond(self):
        covered = min(DECLARED_STEPS, BANKED_STEP + SEGMENT_CAP*4)
        self.assertEqual(covered, DECLARED_STEPS)
        self.assertLess(BANKED_STEP + SEGMENT_CAP*3, DECLARED_STEPS)
        self.assertEqual(DECLARED_STEPS - BANKED_STEP, 832)

    def test_the_runner_ceiling_fits_under_its_own_hard_cap(self):
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        declared = trial.TRIALS["EXP-021"]["budgets"]["fit"]["wall_seconds"]
        self.assertLess(declared, hours*3600)

    def test_the_trainer_field_bound_admits_the_declared_stop(self):
        source = (ROOT/"scripts"/"train_m2_stream.py").read_text(encoding="utf-8")
        runner = (ROOT/"scripts"/"run_bounded.py").read_text(encoding="utf-8")
        hours = int(re.search(r"MAX_WALL_SECONDS = (\d+) \* 3600", runner).group(1))
        self.assertIn(f"0 < args.wall_seconds <= {hours*3600}", source)
        self.assertLessEqual(trial.TRIALS["EXP-021"]["fit_internal_wall"], hours*3600)

    def test_the_retired_card_records_the_catalogue_it_was_pinned_to(self):
        # EXP-021 is invalid: its own stream refused step 928. The V-236/V-237 correction then
        # changed the source, so the step-192 snapshot is correctly no longer resumable from this
        # tree - the snapshot contract must refuse a cross-catalogue continuation, not silently
        # continue one. The card keeps the catalogue it was pre-registered under.
        text = card_text()
        self.assertIn(SNAPSHOT_CATALOGUE, text)
        self.assertNotEqual(live_catalogue(), SNAPSHOT_CATALOGUE)
        self.assertIn("refused by the data stream", CARDS)
        self.assertIn("## EXP-022 ", CARDS)

    def test_the_card_requires_the_recovery_gate_before_the_first_segment(self):
        text = card_text()
        self.assertIn("runs/exp021-recovery-gate/proof.json", text)
        self.assertIn("trajectory-neutral", text)
        self.assertIn("Resumption is declared", text)


class PopulationTests(unittest.TestCase):
    def test_the_population_is_identical_to_exp019s_and_exp020s(self):
        old = trial.plan(20261026, "EXP-019")
        middle = trial.plan(20261026, "EXP-020")
        new = trial.plan(20261026, "EXP-021")
        for key in ("populations", "heldout_clients", "cell_bar", "sweep", "coverage_floors"):
            with self.subTest(key=key):
                self.assertEqual(new[key], old[key])
                self.assertEqual(new[key], middle[key])

    def test_the_rule_is_still_the_readers_ten_pixel_floor(self):
        rule = trial.read_population_rule("EXP-021")
        self.assertEqual(rule["cell_floor_px"], 10)
        self.assertEqual(rule["below_floor"], [{"client": "console_tiny_v4", "band_px": 3.2}])
        self.assertEqual(rule["admitted"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_the_read_budget_is_unchanged(self):
        new = trial.TRIALS["EXP-021"]["budgets"]["read"]
        self.assertEqual(new, trial.TRIALS["EXP-020"]["budgets"]["read"])
        self.assertEqual(new["work_items"], 66)


class IsolationTests(unittest.TestCase):
    def test_the_earlier_trials_are_untouched(self):
        self.assertEqual(trial.TRIALS["EXP-020"]["steps"], 1024)
        self.assertEqual(trial.TRIALS["EXP-020"]["fit_internal_wall"], 4800)
        self.assertEqual(trial.TRIALS["EXP-020"]["budgets"]["fit"]["wall_seconds"], 6000)
        self.assertEqual(trial.TRIALS["EXP-019"]["steps"], 512)
        self.assertEqual(trial.TRIALS["EXP-019"]["fit_internal_wall"], 2400)
        self.assertEqual(trial.TRIALS["EXP-019"]["budgets"]["fit"]["wall_seconds"], 3000)
        self.assertEqual(trial.TRIALS["EXP-018"]["fit_internal_wall"], 1800)

    def test_the_default_trial_stays_exp018(self):
        self.assertEqual(trial.TRIAL, "EXP-018")


if __name__ == "__main__":
    unittest.main()
