"""Guards and verdict pins for EXP-226 light diagonal-offset mixture on the wider-context reader."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp226-light-diagonal-mixture.json"
RECEIPT = ROOT / "runs" / "exp226-light-diagonal-mixture-job.json"
SOURCE = ROOT / "scripts" / "exp226_light_diagonal_mixture.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SEEDS = ("0", "1", "2")
HEAD = "506ed4bd332dafbbfbbfeb3a3ff3a2c86e780063"
ATTR = "light-diagonal-mixture-subfloor-or-mixed"
FIGURES = (
    "0.975663", "0.973139", "0.974766",
    "0.956647", "0.946244", "0.969402",
    "+0.019016", "+0.026895", "+0.005364",
    "0.975000", "0.001861", "0.000234",
    "0.989408", "0.986594", "0.978251",
    "0.958018", "0.960227", "0.970327",
    "+0.031389", "+0.026367", "+0.007923",
    "0.980000",
    "0.046855", "0.058922", "0.045360",
    "+0.928807", "+0.914218", "+0.929406",
    "0.656997", "0.658488", "0.662905",
    "0.663170", "0.669556", "0.654781",
    "-0.006173", "-0.011068", "+0.008124",
    "-0.020000",
    "0.009727", "0.008750", "0.015237",
    "0.040253", "0.038100", "0.026746",
    "2,137.752", "2,806,288,384", "5,632", "506ed4b",
)
CANDIDATE = {"0": 0.9756629131856157, "1": 0.9731392734587623, "2": 0.9747660229830589}
BASELINE = {"0": 0.9566473988439308, "1": 0.9462444771723122, "2": 0.969402277039848}
TRUTH = {"0": 0.9894077997111219, "1": 0.9865939020049828, "2": 0.9782505910165484}
CONTROL = {"0": 0.04685542470558757, "1": 0.05892162312395776, "2": 0.04536025445996404}


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_light_diagonal_mixture_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("class WiderReader", source)
        self.assertIn("dilation=2", source)
        self.assertIn("dilation=4", source)
        self.assertIn("dilation=8", source)
        self.assertIn("torch.nn.init.zeros_(self.context[-1].weight)", source)
        self.assertIn("def jitter_batch_diagonal(batch, generator, low_cells, high_cells, scale):", source)
        self.assertIn("def train_reader_mix(crops, labels, arm, wide=False, diagonal=False):", source)
        self.assertIn("DIAGONAL_PROBABILITY = 0.125", source)
        self.assertIn("SECOND_MIX_PROBABILITY = 0.375", source)
        self.assertIn("DIAGONAL_MIX_LOW_CELLS = 0.75", source)
        self.assertIn("DIAGONAL_MIX_HIGH_CELLS = 1.0", source)
        self.assertIn("EXP214_CANDIDATE_POOLED", source)
        self.assertIn("CLEAN_BAR = 0.975000", source)
        self.assertIn("TRUTH_HIGH_BAR = 0.980000", source)
        self.assertIn("the_light_diagonal_mixture_reader_clears_the_higher_clean_bar", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-226")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fires"])
        self.assertEqual(report["kill_per_seed"], {"0": False, "1": False, "2": True})
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], {
            "the_light_diagonal_mixture_reader_clears_the_higher_clean_bar": "refused",
            "the_light_diagonal_mixture_reader_holds_the_client_and_sweep_populations": "met",
            "the_light_diagonal_mixture_reader_beats_its_control": "met",
            "the_truth_frame_residual_is_attributed": "met",
        })
        self.assertEqual(sorted(report["seeds"]), list(SEEDS))
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()))
            self.assertEqual(len(block["gates"]), 9)
            self.assertAlmostEqual(block["totals"]["candidate"], CANDIDATE[seed], places=12)
            self.assertAlmostEqual(block["totals"]["baseline"], BASELINE[seed], places=12)
            self.assertAlmostEqual(block["totals"]["candidate_oracle"], TRUTH[seed], places=12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], places=12)
            c1 = block["claims"]["the_light_diagonal_mixture_reader_clears_the_higher_clean_bar"]
            self.assertEqual(c1["clears"], seed == "0")
            c2 = block["claims"]["the_light_diagonal_mixture_reader_holds_the_client_and_sweep_populations"]
            self.assertTrue(c2["clears"])
            self.assertTrue(c2["client_medians"]["clears"])
            self.assertTrue(c2["sweep"]["geometry"]["clears"])
            self.assertTrue(c2["sweep"]["mild_clears"])
            self.assertTrue(c2["sweep"]["all_no_regression"])
            self.assertTrue(block["claims"]["the_light_diagonal_mixture_reader_beats_its_control"]["clears"])
            self.assertTrue(block["claims"]["the_truth_frame_residual_is_attributed"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], ATTR)
        self.assertIn("0.975663", diagnosis["what_was_measured"])
        self.assertIn("-0.006173", diagnosis["why_diagonal_mixture_closes_stress"])
        self.assertIn("0.001861", diagnosis["why_clean_bar_is_refused"])
        self.assertIn("does not fire", diagnosis["kill"])
        self.assertIn("EXP-227", diagnosis["next"])

    def test_the_receipt_records_the_passed_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertFalse(receipt["git_dirty"])
        self.assertEqual(receipt["elapsed_seconds"], 2137.752)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2806288384)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-226 - a lighter diagonal-offset mixture trainer", card)
        self.assertIn("### Result: EXP-226", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp226-light-diagonal-mixture-job.json", card)
        self.assertIn("addendum one hundred and fifty-two", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and eight)", state)
        self.assertIn("EXP-226", state)
        self.assertIn("light diagonal", state)
        self.assertIn("EXP-226", CHANGELOG.read_text(encoding="utf-8"))
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-226", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertIn("four closed routes", state)
        self.assertEqual(state.count("**Gate receipt:**"), 1)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
