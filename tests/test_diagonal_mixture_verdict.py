"""Guards and verdict pins for EXP-225 diagonal-offset mixture on the wider-context reader."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp225-diagonal-mixture.json"
RECEIPT = ROOT / "runs" / "exp225-diagonal-mixture-job.json"
SOURCE = ROOT / "scripts" / "exp225_diagonal_mixture.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SEEDS = ("0", "1", "2")
HEAD = "675b05eb55b473a9df612dc13fcb59a4ba591f8e"
ATTR = "diagonal-mixture-subfloor-or-mixed"
FIGURES = (
    "0.966795", "0.972627", "0.956418",
    "0.956647", "0.946244", "0.969402",
    "+0.010148", "+0.026383", "-0.012984",
    "0.975000",
    "0.977976", "0.983454", "0.966061",
    "0.958018", "0.960227", "0.970327",
    "+0.019957", "+0.023227", "-0.004266",
    "0.980000",
    "0.054257", "0.060165", "0.046494",
    "+0.912538", "+0.912463", "+0.909925",
    "0.664091", "0.667300", "0.666940",
    "0.663170", "0.669556", "0.654781",
    "+0.000920", "-0.002255", "+0.012160",
    "-0.020000",
    "0.973913", "1.000000", "-0.026087",
    "0.021522", "0.014375", "0.032422",
    "0.040253", "0.038100", "0.026746",
    "2,795.983", "2,818,822,144", "5,632", "675b05e",
)
CANDIDATE = {"0": 0.9667949951876804, "1": 0.9726270885175968, "2": 0.9564181948082877}
BASELINE = {"0": 0.9566473988439308, "1": 0.9462444771723122, "2": 0.969402277039848}
TRUTH = {"0": 0.9779756890119149, "1": 0.983454350672539, "2": 0.9660611854684513}
CONTROL = {"0": 0.05425655600051672, "1": 0.06016457574531229, "2": 0.04649360712901976}


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_diagonal_mixture_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("class WiderReader", source)
        self.assertIn("dilation=2", source)
        self.assertIn("dilation=4", source)
        self.assertIn("dilation=8", source)
        self.assertIn("torch.nn.init.zeros_(self.context[-1].weight)", source)
        self.assertIn("def jitter_batch_diagonal(batch, generator, low_cells, high_cells, scale):", source)
        self.assertIn("def train_reader_mix(crops, labels, arm, wide=False, diagonal=False):", source)
        self.assertIn("DIAGONAL_PROBABILITY = 0.25", source)
        self.assertIn("SECOND_MIX_PROBABILITY = 0.25", source)
        self.assertIn("DIAGONAL_MIX_LOW_CELLS = 0.75", source)
        self.assertIn("DIAGONAL_MIX_HIGH_CELLS = 1.25", source)
        self.assertIn("EXP214_CANDIDATE_POOLED", source)
        self.assertIn("CLEAN_BAR = 0.975000", source)
        self.assertIn("TRUTH_HIGH_BAR = 0.980000", source)
        self.assertIn("the_diagonal_mixture_reader_clears_the_higher_clean_bar", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-225")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fires"])
        self.assertEqual(report["kill_per_seed"], {"0": True, "1": False, "2": True})
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], {
            "the_diagonal_mixture_reader_clears_the_higher_clean_bar": "refused",
            "the_diagonal_mixture_reader_holds_the_client_and_sweep_populations": "refused",
            "the_diagonal_mixture_reader_beats_its_control": "met",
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
            c1 = block["claims"]["the_diagonal_mixture_reader_clears_the_higher_clean_bar"]
            self.assertFalse(c1["clears"])
            self.assertLess(block["totals"]["candidate"], 0.975000)
            c2 = block["claims"]["the_diagonal_mixture_reader_holds_the_client_and_sweep_populations"]
            self.assertEqual(c2["client_medians"]["clears"], seed != "2")
            self.assertTrue(c2["sweep"]["geometry"]["clears"])
            self.assertTrue(c2["sweep"]["mild_clears"])
            self.assertTrue(c2["sweep"]["all_no_regression"])
            diagonal = c2["sweep"]["conditions"]["offset_xy_1.0"]
            self.assertTrue(diagonal["no_regression"])
            if seed == "2":
                self.assertFalse(c2["clears"])
                self.assertFalse(c2["client_medians"]["no_client_harm"]["realmatch_fourtris"])
                self.assertAlmostEqual(
                    c2["client_medians"]["candidate_client_median"]["realmatch_fourtris"],
                    0.9739130434782608, places=12)
                self.assertAlmostEqual(
                    c2["client_medians"]["baseline_client_median"]["realmatch_fourtris"],
                    1.0, places=12)
            else:
                self.assertTrue(c2["clears"])
            self.assertTrue(block["claims"]["the_diagonal_mixture_reader_beats_its_control"]["clears"])
            self.assertTrue(block["claims"]["the_truth_frame_residual_is_attributed"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], ATTR)
        self.assertIn("0.966795", diagnosis["what_was_measured"])
        self.assertIn("+0.000920", diagnosis["why_diagonal_mixture_closes_stress"])
        self.assertIn("-0.026087", diagnosis["why_claim_two_is_refused"])
        self.assertIn("does not fire", diagnosis["kill"])
        self.assertIn("EXP-226", diagnosis["next"])

    def test_the_receipt_records_the_passed_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertFalse(receipt["git_dirty"])
        self.assertEqual(receipt["elapsed_seconds"], 2795.983)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2818822144)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-225 - a diagonal-offset mixture trainer", card)
        self.assertIn("### Result: EXP-225", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp225-diagonal-mixture-job.json", card)
        self.assertIn("addendum one hundred and fifty-one", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and seven)", state)
        self.assertIn("EXP-225", state)
        self.assertIn("diagonal", state)
        self.assertIn("EXP-225", CHANGELOG.read_text(encoding="utf-8"))
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-225", path.read_text(encoding="utf-8"))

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
