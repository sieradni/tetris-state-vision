"""Guards and verdict pins for EXP-227 sparse diagonal-offset mixture on the wider-context reader."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp227-sparse-diagonal-mixture.json"
RECEIPT = ROOT / "runs" / "exp227-sparse-diagonal-mixture-job.json"
SOURCE = ROOT / "scripts" / "exp227_sparse_diagonal_mixture.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SEEDS = ("0", "1", "2")
HEAD = "d278782686154689a5f7a82681dda1639a3db587"
ATTR = "sparse-diagonal-mixture-lifts-but-ood-short"
FIGURES = (
    "0.982489", "0.982260", "0.983599",
    "0.956647", "0.946244", "0.969402",
    "+0.025842", "+0.036015", "+0.014196",
    "0.975000",
    "0.984379", "0.989986", "0.990104",
    "0.958018", "0.960227", "0.970327",
    "+0.026360", "+0.029758", "+0.019777",
    "0.980000",
    "0.053310", "0.056707", "0.042886",
    "+0.929179", "+0.925553", "+0.940712",
    "0.655887", "0.643923", "0.654930",
    "0.663170", "0.669556", "0.654781",
    "-0.007284", "-0.025633", "+0.000149",
    "-0.020000", "0.005633",
    "128", "73", "72", "317", "229", "244",
    "0.006476", "0.007331", "0.006719",
    "0.040253", "0.038100", "0.026746",
    "2,350.863", "2,853,376,000", "5,632", "d278782", "0.09375",
)
CANDIDATE = {"0": 0.9824893516327496, "1": 0.98225979283248, "2": 0.9835987639648206}
BASELINE = {"0": 0.9566473988439308, "1": 0.9462444771723122, "2": 0.969402277039848}
TRUTH = {"0": 0.984378698224852, "1": 0.9899856938483548, "2": 0.990103731966138}
CONTROL = {"0": 0.053309973720435486, "1": 0.056706966033390906, "2": 0.04288649203903441}
DIAGONAL = {"0": 0.6558866764666578, "1": 0.6439232409381662, "2": 0.6549295774647887}
DIAGONAL_BASELINE = {"0": 0.663170315982693, "1": 0.6695557963163598, "2": 0.6547807712625463}


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_sparse_diagonal_mixture_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("class WiderReader", source)
        self.assertIn("dilation=2", source)
        self.assertIn("dilation=4", source)
        self.assertIn("dilation=8", source)
        self.assertIn("torch.nn.init.zeros_(self.context[-1].weight)", source)
        self.assertIn("def jitter_batch_diagonal(batch, generator, low_cells, high_cells, scale):", source)
        self.assertIn("def train_reader_mix(crops, labels, arm, wide=False, diagonal=False):", source)
        self.assertIn("DIAGONAL_PROBABILITY = 0.0625", source)
        self.assertIn("SECOND_MIX_PROBABILITY = 0.4375", source)
        self.assertIn("DIAGONAL_MIX_LOW_CELLS = 0.75", source)
        self.assertIn("DIAGONAL_MIX_HIGH_CELLS = 1.0", source)
        self.assertIn("EXP214_CANDIDATE_POOLED", source)
        self.assertIn("CLEAN_BAR = 0.975000", source)
        self.assertIn("TRUTH_HIGH_BAR = 0.980000", source)
        self.assertIn("the_sparse_diagonal_mixture_reader_clears_the_higher_clean_bar", source)
        self.assertIn(ATTR, source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-227")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fires"])
        self.assertEqual(report["kill_per_seed"], {"0": False, "1": False, "2": False})
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], {
            "the_sparse_diagonal_mixture_reader_clears_the_higher_clean_bar": "met",
            "the_sparse_diagonal_mixture_reader_holds_the_client_and_sweep_populations": "refused",
            "the_sparse_diagonal_mixture_reader_beats_its_control": "met",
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
            c1 = block["claims"]["the_sparse_diagonal_mixture_reader_clears_the_higher_clean_bar"]
            self.assertTrue(c1["clears"])
            c2 = block["claims"]["the_sparse_diagonal_mixture_reader_holds_the_client_and_sweep_populations"]
            self.assertEqual(c2["clears"], seed != "1")
            self.assertTrue(c2["client_medians"]["clears"])
            self.assertTrue(c2["sweep"]["geometry"]["clears"])
            self.assertTrue(c2["sweep"]["mild_clears"])
            diagonal = c2["sweep"]["conditions"]["offset_xy_1.0"]
            self.assertAlmostEqual(diagonal["candidate_pooled"], DIAGONAL[seed], places=12)
            self.assertAlmostEqual(diagonal["baseline_pooled"], DIAGONAL_BASELINE[seed], places=12)
            self.assertEqual(diagonal["no_regression"], seed != "1")
            self.assertTrue(block["claims"]["the_sparse_diagonal_mixture_reader_beats_its_control"]["clears"])
            self.assertTrue(block["claims"]["the_truth_frame_residual_is_attributed"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], ATTR)
        self.assertIn("0.982489", diagnosis["what_was_measured"])
        self.assertIn("-0.025633", diagnosis["why_claim_two_is_refused"])
        self.assertIn("0.975000", diagnosis["why_clean_and_truth_bars_clear"])
        self.assertIn("0.980000", diagnosis["why_clean_and_truth_bars_clear"])
        self.assertIn("does not fire", diagnosis["kill"])
        self.assertIn("EXP-228", diagnosis["next"])
        self.assertIn("0.09375", diagnosis["next"])

    def test_the_receipt_records_the_passed_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertFalse(receipt["git_dirty"])
        self.assertEqual(receipt["elapsed_seconds"], 2350.863)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2853376000)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-227 - a sparse diagonal-offset mixture trainer", card)
        self.assertIn("### Result: EXP-227", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp227-sparse-diagonal-mixture-job.json", card)
        self.assertIn("addendum one hundred and fifty-three", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and nine)", state)
        self.assertIn("EXP-227", state)
        self.assertIn("EXP-228", state)
        self.assertIn("0.09375", state)
        self.assertIn("EXP-227", CHANGELOG.read_text(encoding="utf-8"))
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-227", path.read_text(encoding="utf-8"))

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
