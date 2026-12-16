"""Guards and verdict pins for EXP-224 wider-context residual whole-board reader."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp224-wider-context.json"
RECEIPT = ROOT / "runs" / "exp224-wider-context-job.json"
SOURCE = ROOT / "scripts" / "exp224_wider_context.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SEEDS = ("0", "1", "2")
HEAD = "47ddff88f758482609778e1e3d6bc4984f31eac1"
ATTR = "wider-context-lifts-but-ood-short"
FIGURES = (
    "0.980776", "0.982154", "0.986272",
    "0.956647", "0.946244", "0.969402",
    "+0.024129", "+0.035909", "+0.016870",
    "0.975000",
    "0.976079", "0.991856", "0.991514",
    "0.958018", "0.960227", "0.970327",
    "0.980000",
    "0.056693", "0.057779", "0.042956",
    "+0.924083", "+0.924375", "+0.943316",
    "0.645638", "0.669556", "-0.023918",
    "2,010.257", "2,781,700,096", "5,632",
)
CANDIDATE = {"0": 0.980776034909777, "1": 0.9821535513235118, "2": 0.9862719350602841}
BASELINE = {"0": 0.9566473988439308, "1": 0.9462444771723122, "2": 0.969402277039848}
TRUTH = {"0": 0.976078799249531, "1": 0.9918562874251496, "2": 0.9915142822995099}
CONTROL = {"0": 0.05669330669330669, "1": 0.05777895573813942, "2": 0.04295624332977588}


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_wider_context_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("class WiderReader", source)
        self.assertIn("self.context = torch.nn.Sequential(", source)
        self.assertIn("dilation=2", source)
        self.assertIn("dilation=4", source)
        self.assertIn("dilation=8", source)
        self.assertIn("torch.nn.init.zeros_(self.context[-1].weight)", source)
        self.assertIn("def train_reader_mix(crops, labels, arm, wide=False):", source)
        self.assertIn("EXP214_CANDIDATE_POOLED", source)
        self.assertIn("CLEAN_BAR = 0.975000", source)
        self.assertIn("TRUTH_HIGH_BAR = 0.980000", source)
        self.assertIn("the_wider_context_reader_clears_the_higher_clean_bar", source)
        self.assertNotIn("canonicalis", source.lower())

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-224")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fires"])
        self.assertEqual(report["kill_per_seed"], {seed: False for seed in SEEDS})
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], {
            "the_wider_context_reader_clears_the_higher_clean_bar": "met",
            "the_wider_context_reader_holds_the_client_and_sweep_populations": "refused",
            "the_wider_context_reader_beats_its_control": "met",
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
            c1 = block["claims"]["the_wider_context_reader_clears_the_higher_clean_bar"]
            self.assertTrue(c1["clears"])
            self.assertGreaterEqual(block["totals"]["candidate"], 0.975000)
            c2 = block["claims"]["the_wider_context_reader_holds_the_client_and_sweep_populations"]
            self.assertEqual(c2["clears"], seed != "1")
            self.assertTrue(c2["client_medians"]["clears"])
            self.assertTrue(c2["sweep"]["geometry"]["clears"])
            self.assertTrue(c2["sweep"]["mild_clears"])
            if seed == "1":
                bad = c2["sweep"]["conditions"]["offset_xy_1.0"]
                self.assertFalse(bad["no_regression"])
                self.assertAlmostEqual(bad["candidate_pooled"], 0.6456375838926175, places=12)
                self.assertAlmostEqual(bad["baseline_pooled"], 0.6695557963163598, places=12)
                self.assertAlmostEqual(bad["difference"], -0.023918212423742258, places=12)
            else:
                self.assertTrue(c2["sweep"]["all_no_regression"])
            self.assertTrue(block["claims"]["the_wider_context_reader_beats_its_control"]["clears"])
            self.assertTrue(block["claims"]["the_truth_frame_residual_is_attributed"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], ATTR)
        self.assertIn("0.980776", diagnosis["what_was_measured"])
        self.assertIn("-0.023918", diagnosis["why_claim_two_is_refused"])
        self.assertIn("0.645638", diagnosis["why_claim_two_is_refused"])
        self.assertIn("does not fire", diagnosis["kill"])
        self.assertIn("claim `2`", diagnosis["next"])

    def test_the_receipt_records_the_passed_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertFalse(receipt["git_dirty"])
        self.assertEqual(receipt["elapsed_seconds"], 2010.257)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2781700096)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-224 - a wider-context residual whole-board reader", card)
        self.assertIn("### Result: EXP-224", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp224-wider-context-job.json", card)
        self.assertIn("addendum one hundred and fifty", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and six)", state)
        self.assertIn("EXP-224", state)
        self.assertIn("wider-context", state)
        self.assertIn("EXP-224", CHANGELOG.read_text(encoding="utf-8"))
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-224", path.read_text(encoding="utf-8"))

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
