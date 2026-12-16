"""Guards and verdict pins for EXP-216 mixture frame augmentation."""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp216-mixture-frame.json"
RECEIPT = ROOT / "runs" / "exp216-mixture-frame-job.json"
SOURCE = ROOT / "scripts" / "exp216_mixture_frame.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
HEAD = "6aeedce2d914b666d669abec79ebeaef266461b0"
ATTR = "mixture-augmented-frame-gap-closed-clean-short"
FIGURES = (
    "0.885189", "0.904880", "0.896139",
    "0.025952", "0.024122", "0.010193",
    "0.859237", "0.880758", "0.885947",
    "0.925717", "0.940752", "0.919052",
    "0.263072", "0.238315", "0.245785",
    "0.072792", "0.057839", "0.088804",
    "0.334088", "0.330325", "0.310038",
    "0.652388", "0.496013", "0.680512",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_mixture_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("MIX_PROBABILITY = 0.5", source)
        self.assertIn("ROTATION_DEG = 8.0", source)
        self.assertIn("AUG_SEED = 216000", source)
        self.assertIn("train_frame_mix", source)
        self.assertIn("rotate = torch.rand(count, generator=angle_generator) < MIX_PROBABILITY", source)
        self.assertIn("arm_geos[arm][k]", source)
        self.assertNotIn("geos[0][k]", source)

    def test_the_report_keeps_the_measured_verdict(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-216")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_mixture_frame_closes_the_rotation_gap"], "met")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "refused")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "refused")
        for seed in ("0", "1", "2"):
            block = report["seeds"][seed]
            self.assertTrue(block["claims"]["the_mixture_frame_closes_the_rotation_gap"]["clears"])

    def test_the_receipt_records_the_clean_head(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 2934.006)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4168454144)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        self.assertEqual(receipt["launch_budget"]["verdict"], "launch-budget-unpriced")
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-216", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp216-mixture-frame-job.json", card)
        self.assertIn("the kill does not fire", card.lower())
        self.assertIn("EXP-216", CHANGELOG.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-two",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-eight)", state)
        self.assertIn("EXP-216", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-216", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertEqual(state.count("**Gate receipt:**"), 1)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
