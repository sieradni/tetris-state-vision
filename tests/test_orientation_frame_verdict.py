"""Guards and verdict pins for EXP-217 orientation frame normalisation."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp217-orientation-frame.json"
RECEIPT = ROOT / "runs" / "exp217-orientation-frame-job.json"
SOURCE = ROOT / "scripts" / "exp217_orientation_frame.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
HEAD = "a8b9bf4a93c59841f1ca72a26d96308f25b4a36c"
ATTR = "orientation-head-fails"
FIGURES = (
    "0.948810", "0.911790", "0.870023",
    "0.006610", "0.001079", "0.003209",
    "0.942199", "0.910712", "0.866815",
    "0.683160", "0.703572", "0.678954",
    "0.735228", "0.688320", "0.720751",
    "0.224510", "0.245703", "0.244224",
    "0.604041", "0.319671", "0.813809",
    "-4.421175", "-3.743403", "-4.122912",
    "-6.138816", "-4.813835", "-5.593034",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_orientation_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("ANGLE_DEG = 8.0", source)
        self.assertIn("ORIENT_SEED = 217000", source)
        self.assertIn("class AngleNet", source)
        self.assertIn("def train_angle_net", source)
        self.assertIn("def oriented_frames", source)
        self.assertIn("arm_geos[arm][k]", source)
        self.assertNotIn("geos[0][k]", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-217")
        self.assertFalse(report["void"])
        self.assertTrue(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_orientation_head_closes_the_rotation_gap"], "refused")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "refused")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "met")
        for seed in ("0", "1", "2"):
            self.assertTrue(report["seeds"][seed]["kill"]["rotate_plus5_below"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "orientation-head-line-closed")
        self.assertTrue(diagnosis["angle_head_predicts_sign"])
        self.assertIn("fit", diagnosis["why_gap_lost"])
        self.assertIn("expand", diagnosis["why_gap_lost"])
        self.assertIn("rotate_plus5_below", diagnosis["kill"])
        self.assertIn("learned small-versus-large rotation gate", diagnosis["next"])

    def test_the_receipt_records_the_clean_head(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 5073.895)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4086263808)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-217", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp217-orientation-frame-job.json", card)
        self.assertIn("the kill fires", card.lower())
        self.assertIn("EXP-217", CHANGELOG.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-three",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-nine)", state)
        self.assertIn("EXP-217", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-217", path.read_text(encoding="utf-8"))

    def test_the_next_card_is_preregistered(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-218 - gated dual frame heads", card)
        self.assertIn("scripts/exp218_gated_dual.py", card)
        self.assertTrue((ROOT / "scripts" / "exp218_gated_dual.py").exists())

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
