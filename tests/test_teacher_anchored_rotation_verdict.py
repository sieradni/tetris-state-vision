"""Guards and verdict pins for EXP-219 teacher-anchored rotation frame."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp219-teacher-anchored-rotation.json"
RECEIPT = ROOT / "runs" / "exp219-teacher-anchored-rotation-job.json"
SOURCE = ROOT / "scripts" / "exp219_teacher_anchored_rotation.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
HEAD = "e754e5b314e39d5550c195734fb529cf8df9f95f"
ATTR = "teacher-anchored-rotation-frame-gap-closed-clean-short"
FIGURES = (
    "0.896088", "0.916854", "0.896939",
    "0.956647", "0.946244", "0.969402",
    "0.002741", "0.003941", "0.002361",
    "0.893347", "0.912913", "0.894579",
    "0.958018", "0.960227", "0.970327",
    "0.965042", "0.962771", "0.954008",
    "0.921977", "0.951395", "0.914020",
    "0.722689", "0.727723", "0.731937",
    "0.199288", "0.223671", "0.182083",
    "0.214460", "0.259561", "0.281121",
    "0.601968", "0.665269", "0.609275",
    "0.949847", "0.950336", "0.880452",
    "0.676053", "0.641478", "0.704080",
    "0.273795", "0.308858", "0.176371",
    "0.258036", "0.267101", "0.345632",
    "0.658984", "0.672929", "0.641386",
    "0.936570", "0.946185", "0.906215",
    "0.553186", "0.565559", "0.573238",
    "0.342782", "0.357461", "0.464114",
    "1.067650", "1.032519", "1.055537",
    "0.060560", "0.029390", "0.072463",
    "0.935000", "0.870405",
    "-0.087628", "-0.071305", "-0.065654", "-0.011322", "-0.106106", "-0.103714",
    "0.275240", "0.313743", "0.237853",
    "0.225122", "0.261093", "0.234896",
    "0.495084", "0.392508", "0.587695",
    "0.513873", "0.427484", "0.622501",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_teacher_anchored_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("ROTATION_DEG = 8.0", source)
        self.assertIn("AUG_SEED = 215000", source)
        self.assertIn("DISTILL_WEIGHT = 1.0", source)
        self.assertIn("def train_frame_aug", source)
        self.assertIn("teacher_outputs", source)
        self.assertIn("the_teacher_anchored_rotation_frame_closes_the_rotation_gap", source)
        self.assertIn("the_geometry_variants_hold", source)
        self.assertNotIn("GateNet", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-219")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_teacher_anchored_rotation_frame_closes_the_rotation_gap"], "met")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "refused")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "met")
        for seed in ("0", "1", "2"):
            self.assertFalse(any(report["seeds"][seed]["kill"].values()))
            self.assertFalse(report["seeds"][seed]["claims"]["the_clean_population_is_kept"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "teacher-anchor-does-not-keep-clean-or-aspect")
        self.assertIn("0.214460", diagnosis["what_the_anchor_bought"])
        self.assertIn("0.060560", diagnosis["why_clean_still_refused"])
        self.assertIn("student frame head", diagnosis["why_clean_still_refused"])
        self.assertIn("-0.087628", diagnosis["why_geometry_refused"])
        self.assertIn("no kill clause fires", diagnosis["kill"].lower())
        self.assertIn("EXP-220", diagnosis["next"])
        self.assertIn("confidence", diagnosis["next"])

    def test_the_receipt_records_the_clean_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 3108.274)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4163096576)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("### Result: EXP-219", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp219-teacher-anchored-rotation-job.json", card)
        self.assertIn("EXP-219", CHANGELOG.read_text(encoding="utf-8"))

    def test_the_next_card_is_preregistered(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-220 - confidence-selected dual frame heads with separate readers", card)
        self.assertIn("scripts/exp220_confidence_dual.py", card)
        self.assertIn("the_confidence_dual_head_closes_the_rotation_gap", card)
        self.assertTrue((ROOT / "scripts" / "exp220_confidence_dual.py").exists())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-five",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and one)", state)
        self.assertIn("EXP-219", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-219", path.read_text(encoding="utf-8"))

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
