"""Guards and verdict pins for EXP-221 clean-warm-started rotation fine-tune."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp221-warm-start-rotation.json"
RECEIPT = ROOT / "runs" / "exp221-warm-start-rotation-job.json"
SOURCE = ROOT / "scripts" / "exp221_warm_start_rotation.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
HEAD = "cc9e6502f7399985cf85e979f1e6b5705129cc27"
ATTR = "warm-started-rotation-frame-fails"
FIGURES = (
    "0.896860", "0.901535", "0.863155",
    "0.956647", "0.946244", "0.969402",
    "0.002597", "0.001800", "0.060244",
    "0.958018", "0.960227", "0.970327",
    "0.954599", "0.953799", "0.968183",
    "-0.059788", "-0.044709", "-0.106247",
    "0.894263", "0.899735", "0.802912",
    "0.903008", "0.936009", "0.857475",
    "0.722689", "0.727723", "0.731937",
    "0.180318", "0.208285", "0.125537",
    "0.404999", "0.210088", "0.283618",
    "0.601968", "0.665269", "0.609275",
    "0.847650", "0.930175", "0.799303",
    "0.676053", "0.641478", "0.704080",
    "0.171597", "0.288697", "0.095223",
    "0.429706", "0.324715", "0.429583",
    "0.658984", "0.672929", "0.641386",
    "0.225122", "0.261093", "0.234896",
    "0.368271", "0.277652", "0.251063",
    "0.806796", "0.474983", "1.150926",
    "1.019590", "0.622846", "1.217991",
    "0.686291", "0.767370", "0.575188",
    "0.654897", "0.407593", "1.047802",
    "0.219478", "0.180815", "0.442744",
    "0.930000", "0.942500", "0.907500",
    "0.847280", "0.898081", "0.779545",
    "-0.071404", "-0.091203", "-0.035814", "-0.034206",
    "-0.037041", "-0.057419", "-0.117377", "-0.118100",
    "-0.068402", "-0.094910", "0.846558",
    "0.873156", "0.922696", "0.877789",
    "0.553186", "0.565559", "0.573238",
    "2,318.460", "4,162,031,616", "5,632",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_warm_start_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("FINE_TUNE_EPOCHS = 12", source)
        self.assertIn("FINE_TUNE_LR = 3e-4", source)
        self.assertIn("ROTATION_DEG = 8.0", source)
        self.assertIn("AUG_SEED = 215000", source)
        self.assertIn("def fine_tune_warm", source)
        self.assertIn("start_state", source)
        self.assertIn("the_warm_started_rotation_frame_closes_the_rotation_gap", source)
        self.assertNotIn("GateNet", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-221")
        self.assertFalse(report["void"])
        self.assertFalse(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        self.assertTrue(all(not any(block["kill"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_warm_started_rotation_frame_closes_the_rotation_gap"], "refused")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "refused")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "refused")
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "warm-start-does-not-keep-clean-or-aspect")
        self.assertIn("0.903008", diagnosis["what_the_warm_start_bought"])
        self.assertIn("0.404999", diagnosis["why_rotation_refused"])
        self.assertIn("-0.106247", diagnosis["why_clean_refused"])
        self.assertIn("-0.117377", diagnosis["why_geometry_refused"])
        self.assertIn("1.150926", diagnosis["why_frame_refused"])
        self.assertIn("No kill clause fires", diagnosis["kill"])
        self.assertIn("EXP-222", diagnosis["next"])

    def test_the_receipt_records_the_clean_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 2318.46)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4162031616)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("### Result: EXP-221", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp221-warm-start-rotation-job.json", card)
        self.assertIn("EXP-221", CHANGELOG.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-seven",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and three)", state)
        self.assertIn("EXP-221", state)
        self.assertIn("EXP-222", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-221", path.read_text(encoding="utf-8"))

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
