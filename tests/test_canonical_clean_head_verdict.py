"""Guards and verdict pins for EXP-222 test-time rotation-canonicalised clean frame head."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp222-canonical-clean-head.json"
RECEIPT = ROOT / "runs" / "exp222-canonical-clean-head-attempt3-job.json"
FAILED = ROOT / "runs" / "exp222-canonical-clean-head-attempt1-job.json"
REFUSED = ROOT / "runs" / "exp222-canonical-clean-head-attempt2-job.json"
SOURCE = ROOT / "scripts" / "exp222_canonical_clean_head.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
BUG_LOG = ROOT / "docs" / "BUG_LOG.md"
HEAD = "b021b81d2f8a1348975da2334a0d430b156762d7"
ATTR = "canonicalised-clean-head-no-rotation-gain"
FIGURES = (
    "0.956647", "0.946244", "0.969402",
    "0.962183", "0.941997", "0.970224",
    "0.618437", "0.670121", "0.665374",
    "0.958018", "0.960227", "0.970327",
    "+0.005535", "-0.004247", "+0.000822",
    "0.343746", "0.271876", "0.304850",
    "0.567876", "0.552090", "0.608498",
    "0.722689", "0.727723", "0.731937",
    "-0.154813", "-0.175634", "-0.123439",
    "0.905207", "0.852307", "0.830027",
    "0.601968", "0.665269", "0.609275",
    "0.575820", "0.516575", "0.610520",
    "0.676053", "0.641478", "0.704080",
    "-0.100233", "-0.124903", "-0.093560",
    "0.874279", "0.874651", "0.809428",
    "0.658984", "0.672929", "0.641386",
    "0.439107", "0.402306", "0.459528",
    "0.553186", "0.565559", "0.573238",
    "-0.019822", "-0.062717", "-0.033204",
    "-0.000994", "-0.006331", "-0.005813",
    "-0.066298", "-0.078202", "-0.078408", "-0.064501",
    "-0.040058", "-0.052982", "0.847453", "0.836798",
    "0.207261", "0.236665", "0.198772",
    "0.225122", "0.261093", "0.234896",
    "0.310600", "0.447440", "0.459832",
    "0.321965", "0.589715", "0.477588",
    "8.664583", "8.681554", "8.427981",
    "7.466339", "7.655701", "7.240949",
    "2,339.102", "4,306,632,704", "5,632",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_canonicalisation_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("ANGLE_GRID = (0.0, -1.0, 1.0, -2.0, 2.0", source)
        self.assertIn("def rotation_matrix", source)
        self.assertIn("def map_back", source)
        self.assertIn("def select_frames", source)
        self.assertIn("row.padded_size[0]", source)
        self.assertNotIn('row["padded_size"]', source)
        self.assertIn("the_canonicalised_clean_head_closes_the_rotation_gap", source)
        self.assertNotIn("GateNet", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-222")
        self.assertFalse(report["void"])
        self.assertTrue(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        for seed in ("0", "1", "2"):
            kill = report["seeds"][seed]["kill"]
            self.assertTrue(any(kill.values()), seed)
            for name in ("rotate_plus5_below", "rotate_plus5_gain_below",
                         "rotate_minus5_below", "rotate_minus5_gain_below"):
                self.assertTrue(kill[name], (seed, name))
        self.assertTrue(report["seeds"]["1"]["kill"]["clean_f1_not_above_baseline"])
        self.assertFalse(report["seeds"]["0"]["kill"]["clean_f1_not_above_baseline"])
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_canonicalised_clean_head_closes_the_rotation_gap"], "refused")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "met")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "met")
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "reader-confidence-is-not-an-orientation-selector")
        self.assertIn("spread across wrong angles", diagnosis["why_selection_fails"])
        self.assertIn("8.664583", diagnosis["why_selection_fails"])
        self.assertIn("0.905207", diagnosis["why_rotation_refused"])
        self.assertIn("0.847453", diagnosis["why_geometry_refused"])
        self.assertIn("closed", diagnosis["kill"].lower())
        self.assertIn("panel-row", diagnosis["next"])
        self.assertIn("0.207261", diagnosis["what_was_measured"])

    def test_the_receipts_record_all_attempts(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 2339.102)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4306632704)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        failed = json.loads(FAILED.read_text(encoding="utf-8"))
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["exit_code"], 1)
        refused = json.loads(REFUSED.read_text(encoding="utf-8"))
        self.assertNotEqual(refused.get("status"), "passed")
        self.assertIn("V-432", BUG_LOG.read_text(encoding="utf-8"))
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("### Result: EXP-222", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp222-canonical-clean-head-attempt3-job.json", card)
        self.assertIn("EXP-222", CHANGELOG.read_text(encoding="utf-8"))
        self.assertIn("## EXP-222 - label-free test-time rotation-canonicalised inference with the unchanged clean head", card)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-eight",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and four)", state)
        self.assertIn("EXP-222", state)
        self.assertIn("panel-row", state)
        self.assertIn("rotation handling on the single clean frame head is exhausted", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-222", path.read_text(encoding="utf-8"))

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
