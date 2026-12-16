"""Guards and verdict pins for EXP-220 confidence-selected dual frame heads."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp220-confidence-dual.json"
RECEIPT = ROOT / "runs" / "exp220-confidence-dual-attempt2-job.json"
FAILED = ROOT / "runs" / "exp220-confidence-dual-attempt1-job.json"
SOURCE = ROOT / "scripts" / "exp220_confidence_dual.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
BUG_LOG = ROOT / "docs" / "BUG_LOG.md"
HEAD = "2d82f82252ad0dcfac6a5ecf474e44410229c240"
ATTR = "confidence-dual-selection-fails"
FIGURES = (
    "0.958865", "0.897933", "0.950152",
    "0.956647", "0.946244", "0.969402",
    "0.915730", "0.914941", "0.921413",
    "0.913426", "0.961797", "0.941831",
    "0.968241", "0.969428", "0.969992",
    "8.818120", "8.988641", "8.766994",
    "8.044048", "8.536444", "8.520316",
    "-0.890312", "-0.424124", "-0.462775",
    "0.008333", "0.358333", "0.333333",
    "0.300000", "0.891667", "0.866667",
    "0.083333", "0.658333", "0.700000",
    "0.041667", "0.441667",
    "0.016667", "0.375000", "0.341667",
    "0.763559", "0.706420", "0.840241", "0.479478",
    "0.048311", "-0.052488", "-0.040962",
    "-0.063864", "0.008321",
    "0.399636", "0.261093",
    "2,180.112", "4,108,206,080", "5,632",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_confidence_dual_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("rotated_score", source)
        self.assertIn("baseline_score", source)
        self.assertIn("the_confidence_dual_head_closes_the_rotation_gap", source)
        self.assertIn("the_geometry_variants_hold", source)
        self.assertNotIn("GateNet", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-220")
        self.assertFalse(report["void"])
        self.assertTrue(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        for name in ("the_confidence_dual_head_closes_the_rotation_gap",
                     "the_clean_population_is_kept", "the_geometry_variants_hold",
                     "the_control_does_not_lift", "the_frame_error_is_kept_on_clean_boards"):
            self.assertEqual(verdicts[name], "refused", name)
        self.assertEqual(set(name for name, value in report["verdicts"].items() if value == "met"), set())
        for seed in ("0", "1", "2"):
            self.assertTrue(any(report["seeds"][seed]["kill"].values()), seed)
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "reader-confidence-not-comparable-across-arms")
        self.assertIn("0.968241", diagnosis["oracle_ceiling"])
        self.assertIn("8.818120", diagnosis["why_selection_fails"])
        self.assertIn("0.008333", diagnosis["why_selection_fails"])
        self.assertIn("rotate_plus5_below", diagnosis["kill"])
        self.assertIn("EXP-221", diagnosis["next"])
        self.assertIn("warm-started", diagnosis["next"])

    def test_the_receipts_record_both_attempts(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 2180.112)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4108206080)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        failed = json.loads(FAILED.read_text(encoding="utf-8"))
        self.assertNotEqual(failed["status"], "passed")
        self.assertIn("V-431", BUG_LOG.read_text(encoding="utf-8"))
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("### Result: EXP-220", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp220-confidence-dual-attempt2-job.json", card)
        self.assertIn("EXP-220", CHANGELOG.read_text(encoding="utf-8"))

    def test_the_next_card_is_preregistered(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-221 - clean-warm-started rotation fine-tune", card)
        self.assertIn("scripts/exp221_warm_start_rotation.py", card)
        self.assertIn("the_warm_started_rotation_frame_closes_the_rotation_gap", card)
        self.assertTrue((ROOT / "scripts" / "exp221_warm_start_rotation.py").exists())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-six",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and two)", state)
        self.assertIn("EXP-220", state)
        self.assertIn("EXP-221", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-220", path.read_text(encoding="utf-8"))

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
