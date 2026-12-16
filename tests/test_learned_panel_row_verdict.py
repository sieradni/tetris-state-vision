"""Guards and verdict pins for EXP-223 learned vertical detector for the hold panel row."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp223-learned-panel-row.json"
RECEIPT = ROOT / "runs" / "exp223-learned-panel-row-job.json"
SOURCE = ROOT / "scripts" / "exp223_learned_panel_row.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SEEDS = ("223101", "223102", "223103")
HEAD = "b2e196c1f8678eaa8928469303d414322dc994fe"
ATTR = "learned-detector-fails"
FIGURES = (
    "0.714286", "0.589286", "0.625000",
    "0.048047", "0.131088", "0.207745",
    "0.416667", "0.916667", "0.958333",
    "0.212999", "0.098147", "0.067990",
    "2.651376", "2.331783", "2.287521",
    "3.676548", "4.045755", "4.949842",
    "2.659734", "2.347647", "2.607835",
    "2.826730", "2.768916", "2.628971",
    "3.605000", "5.056008", "2.974359",
    "0.200000", "0.166667", "0.125000", "0.208333",
    "1,937.272", "2,192,986,112", "5,632",
)
HELD_OUT_REAL_MATCH = {"223101": 2.651376, "223102": 2.331783, "223103": 2.287521}
HELD_OUT_LAYOUT = {"223101": 3.676548, "223102": 4.045755, "223103": 4.949842}
POOLED_MEDIAN = {"223101": 2.659734, "223102": 2.347647, "223103": 2.607835}


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_learned_detector_mechanism(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("class RowDetector", source)
        self.assertIn("def read_features(image, column, half=HALF):", source)
        self.assertIn('read_features.__code__.co_varnames[:3] == ("image", "column", "half")', source)
        self.assertIn("HALF = 96", source)
        self.assertIn("RESAMPLE = (48, 160)", source)
        self.assertIn("TRAIN_BOARDS_PER_CLIENT = 48", source)
        self.assertIn("FIT_SEED_BASE = 923000", source)
        self.assertIn("PERMUTE_SEED = 223207", source)
        self.assertIn("def train_model(features, targets, train_seed):", source)
        self.assertIn("the_learned_detector_localizes_the_hold_panel", source)
        self.assertNotIn("GateNet", source)
        self.assertNotIn("ANGLE_GRID", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-223")
        self.assertFalse(report["void"])
        self.assertTrue(all(report["gates"].values()))
        self.assertEqual(len(report["gates"]), 9)
        self.assertTrue(report["kill_fires"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], {
            "the_learned_detector_localizes_the_hold_panel": "refused",
            "the_learned_detector_names_the_held_piece": "refused",
        })
        self.assertEqual(sorted(report["seeds"]), list(SEEDS))
        self.assertEqual(report["totals"], {
            "boards": 164, "fit_boards": 480, "decision_boards": 84, "fit_clients": 10, "fit_layouts": 10,
        })
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()))
            self.assertTrue(block["kill"]["fires"])
            self.assertEqual(block["detector"]["parameters"], 14081)
            self.assertEqual(block["detector"]["fit_boards"], 480)
            self.assertTrue(block["target_permutation_is_a_permutation"])
            split = block["signal"]["median_split"]
            self.assertEqual((split["boards"], split["below"], split["at_or_above"]), (84, 42, 42))
            groups = block["per_group"]
            self.assertEqual(groups["held-out real-match"]["candidate"]["iou_share"], 0.0)
            self.assertEqual(groups["held-out layout"]["candidate"]["iou_share"], 0.0)
            self.assertAlmostEqual(groups["held-out real-match"]["candidate"]["median_abs_dy"],
                                   HELD_OUT_REAL_MATCH[seed], 6)
            self.assertAlmostEqual(groups["held-out layout"]["candidate"]["median_abs_dy"],
                                   HELD_OUT_LAYOUT[seed], 6)
            self.assertAlmostEqual(block["signal"]["pooled_median_abs_dy"], POOLED_MEDIAN[seed], 6)
            localize = block["claims"]["the_learned_detector_localizes_the_hold_panel"]
            self.assertFalse(localize["clears"])
            self.assertEqual(localize["pooled_share"], 0.0)
            self.assertEqual(localize["pooled_control_share"], 0.0)
            self.assertEqual(localize["pooled_share_delta_to_control"], 0.0)
            self.assertFalse(block["claims"]["the_learned_detector_names_the_held_piece"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "learned-detector-memorizes-fitted-layouts")
        self.assertIn("0.714286", diagnosis["what_was_measured"])
        self.assertIn("2.659734", diagnosis["what_was_measured"])
        self.assertIn("0.048", diagnosis["why_fitted_layouts_are_fit"])
        self.assertIn("2.826730", diagnosis["why_held_out_fails"])
        self.assertIn("42", diagnosis["kill"])
        self.assertIn("closes", diagnosis["kill"].lower())
        self.assertIn("layout-invariant", diagnosis["next"])

    def test_the_receipt_records_the_passed_run(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertFalse(receipt["git_dirty"])
        self.assertEqual(receipt["elapsed_seconds"], 1937.272)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2192986112)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-223 - the hold panel's row from a learned vertical detector on the fitted layouts", card)
        self.assertIn("### Result: EXP-223", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp223-learned-panel-row-job.json", card)
        self.assertIn("addendum one hundred and forty-nine", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred and five)", state)
        self.assertIn("EXP-223", state)
        self.assertIn("panel-row", state)
        self.assertIn("four closed routes", state)
        self.assertIn("EXP-223", CHANGELOG.read_text(encoding="utf-8"))
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-223", path.read_text(encoding="utf-8"))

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
