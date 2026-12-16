"""Guards and verdict pins for EXP-218 gated dual-frame heads."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp218-gated-dual.json"
RECEIPT = ROOT / "runs" / "exp218-gated-dual-attempt3-job.json"
SOURCE = ROOT / "scripts" / "exp218_gated_dual.py"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
CHANGELOG = ROOT / "CHANGELOG.md"
BUG_LOG = ROOT / "docs" / "BUG_LOG.md"
HEAD = "4b4c298b8a8df4c318f2e84f76971e110276feb1"
ATTR = "gated-dual-head-no-rotation-gain"
FIGURES = (
    "0.950936", "0.971525", "0.969920",
    "0.018027", "0.017391", "0.007111",
    "0.932909", "0.954134", "0.962809",
    "0.923899", "0.941575", "0.967119",
    "0.722898", "0.882885", "0.706661",
    "0.597431", "0.282768", "0.609275",
    "0.765227", "0.859919", "0.688818",
    "0.652865", "0.265550", "0.639462",
    "0.760059", "0.842468", "0.684315",
    "0.225122", "0.261093", "0.234896",
    "0.332230", "0.447308", "0.466107",
    "0.366185", "0.467142", "0.473232",
    "0.954885", "0.960769", "0.931783",
    "0.973913", "0.980495", "0.958998",
    "0.977865", "0.993158", "0.971727",
    "0.943359", "0.949719", "0.860187", "0.877527",
)


class ReportAndSourceTests(unittest.TestCase):
    def test_the_source_keeps_the_gated_mechanism_and_mask_fix(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("ROTATION_DEG = 8.0", source)
        self.assertIn("AUG_SEED = 215000", source)
        self.assertIn("GATE_SEED = 218000", source)
        self.assertIn("GATE_SMALL_DEG = 2.0", source)
        self.assertIn("class GateNet", source)
        self.assertIn("def train_gate_net", source)
        self.assertIn("torch.where((fit_gate > 0)[:, None, None], fit_rotated, fit_baseline)", source)
        self.assertIn("torch.where((gate_logits > 0)[:, None, None], rotated_frames, baseline_frames)", source)
        self.assertIn("def predict_gate", source)
        self.assertIn("arm_geos[arm][k]", source)
        self.assertNotIn("geos[0][k]", source)

    def test_the_report_keeps_the_measured_verdict_and_diagnosis(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["experiment"], "EXP-218")
        self.assertFalse(report["void"])
        self.assertTrue(report["kill_fired"])
        self.assertEqual(report["attribution"], ATTR)
        self.assertTrue(all(all(block["gates"].values()) for block in report["seeds"].values()))
        verdicts = report["verdicts"]
        self.assertEqual(verdicts["the_gated_dual_head_closes_the_rotation_gap"], "refused")
        self.assertEqual(verdicts["the_clean_population_is_kept"], "met")
        self.assertEqual(verdicts["the_geometry_variants_hold"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["the_frame_error_is_kept_on_clean_boards"], "met")
        kills = {seed: report["seeds"][seed]["kill"]["rotate_plus5_below"] for seed in ("0", "1", "2")}
        self.assertEqual(kills, {"0": True, "1": False, "2": True})
        self.assertFalse(report["seeds"]["0"]["claims"]["the_geometry_variants_hold"]["clears"])
        self.assertTrue(report["seeds"]["1"]["claims"]["the_gated_dual_head_closes_the_rotation_gap"]["clears"])
        diagnosis = report["diagnosis"]
        self.assertEqual(diagnosis["verdict"], "gate-under-routes-large-rotations")
        self.assertEqual(diagnosis["routing_accuracy"]["clean_routed_rotated_share"], [0.0, 0.0, 0.0])
        self.assertEqual(diagnosis["routing_accuracy"]["rotate_plus2_routed_share"], [0.0, 0.0, 0.0])
        self.assertEqual(diagnosis["head_routing_counts"]["decision_boards"], 120)
        self.assertEqual(diagnosis["head_routing_counts"]["client_rotate_+5_routed_rotated_boards"], [30, 64, 0])
        self.assertEqual([round(x, 6) for x in diagnosis["routing_accuracy"]["rotate_plus5_routed_share"]], [0.25, 0.533333, 0.0])
        self.assertEqual([round(x, 6) for x in diagnosis["routing_accuracy"]["rotate_minus5_routed_share"]], [0.408333, 0.533333, 0.016667])
        self.assertIn("0.533333", diagnosis["why_rotation_gap_persists"])
        self.assertIn("router", diagnosis["why_rotation_gap_persists"])
        self.assertIn("not the binding term", diagnosis["rotated_head_residual"])
        self.assertIn("absent", diagnosis["fit_crop_scale"])
        self.assertIn("paired crops", diagnosis["fit_crop_scale"])
        self.assertIn("ground closes", diagnosis["kill"])
        self.assertIn("teacher-anchored", diagnosis["next"])

    def test_the_receipt_records_the_clean_rerun(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 5009.862)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4195078144)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        failed = json.loads((ROOT / "runs" / "exp218-gated-dual-attempt1-job.json").read_text(encoding="utf-8"))
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["exit_code"], 1)
        self.assertEqual(failed["git_head"], "652745959e2eebaf0461a18881a31884dc2ee2cb")
        refused = json.loads((ROOT / "runs" / "exp218-gated-dual-attempt2-job.json").read_text(encoding="utf-8"))
        self.assertEqual(refused["status"], "underpriced")
        self.assertEqual(refused["exit_code"], 126)
        self.assertIn("V-430", BUG_LOG.read_text(encoding="utf-8"))
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("### Result: EXP-218", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp218-gated-dual-attempt3-job.json", card)
        self.assertIn("EXP-218", CHANGELOG.read_text(encoding="utf-8"))

    def test_the_next_card_is_preregistered(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-219 - teacher-anchored rotation-augmented frame head", card)
        self.assertIn("scripts/exp219_teacher_anchored_rotation.py", card)
        self.assertTrue((ROOT / "scripts" / "exp219_teacher_anchored_rotation.py").exists())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-four",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(one hundred)", state)
        self.assertIn("EXP-218", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG):
            self.assertIn("EXP-218", path.read_text(encoding="utf-8"))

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
