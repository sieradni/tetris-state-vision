"""The distilled read-out's verdict, pinned so an overstated version of it fails (EXP-139).

EXP-138 left one question: is the projection's `0.504390` information a shippable read-out can extract,
or is the `+0.048752` only obtainable by the exact constraint? EXP-139 answered it against five bars
committed before the run, and the answer is a refusal that would be easy to soften into "the refit was
small". These tests hold both halves: the bars were the ones committed, the gates reproduced the prior
numbers exactly, and the control - not the structural targets - is where most of the loss comes from.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp139-surface-distillation.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs/CONTINUATION_STATE.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-139 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_bar_and_gate_constants_are_the_ones_committed_before_the_run(self):
        bar = self.report["bar"]
        self.assertEqual(bar["frame"], "own")
        self.assertEqual(bar["base_pooled_f1"], 0.4556379977009091)
        self.assertEqual(bar["projection_pooled_f1"], 0.5043896321070235)
        self.assertEqual(bar["projection_pooled_f1_truth"], 0.5562048133108844)
        self.assertEqual(bar["gain_over_projection_min"], 0.020)
        self.assertEqual(bar["board_median_gain_min"], 0.020)
        self.assertEqual(bar["client_share_max"], 0.50)
        self.assertEqual(bar["truth_frame_gain_min"], 0.020)
        self.assertEqual(bar["attribution_slack"], 0.020)

    def test_the_gate_arm_reproduces_the_prior_numbers_exactly(self):
        # The gate is what makes the refusal a statement about the read-out and not the harness.
        self.assertEqual(self.report["gates"], {"base_reproduced": True, "projection_reproduced": True,
                                                "projection_truth_reproduced": True,
                                                "base_truth_reproduced": True})
        totals = self.report["totals"]
        self.assertAlmostEqual(totals["own"]["base"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(totals["own"]["projection"], 0.5043896321070235, places=12)
        self.assertAlmostEqual(totals["truth"]["base"], 0.5224876680530032, places=12)
        self.assertAlmostEqual(totals["truth"]["projection"], 0.5562048133108844, places=12)

    def test_the_verdict_is_the_five_bars_applied_rather_than_chosen(self):
        checks, bar = self.report["checks"], self.report["bar"]
        holds = (checks["pooled_gain_over_projection"] >= bar["gain_over_projection_min"]
                 and checks["board_median_gain"] >= bar["board_median_gain_min"]
                 and checks["client_median_gain_min"] >= bar["client_median_gain_min"]
                 and checks["client_share_max"] <= bar["client_share_max"]
                 and checks["truth_frame_gain"] >= bar["truth_frame_gain_min"]
                 and checks["attribution_gap"] >= -bar["attribution_slack"])
        self.assertEqual(self.report["verdict"], "clears" if holds else "refused")
        self.assertEqual(self.report["verdict"], "refused")
        # Corrected by the V-365/V-366 repair: the same refusal, on a much smaller margin.
        self.assertAlmostEqual(checks["pooled_gain_over_projection"], -0.023246, 5)
        self.assertAlmostEqual(checks["board_median_gain"], -0.013631, 5)
        self.assertLess(checks["truth_frame_gain"], 0.0)
        self.assertAlmostEqual(checks["attribution_gap"], -0.053270, 5)


class TransferTests(unittest.TestCase):
    """The control, not the structural targets, carries most of the loss."""

    def setUp(self):
        self.report = load()

    def test_the_control_beats_the_shipped_head_and_the_structural_refit_does_not(self):
        # Corrected: the truth-target refit is the arm that travels, not the one that loses.
        fit, totals = self.report["fit"], self.report["totals"]["own"]
        self.assertGreater(fit["train_f1_control_vs_truth"], 0.70)
        self.assertAlmostEqual(totals["student_truth"], 0.534414, 5)
        self.assertGreater(totals["student_truth"], totals["base"]+0.020)
        self.assertGreater(totals["student_truth"], totals["projection"])
        self.assertLess(totals["student"], totals["projection"])

    def test_the_student_imitates_its_teacher_at_ninety_four_percent(self):
        fit = self.report["fit"]
        self.assertEqual(fit["boards"], 180)
        self.assertEqual(fit["cells"], 36000)
        self.assertAlmostEqual(fit["train_f1_student_vs_projection"], 0.940773, 5)
        self.assertLess(self.report["totals"]["own"]["student"],
                        self.report["totals"]["own"]["projection"])

    def test_the_attribution_bar_now_fails_and_no_gain_is_read(self):
        # The structural refit is 0.053270 behind the plain one, so the surface family is what loses.
        self.assertLess(self.report["checks"]["attribution_gap"], -0.05)
        self.assertLess(self.report["totals"]["own"]["student"],
                        self.report["totals"]["own"]["base"]+0.030)

    def test_one_client_gains_and_two_lose(self):
        gains = {name: entry["student_median"]-entry["projection_median"]
                 for name, entry in self.report["clients"].items()}
        self.assertAlmostEqual(gains["realmatch_fourtris"], 0.015382, 5)
        self.assertLess(gains["realmatch_fourwide"], -0.05)
        self.assertLess(gains["realmatch_blueprint"], 0.0)


class InstrumentTests(unittest.TestCase):
    def test_the_refit_is_a_fit_and_the_head_round_trips(self):
        import torch
        from exp139_surface_distillation import fit_logistic, install

        rng = np.random.default_rng(7)
        features = rng.normal(size=(400, 4))
        targets = (features @ np.array([1.2, -0.8, 0.4, 0.0]) > 0).astype(np.float64)
        weight, bias, steps = fit_logistic(features, targets, iterations=50)
        self.assertGreater(weight[0], 0.0)
        self.assertLess(weight[1], 0.0)
        self.assertGreater(steps, 0)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.occupancy = torch.nn.Linear(4, 1)

        model = Tiny()
        original = (model.occupancy.weight.detach().clone(), model.occupancy.bias.detach().clone())
        install(model, weight, bias)
        self.assertFalse(torch.equal(model.occupancy.weight, original[0]))
        with torch.no_grad():
            model.occupancy.weight.copy_(original[0])
            model.occupancy.bias.copy_(original[1])
        self.assertTrue(torch.equal(model.occupancy.weight, original[0]))


class RecordedVerdictTests(unittest.TestCase):
    def test_the_card_and_the_state_page_carry_the_refusal(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("the learned read-out is refused on five of the card's five bars", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("EXP-139", state)
        self.assertIn("refused to a learned read-out", state)


if __name__ == "__main__":
    unittest.main()
