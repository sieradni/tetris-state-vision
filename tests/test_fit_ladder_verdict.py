"""The fit-ladder verdicts, pinned so neither can be softened (EXP-140).

EXP-139 left one question - representation bound or fit-budget bound - and EXP-140 answered it with a
ladder: imitation is flat, transfer moves and saturates, and both pre-registered claims are refused. Two
softenings are excluded here: reading the moving transfer as a gain (it is below the claim floor and
still below the teacher), and reading the flat imitation as "needs more data".
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp140-fit-ladder.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs/CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-140 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_ladder_and_bars_are_the_ones_committed_before_the_run(self):
        bar = self.report["bar"]
        self.assertEqual(tuple(bar["ladder"]), (60, 180, 420))
        self.assertEqual(bar["corpus_ceiling"], 1000)
        self.assertEqual(bar["imitation_step_min"], 0.0)
        self.assertEqual(bar["imitation_rise_min"], 0.020)
        self.assertEqual(bar["imitation_client_rise_min"], 0.0)
        self.assertEqual(bar["transfer_slack"], 0.020)
        self.assertEqual(bar["base_pooled_f1"], 0.4556379977009091)
        self.assertEqual(bar["projection_pooled_f1"], 0.5043896321070235)
        self.assertEqual(bar["projection_board_median"], 0.455229)
        self.assertLessEqual(bar["ladder"][-1], bar["corpus_ceiling"])

    def test_the_gate_arm_reproduces_the_prior_numbers_exactly(self):
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        top = self.report["rungs"][-1]
        self.assertAlmostEqual(top["own"]["base"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(top["own"]["projection"], 0.5043896321070235, places=12)
        self.assertAlmostEqual(top["own"]["projection_board_median"], 0.455229, places=6)


class ClaimOneTests(unittest.TestCase):
    """Scaling does not lift imitation: the cap is the read-out's form."""

    def setUp(self):
        self.report = load()
        self.claim = self.report["claims"]["imitation_scaling"]

    def test_the_curve_is_flat_and_the_verdict_is_mechanical(self):
        checks = self.claim["checks"]
        self.assertLess(checks["total_rise"], 0.020)
        self.assertLess(checks["total_rise"], 0.010)
        self.assertFalse(checks["monotone"])
        self.assertFalse(checks["client_rises_positive"])
        holds = (checks["monotone"] and checks["rise_clears_floor"]
                 and checks["client_rises_positive"])
        self.assertEqual(self.claim["verdict"], "scales" if holds else "refused")
        self.assertEqual(self.claim["verdict"], "refused")

    def test_seven_times_the_boards_move_imitation_by_two_thousandths(self):
        # Corrected by V-365/V-366: the curve is `0.94`, not the `0.685` the defect produced.
        ladder = self.claim["checks"]["imitation_ladder"]
        self.assertEqual(len(ladder), 3)
        self.assertAlmostEqual(max(ladder)-min(ladder), 0.002175, places=5)
        self.assertGreater(ladder[0], 0.94)
        self.assertLess(ladder[-1], 0.95)


class ClaimTwoTests(unittest.TestCase):
    """Transfer moved with data, so the "does not rescue" claim is refused as written."""

    def setUp(self):
        self.report = load()
        self.claim = self.report["claims"]["transfer"]

    def test_the_claim_is_refused_by_its_own_baseline_bar(self):
        checks = self.claim["checks"]
        self.assertFalse(checks["pooled_below_baseline"])
        holds = (checks["pooled_below_projection_by_slack"] and checks["pooled_below_baseline"]
                 and checks["top_board_median_below_projection"]
                 and checks["top_client_medians_below_projection"]
                 and checks["top_truth_frame_below_projection"])
        self.assertEqual(self.claim["verdict"], "not-rescued" if holds else "rescued")
        self.assertEqual(self.claim["verdict"], "rescued")

    def test_the_teacher_is_still_above_every_rung_but_no_longer_by_the_slack(self):
        checks, bar = self.claim["checks"], self.report["bar"]
        for value in checks["pooled_by_rung"]:
            self.assertLess(value, bar["projection_pooled_f1"])
        self.assertGreater(min(checks["pooled_by_rung"]), 0.48)
        self.assertFalse(checks["pooled_below_projection_by_slack"])
        # Corrected, the `0.439292` board median is inside the slack of the projection's `0.455229`:
        # below the teacher, above the teacher-minus-slack, and the truth frame still below both.
        self.assertFalse(checks["top_board_median_below_projection"])
        self.assertLess(self.report["rungs"][-1]["own"]["student_board_median"],
                        self.report["rungs"][-1]["own"]["projection_board_median"])
        self.assertTrue(checks["top_truth_frame_below_projection"])

    def test_the_top_rungs_clear_the_floor_over_the_shipped_head_and_not_the_teacher(self):
        # Corrected: `+0.030486` at `540` boards is a claimable gain over the shipped read, and still
        # `0.018266` below the projection it was fitted against.
        rungs = self.report["rungs"]
        mid = rungs[1]["own"]
        self.assertAlmostEqual(mid["student"]-mid["base"], 0.030486, 5)
        self.assertGreater(mid["student"], mid["base"]+0.020)
        self.assertLess(mid["student"], mid["projection"])
        self.assertLess(rungs[-1]["own"]["student"], rungs[-1]["own"]["projection"])

    def test_the_control_clears_the_shipped_head_at_every_budget(self):
        control = self.claim["checks"]["control_pooled_by_rung"]
        self.assertEqual(len(control), 3)
        for value in control:
            self.assertGreater(value, self.report["bar"]["base_pooled_f1"]+0.020)
        self.assertLess(max(control)-min(control), 0.01)
        self.assertGreater(control[1], self.report["bar"]["projection_pooled_f1"])


class RecordedVerdictTests(unittest.TestCase):
    def test_the_card_and_the_state_page_carry_both_refusals(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("both claims are refused", cards)
        self.assertIn("Amended by EXP-140, not overwritten", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("EXP-140", state)
        self.assertIn("Imitation is capped by the read-out's form", state)


if __name__ == "__main__":
    unittest.main()
