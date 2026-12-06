"""EXP-142's verdict, pinned so a softened version of it fails.

The card made the corrected record's best deployable read - a cell-only refit of the published head
against corpus truth - answer to bars written before its run. One claim was met and one refused on a
single client; these tests hold both, the six gates, the per-client table and the cross-frame reversal
that the record must not quietly drop.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp142-truth-refit.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-142 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def test_every_bar_is_prior_record_plus_the_floor(self):
        bar = load()["bar"]
        self.assertEqual(bar["margin"], 0.020)
        self.assertAlmostEqual(bar["baseline_pooled_min"], 0.4556379977009091+0.020, delta=1e-5)
        self.assertAlmostEqual(bar["baseline_board_median_min"], bar["base_board_median"]+0.020, 5)
        self.assertAlmostEqual(bar["projection_pooled_min"], 0.5043896321070235+0.020, delta=1e-5)
        self.assertAlmostEqual(bar["projection_board_median_min"], bar["projection_board_median"]+0.020, 5)
        self.assertAlmostEqual(bar["prior_truth_refit"], 0.5400303927057506, 9)
        self.assertAlmostEqual(bar["prior_structural_refit"], 0.4861244019138756, 9)

    def test_the_gate_arm_covers_the_shipped_path_the_projection_and_both_refits(self):
        gates = load()["gates"]
        self.assertEqual(gates, {"base_reproduced": True, "projection_reproduced": True,
                                 "projection_truth_reproduced": True, "base_truth_reproduced": True,
                                 "truth_refit_reproduced": True, "structural_refit_reproduced": True})
        totals = load()["totals"]
        self.assertAlmostEqual(totals["own"]["base"], 0.4556379977009091, 12)
        self.assertAlmostEqual(totals["own"]["projection"], 0.5043896321070235, 12)


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_baseline_claim_is_met_on_all_three_statistics(self):
        claim = self.report["claims"]["beats_baseline"]
        self.assertEqual(claim["verdict"], "met")
        checks = claim["checks"]
        self.assertTrue(checks["pooled_clears"])
        self.assertTrue(checks["board_median_clears"])
        self.assertTrue(checks["client_medians_clear"])
        self.assertAlmostEqual(checks["pooled"], 0.540030, 6)
        self.assertAlmostEqual(checks["board_median"], 0.616516, 6)
        self.assertGreater(checks["pooled"], 0.475638)
        for name, median in checks["client_medians"].items():
            self.assertGreater(median, 0.0, name)

    def test_the_projection_claim_is_refused_on_fourwide_alone(self):
        claim = self.report["claims"]["beats_projection"]
        self.assertEqual(claim["verdict"], "refused")
        checks = claim["checks"]
        self.assertTrue(checks["pooled_clears"])
        self.assertTrue(checks["board_median_clears"])
        self.assertFalse(checks["client_medians_clear"])
        self.assertAlmostEqual(checks["client_medians"]["realmatch_fourwide"], 0.401248, 6)
        self.assertLess(checks["client_medians"]["realmatch_fourwide"], 0.404819+0.020)

    def test_the_frames_reverse_and_the_reversal_is_recorded(self):
        totals = self.report["totals"]
        self.assertAlmostEqual(totals["own"]["truth"], 0.540030, 6)
        self.assertAlmostEqual(totals["truth"]["truth"], 0.470291, 6)
        self.assertLess(totals["truth"]["truth"], totals["truth"]["base"])
        self.assertGreater(totals["truth"]["structural"], totals["truth"]["base"])
        self.assertGreater(totals["own"]["truth"], totals["own"]["structural"])

    def test_the_record_states_the_verdicts_and_the_seed_limit(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-142 - result", cards)
        self.assertIn("Claim 1 is met", cards)
        self.assertIn("Claim 2 is refused", cards)
        self.assertIn("three-seed paired block", cards)
        self.assertIn("Amended by EXP-142", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the truth-target refit survives its own bars", state)
        self.assertIn("runs/suite-checkpoint-r28-job.json", state)


if __name__ == "__main__":
    unittest.main()
