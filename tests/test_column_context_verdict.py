"""EXP-141's verdict, pinned so a softened version of it fails.

The card asked whether giving the refit its column's context lifts the imitation cap, and whether a lift
moves cross-client transfer. The answer is refused twice: the offset lifts imitation `+0.014107` against a
`0.020` floor, and it *costs* `0.046856` of held-out F1. It also carried the programme's own correction -
its gate refused the first execution and exposed V-365/V-366 - so these tests hold the corrected reference
constants as well as the verdicts.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp141-column-context.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-141 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def setUp(self):
        self.bar = load()["bar"]

    def test_the_bars_are_prior_record_plus_the_claim_floor(self):
        bar = self.bar
        self.assertAlmostEqual(bar["transfer_pooled_min"], bar["base_pooled_f1"]+bar["transfer_margin"],
                               delta=1e-5)
        self.assertAlmostEqual(bar["transfer_board_median_min"], 0.398020+0.020, 12)
        self.assertAlmostEqual(bar["transfer_truth_min"], bar["base_pooled_f1_truth"]+0.020,
                               delta=1e-5)
        self.assertAlmostEqual(bar["imitation_bar"], bar["cell_imitation"]+bar["imitation_rise_min"], 12)
        self.assertAlmostEqual(bar["cell_imitation"], 0.9396506146314406, 12)
        self.assertEqual(bar["transfer_client_median_min"],
                         {"realmatch_fourtris": 0.460476, "realmatch_fourwide": 0.369613,
                          "realmatch_blueprint": 0.523012})

    def test_the_corrected_reference_is_the_one_the_gate_used(self):
        report = load()
        self.assertEqual(report["gates"], {"base_reproduced": True, "projection_reproduced": True,
                                           "projection_truth_reproduced": True, "base_truth_reproduced": True,
                                           "cell_view_reproduces_exp140": True})
        self.assertAlmostEqual(report["totals"]["own"]["cell_teacher"], 0.4861244019138756, 6)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_cap_claim_is_refused_below_the_floor(self):
        checks = self.report["claims"]["imitation_cap"]["checks"]
        self.assertEqual(self.report["claims"]["imitation_cap"]["verdict"], "refused")
        self.assertFalse(checks["rise_clears_floor"])
        self.assertFalse(checks["client_rises_clear_floor"])
        self.assertLess(checks["rise"], 0.020)
        self.assertAlmostEqual(checks["rise"], 0.014107, 6)
        self.assertTrue(all(rise > 0 for rise in checks["client_rises"].values()))

    def test_the_transfer_claim_is_refused_and_the_view_loses(self):
        checks = self.report["claims"]["transfer"]["checks"]
        self.assertEqual(self.report["claims"]["transfer"]["verdict"], "refused")
        for name in ("pooled_clears_baseline", "board_median_clears", "client_medians_clear",
                     "attribution_holds"):
            self.assertFalse(checks[name], name)
        self.assertAlmostEqual(checks["attribution_gap"], -0.046856, 5)
        self.assertLess(checks["pooled"], checks["pooled"]*0+0.4556379977009091)

    def test_the_control_separates_targets_from_clients(self):
        totals = self.report["totals"]
        self.assertAlmostEqual(totals["own"]["cell_control"], 0.540030, 6)
        self.assertAlmostEqual(totals["own"]["column_control"], 0.497994, 6)
        self.assertLess(totals["own"]["column_teacher"], totals["own"]["cell_teacher"])

    def test_the_record_states_both_refusals_and_the_defects(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-141 - result", cards)
        self.assertIn("Claim 1 is refused", cards)
        self.assertIn("Claim 2 is refused", cards)
        self.assertIn("Amended by EXP-141 (V-365/V-366)", cards)
        bugs = BUGS.read_text(encoding="utf-8")
        self.assertIn("## V-365", bugs)
        self.assertIn("## V-366", bugs)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("The refit was reading cells it had not been fitted on", state)
        self.assertIn("runs/suite-checkpoint-r23-job.json", state)


if __name__ == "__main__":
    unittest.main()
