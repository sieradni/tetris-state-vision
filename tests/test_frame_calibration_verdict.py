"""EXP-144's verdict, pinned so the frame split cannot be re-read as an unexplained number.

Four arms, three paired draws, both frames. One claim survived (the install convention is not the mechanism)
and two were refused (no read-out holds both frames; the mechanism is not calibration alone). These tests
hold the shipping frame, the arm definitions, the three per-seed verdicts, the numbers behind them, and the
decomposition the record now carries.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp144-frame-calibration.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-144 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_shipping_frame_and_the_mechanism_are_named_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertIn("diagnostic", bar["ships_at"])
        self.assertIn("600000+20000*s", bar["seed_definition"])
        self.assertIn("identical in every seed", bar["seed_definition"])
        self.assertIn("all three seeds", bar["aggregation"])
        self.assertEqual(bar["margin"], 0.020)

    def test_every_threshold_is_a_prior_figure_plus_the_floor(self):
        bar = load()["bar"]
        self.assertAlmostEqual(bar["own"]["base_pooled"], 0.4556379977009091, 12)
        self.assertAlmostEqual(bar["truth"]["base_pooled"], 0.5224876680530032, 12)
        self.assertAlmostEqual(bar["own"]["projection_pooled"], 0.5043896321070235, 12)
        self.assertAlmostEqual(bar["truth"]["projection_pooled"], 0.5562048133108844, 12)
        self.assertAlmostEqual(bar["prior"]["exp143_truth_own"]["0"], 0.5400303927057506, 12)
        self.assertAlmostEqual(bar["prior"]["exp143_truth_truth"]["0"], 0.47029055056277813, 12)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_the_untouched_path_and_exp143(self):
        for block, entry in load()["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_install_convention_is_excluded(self):
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["verdicts"]["standardisation_is_not_the_mechanism"], "met")
        self.assertEqual(self.report["aggregation"]["standardisation_is_not_the_mechanism"]["per_seed"],
                         {"0": True, "1": True, "2": True})
        for block in ("0", "1", "2"):
            convention = self.report["seeds"][block]["claims"]["standardisation_is_not_the_mechanism"]
            self.assertEqual(convention["own"]["pooled"], 0.0, block)
            self.assertLessEqual(abs(convention["truth"]["pooled"]), 1e-4, block)
            for frame in ("own", "truth"):
                self.assertLessEqual(abs(convention[frame]["board_median"]), 0.020, block)

    def test_no_read_out_holds_both_frames(self):
        self.assertEqual(self.report["verdicts"]["mixed_holds_both_frames"], "refused")
        self.assertEqual(self.report["aggregation"]["mixed_holds_both_frames"]["per_seed"],
                         {"0": False, "1": False, "2": False})
        self.assertEqual([round(self.report["seeds"][b]["totals"]["truth"]["mixed"], 6)
                          for b in ("0", "1", "2")], [0.536250, 0.546696, 0.538257])
        for block in ("0", "1", "2"):
            exact = self.report["seeds"][block]["totals"]["truth"]
            self.assertLess(exact["mixed_client_median"]["realmatch_fourwide"], 0.081072, block)
            self.assertEqual(exact["mixed_client_median"]["realmatch_fourwide"], 0.0, block)

    def test_the_mechanism_claim_is_refused_on_fourwide_and_the_trade(self):
        self.assertEqual(self.report["verdicts"]["mixing_is_the_mechanism"], "refused")
        self.assertEqual(self.report["aggregation"]["mixing_is_the_mechanism"]["per_seed"],
                         {"0": False, "1": False, "2": False})
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["mixing_is_the_mechanism"]
            self.assertGreaterEqual(claim["exact_pooled_gain"], 0.020, block)
            self.assertGreaterEqual(claim["exact_board_gain"], 0.020, block)
            self.assertLess(claim["exact_fourwide_gain"], 0.0, block)
            self.assertFalse(claim["clears"], block)
        losses = [self.report["seeds"][b]["claims"]["mixing_is_the_mechanism"]["shipped_pooled_loss"]
                  for b in ("0", "1", "2")]
        self.assertEqual([round(value, 6) for value in losses], [0.023912, 0.022942, 0.015902])
        self.assertGreater(losses[0], 0.020)
        self.assertGreater(losses[1], 0.020)

    def test_the_mixed_map_is_above_the_head_at_both_frames_but_unclaimable(self):
        for block in ("0", "1", "2"):
            totals = self.report["seeds"][block]["totals"]
            self.assertGreater(totals["own"]["mixed"], self.report["bar"]["own"]["base_pooled"])
            self.assertGreater(totals["truth"]["mixed"], self.report["bar"]["truth"]["base_pooled"])
        margins = [self.report["seeds"][b]["totals"]["truth"]["mixed"]
                   - self.report["bar"]["truth"]["base_pooled"] for b in ("0", "1", "2")]
        self.assertLess(sum(1 for value in margins if value >= 0.020), 3)

    def test_the_record_carries_the_decomposition_and_amends_earlier_cards(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-144 - result", cards)
        self.assertIn("(3) The standardised fit and the V-365 install are not the mechanism: met in all three",
                      cards)
        self.assertIn("(1) No shippable read-out holds both frames: refused in all three draws.", cards)
        self.assertIn("Amended by EXP-144, 2026-12-06.", cards)
        self.assertIn("Amended again by EXP-144, 2026-12-06.", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the frame split is a measured two-part mechanism", state)
        self.assertIn("runs/suite-checkpoint-r33-job.json", state)


if __name__ == "__main__":
    unittest.main()
