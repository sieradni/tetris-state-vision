"""EXP-192's verdict, pinned: the pixels carry the direction, and the per-client trade refuses them.

The input transform reads `0.606689`/`0.602261`/`0.595558` pooled at the shipped frame against the banked
`0.540030`, the row-reversed control gains `0.0207`-`0.0225` less, and `fourwide`'s granted-frame AUROC goes
`0.5797` -> `0.90`. `src/` still takes nothing, because `blueprint` loses `0.0206`-`0.0355` of its own median,
past the `0.020` trade. The kill does not fire, so the receptive-field axis stays open.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp192-input-pyramid.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-192 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_transform_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("0.5", bar["mechanism"])
        self.assertIn("local contrast normalisation", bar["mechanism"])
        self.assertIn("FLIP_TOP_BOTTOM", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)
        self.assertAlmostEqual(bar["auc"]["oriented_above"], 0.520, 12)

    def test_the_legibility_probe_is_recorded_and_both_ends_are_measured(self):
        diagnostics = load()["bar"]["diagnostics"]
        rows = diagnostics["rows"]
        self.assertEqual(diagnostics["boards"], 60)
        self.assertAlmostEqual(rows["native"], 0.4758, 4)
        self.assertAlmostEqual(rows["declared"], 0.2588, 4)
        self.assertAlmostEqual(rows["blend0.25_no_lcn"], rows["native"], 4)
        self.assertLess(rows["declared"], rows["control"])


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_the_record(self):
        for block, entry in load()["seeds"].items():
            self.assertTrue(all(entry["gates"].values()), block)
            self.assertEqual(len(entry["gates"]), 5)

    def test_three_blocks_are_merged(self):
        report = load()
        self.assertEqual(len(report["merged_from"]), 3)
        self.assertFalse(report["void"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_mechanism_is_refused_on_the_client_trade(self):
        self.assertEqual(self.report["attribution"], "input-pyramid-lifts-but-harms-a-client")
        self.assertEqual(self.report["verdicts"]["the_pyramid_beats_the_banked_read"], "refused")
        self.assertEqual(self.report["verdicts"]["the_control_does_not_lift"], "met")
        self.assertEqual(self.report["verdicts"]["composition_is_additive"], "refused")

    def test_the_candidate_clears_the_pooled_bar_in_every_seed(self):
        for block, value in (("0", 0.606689), ("1", 0.602261), ("2", 0.595558)):
            claim = self.report["seeds"][block]["claims"]["the_pyramid_beats_the_banked_read"]
            self.assertAlmostEqual(claim["pooled"], value, 6, block)
            self.assertGreaterEqual(claim["pooled"], 0.560030, block)
            self.assertTrue(claim["pooled_beats_banked"], block)

    def test_the_harmed_client_is_the_reason_and_it_is_beyond_the_trade(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["the_pyramid_beats_the_banked_read"]
            self.assertFalse(claim["no_client_harmed"], block)
            self.assertLess(claim["client_median_change_vs_banked"]["realmatch_blueprint"], -0.020, block)
            self.assertGreater(claim["client_median_change_vs_banked"]["realmatch_fourwide"], 0.10, block)
            self.assertFalse(claim["clears"], block)

    def test_the_wrong_layout_does_not_share_the_gain(self):
        for block in ("0", "1", "2"):
            control = self.report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertGreaterEqual(control["pyramid_minus_control"], 0.020, block)
            self.assertTrue(control["clears"], block)

    def test_the_unsolved_client_is_solved_and_the_composed_read_is_not(self):
        for block in ("0", "1", "2"):
            signal = self.report["seeds"][block]["signal"]["truth"]
            self.assertGreater(signal["pyramid"]["realmatch_fourwide"], 0.90, block)
            self.assertLess(signal["base"]["realmatch_fourwide"], 0.60, block)
            composition = self.report["seeds"][block]["claims"]["composition_is_additive"]
            self.assertFalse(composition["clears"], block)

    def test_nothing_is_adopted_and_the_pages_agree(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-192 - `input-pyramid-lifts-but-harms-a-client`", cards)
        self.assertIn("**The adoption rule, applied.** `src/` takes nothing", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the pixels carry the cross-client direction", state)
        self.assertIn("the input featurisation is the live axis", state)
        self.assertIn("the input featurisation is the live axis", DIRECTION.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
