"""EXP-145's verdict, pinned so `fourwide`'s exact-frame zero cannot be re-read as a data limit.

The feature-limit hypothesis was refused (the signal is there), the fit-limit hypothesis was met against an
own-row bound of `0.955133`, and the deployable margin-restricted repair was refused because it spends the
shipped-frame gain. These tests hold the attribution, the numbers behind it, and the in-place correction to
EXP-144 that says the zero is a cross-client transfer failure rather than unusable pixels.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp145-fourwide-limit.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-145 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_hypothesis_pair_and_the_frame_are_fixed(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertAlmostEqual(bar["auc"]["no_signal_below"], 0.520, 12)
        self.assertAlmostEqual(bar["client_bar"]["realmatch_fourwide"], 0.081072, 12)
        self.assertEqual(bar["seeds"], [0, 1, 2])
        self.assertIn("all three seeds", bar["aggregation"])
        self.assertIn("600000+20000*s", bar["seed_definition"])

    def test_the_signal_and_the_bound_are_prior_record_anchors(self):
        bar = load()["bar"]
        self.assertAlmostEqual(bar["prior"]["exp136_auroc"]["realmatch_fourwide"], 0.598, 12)
        self.assertAlmostEqual(bar["prior"]["exp144_mixed_truth"]["0"], 0.5362502459639557, 12)
        self.assertEqual(bar["prior"]["exp144_mixed_exact_fourdwide"]["0"], 0.0)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_and_exp144(self):
        for block, entry in load()["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_zero_is_attributed_to_the_fit(self):
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["attribution"], "fit-limit")
        self.assertEqual(self.report["verdicts"]["feature_limit_h1"], "refused")
        self.assertEqual(self.report["verdicts"]["fit_limit_h2"], "met")
        self.assertEqual(self.report["verdicts"]["margin_restricted_fit_recovers"], "refused")
        self.assertEqual(self.report["aggregation"]["fit_limit_h2"]["per_seed"],
                         {"0": True, "1": True, "2": True})

    def test_the_feature_limit_is_refused_on_measured_signal(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["feature_limit_h1"]
            self.assertGreater(claim["fourwide_exact_head_auroc"], 0.520, block)
            self.assertAlmostEqual(claim["fourwide_exact_head_auroc"], 0.5797, 3)
            self.assertFalse(claim["below_chance_plus_floor"], block)
            signal = self.report["seeds"][block]["signal"]["truth"]["head"]
            self.assertAlmostEqual(signal["auroc"]["realmatch_fourwide"], 0.5797, 3)
            self.assertGreater(signal["separation"]["realmatch_fourwide"], 1.0)
            self.assertLess(signal["separation"]["realmatch_fourwide"],
                            signal["separation"]["realmatch_fourtris"])

    def test_the_fit_limit_holds_against_the_own_row_bound(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["fit_limit_h2"]
            self.assertGreater(claim["fourwide_exact_oracle_pooled"], 0.90, block)
            self.assertGreater(claim["fourwide_exact_oracle_board_median"], 0.90, block)
            self.assertTrue(claim["clears"], block)
            oracle = self.report["seeds"][block]["oracle"]["truth"]
            self.assertGreater(oracle["realmatch_fourwide"]["pooled"], 0.90)
            self.assertGreater(oracle["realmatch_fourtris"]["pooled"], 0.90)
            self.assertGreater(oracle["realmatch_blueprint"]["pooled"], 0.90)

    def test_the_zero_is_an_inverted_direction_not_a_collapse(self):
        values = []
        for block in ("0", "1", "2"):
            mixed = self.report["seeds"][block]["signal"]["truth"]["mixed"]
            self.assertLess(mixed["auroc"]["realmatch_fourwide"], 0.5, block)
            values.append(mixed["auroc"]["realmatch_fourwide"])
            self.assertGreater(mixed["auroc"]["realmatch_fourtris"], 0.99)
            self.assertGreater(mixed["auroc"]["realmatch_blueprint"], 0.99)
            self.assertGreater(mixed["separation"]["realmatch_fourwide"], 1.0)
        self.assertEqual([round(value, 6) for value in values], [0.186050, 0.175564, 0.173580])

    def test_the_deployable_repair_is_refused_on_the_shipped_frame_trade(self):
        pooled = [self.report["seeds"][b]["claims"]["margin_restricted_fit_recovers"][
            "fourwide_exact_pooled"] for b in ("0", "1", "2")]
        self.assertEqual([round(value, 6) for value in pooled], [0.183234, 0.276779, 0.212177])
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["margin_restricted_fit_recovers"]
            self.assertGreater(claim["fourwide_exact_pooled"], 0.020, block)
            self.assertGreater(claim["fourwide_exact_board_median"], 0.020, block)
            self.assertGreater(claim["shipped_pooled_loss"], 0.020, block)
            self.assertFalse(claim["shipped_arm_still_clears"]["clears"], block)
            self.assertLess(self.report["seeds"][block]["totals"]["own"]["focused"], 0.475638, block)

    def test_the_record_attributes_the_zero_and_corrects_exp144(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-145 - result", cards)
        self.assertIn("**(2) A fit limit: met in all three draws.**", cards)
        self.assertIn("**(1) Not a feature limit: refused in all three draws.**", cards)
        self.assertIn("Amended by EXP-145, 2026-12-06 - the \"unrecoverable `fourwide` data part\" above is",
                      cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("fit limit, and the fit's direction is inverted", state)
        self.assertIn("runs/suite-checkpoint-r34-job.json", state)


if __name__ == "__main__":
    unittest.main()
