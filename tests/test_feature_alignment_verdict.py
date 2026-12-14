"""EXP-188's verdict, pinned: the inversion is not a feature-moment shift, and the gain is real.

The label-free second-order alignment takes the shipped read `0.455638` to `0.512253`/`0.516568`/`0.515912`
pooled at the shipped frame and `0.073`-`0.082` past its own wrong-statistics control, while the inverted
client's granted-frame AUROC moves only `0.186`-class to `0.305`-class and stays below chance. The first-order
arm reproduces that AUROC exactly, because one constant per client cannot reorder cells - so the gain the
shipped frame sees is the covariance term and not the level.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp188-feature-alignment.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-188 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_arms_and_the_orders_are_fixed_before_the_run(self):
        bar = load()["bar"]
        for arm in ("mean", "coral", "coral_swapped"):
            self.assertIn(arm, bar["alignments"])
        self.assertIn("`mu_S`", bar["source_statistics"])
        self.assertAlmostEqual(bar["margin"], 0.020, 12)
        self.assertAlmostEqual(bar["auc"]["oriented_above"], 0.520, 12)
        self.assertIn("all three seeds", bar["aggregation"])

    def test_the_population_is_the_committed_one(self):
        population = load()["population"]
        self.assertEqual(population["held_out_boards"], 120)
        self.assertEqual(population["fit_boards_per_client"], 180)
        self.assertEqual(population["seeds"], [0, 1, 2])


class GateTests(unittest.TestCase):
    def test_every_block_reproduces_the_record_before_any_alignment(self):
        for block, entry in load()["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))

    def test_the_blocks_are_three_and_merged(self):
        report = load()
        self.assertEqual(len(report["merged_from"]), 3)
        self.assertEqual(sorted(report["seeds"]), ["0", "1", "2"])
        self.assertFalse(report["void"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_mechanism_claim_is_refused_and_the_kill_does_not_fire(self):
        self.assertEqual(self.report["attribution"], "alignment-fails")
        self.assertEqual(self.report["verdicts"]["realignment_recovers_the_inverted_client"], "refused")
        self.assertEqual(self.report["verdicts"]["realignment_lifts_the_shipped_read"], "met")
        self.assertEqual(self.report["verdicts"]["the_control_does_not_lift"], "met")
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["realignment_recovers_the_inverted_client"]
            self.assertLess(claim["fourwide_exact_auroc"], 0.520, block)
            self.assertGreater(claim["fourwide_exact_auroc"], claim["unadapted_auroc"], block)

    def test_the_first_order_arm_cannot_move_a_ranking(self):
        for block in ("0", "1", "2"):
            signal = self.report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["mean"]["realmatch_fourwide"],
                                   signal["mixed"]["realmatch_fourwide"], 6, block)
            self.assertLess(signal["mixed"]["realmatch_fourwide"], 0.20, block)
            self.assertGreater(signal["coral"]["realmatch_fourwide"],
                               signal["mixed"]["realmatch_fourwide"] + 0.10, block)

    def test_the_shipped_gain_is_the_covariance_term_and_beats_its_control(self):
        report = self.report
        for block, value in (("0", 0.512253), ("1", 0.516568), ("2", 0.515912)):
            own = report["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["coral"], value, 6, block)
            self.assertGreater(own["coral"], 0.475638, block)
            self.assertLess(own["mean"], 0.455638, block)
            self.assertGreaterEqual(own["coral"] - own["coral_swapped"], 0.020, block)
        self.assertEqual(report["control"]["met"], True)

    def test_the_card_rule_is_the_registered_one(self):
        rule = self.report["claims_by_the_card_rule"]
        for block in ("0", "1", "2"):
            self.assertTrue(rule[block]["pooled_clears"], block)
            self.assertTrue(rule[block]["board_median_clears"], block)
            self.assertTrue(rule[block]["no_client_harmed"], block)
            self.assertTrue(rule[block]["clears"], block)
            self.assertEqual(self.report["aggregation"]["realignment_lifts_the_shipped_read"]
                             ["coded_stricter"][block], False, block)

    def test_the_arm_is_seed_stable_and_not_adopted(self):
        self.assertLess(self.report["spread"]["own_coral_pooled"]["spread"], 0.010)
        self.assertLess(self.report["spread"]["truth_mean_pooled"]["spread"], 0.002)
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-188 - `alignment-fails` on the mechanism", cards)
        self.assertIn("what is left of that client's defect is in the feature map", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("EXP-188", state)


if __name__ == "__main__":
    unittest.main()
