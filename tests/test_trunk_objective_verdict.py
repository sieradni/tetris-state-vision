"""EXP-190's verdict, pinned: the trunk's objective does not carry the cross-client direction.

The paired-render consistency term reads `0.473278`/`0.491511`/`0.462503` pooled, loses to its own
wrong-pairing control, and collapses the one held-out client the read never solved (`fourwide`
`0.0143`-`0.0150` a board, granted-frame AUROC `0.068760`-`0.085217`). The card's kill clause fires and
nothing is adopted. The measured cause is that the features already agree across clients (cosine
`0.9959`), so the term had almost nothing to move.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp190-trunk-objective.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-190 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_objective_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        for key in ("mechanism", "control", "trunk_training", "ships_at", "aggregation"):
            self.assertIn(key, bar, key)
        self.assertIn("cos", bar["mechanism"])
        self.assertIn("t+1", bar["control"])
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)
        self.assertAlmostEqual(bar["auc"]["oriented_above"], 0.520, 12)

    def test_the_population_is_the_committed_one(self):
        population = load()["population"]
        self.assertEqual(population["held_out_boards"], 120)
        self.assertEqual(population["fit_boards_per_client"], 180)
        self.assertEqual(population["seeds"], [0, 1, 2])


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_the_record(self):
        for block, entry in load()["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))

    def test_three_blocks_are_merged(self):
        report = load()
        self.assertEqual(len(report["merged_from"]), 3)
        self.assertFalse(report["void"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_mechanism_is_refused_and_the_kill_fires(self):
        self.assertEqual(self.report["attribution"], "trunk-objective-fails")
        verdicts = self.report["verdicts"]
        for name in ("the_trunk_beats_the_banked_read", "the_control_does_not_lift",
                     "composition_is_additive"):
            self.assertEqual(verdicts[name], "refused", name)

    def test_the_candidate_loses_to_its_own_control(self):
        for block, value in (("0", -0.024356), ("1", -0.024044), ("2", -0.027393)):
            claim = self.report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertAlmostEqual(claim["trunk_minus_control"], value, 6, block)

    def test_fourwide_collapses_while_the_board_median_rises(self):
        for block in ("0", "1", "2"):
            own = self.report["seeds"][block]["totals"]["own"]
            self.assertLess(own["trunk_client_median"]["realmatch_fourwide"], 0.020, block)
            self.assertGreater(own["trunk_board_median"], 0.80, block)
            self.assertLess(self.report["seeds"][block]["signal"]["truth"]["trunk"]["realmatch_fourwide"],
                            0.5, block)

    def test_the_feature_pairing_barely_moved(self):
        trunks = self.report["trunks"]
        self.assertLess(trunks["candidate"]["disagreement_first"], 0.005)
        self.assertLess(trunks["candidate"]["disagreement_last"], 0.020)

    def test_nothing_is_adopted_and_the_pages_agree(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-190 - `trunk-objective-fails`", cards)
        self.assertIn("**The adoption rule, applied.** `src/` takes nothing", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the trunk's objective does not carry the direction", state)
        self.assertIn("does not carry the direction either", state)


if __name__ == "__main__":
    unittest.main()
