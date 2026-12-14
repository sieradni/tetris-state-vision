"""EXP-191's verdict, pinned: a wider field of view buys a fit inside a client and no transfer.

The context stage reads `0.491655`/`0.494227`/`0.513775` pooled against `0.455638` shipped and
`0.540030` banked, loses to its own column-major control in two of three seeds, and leaves the
unsolved client unsolved at `0.310`-`0.331` a board with its AUROC at `0.2550`-`0.3726` - the record's
highest for that client and still below chance. The measured cause is redundancy: the correct
neighbourhood and the column-major one fit the same training rows within `0.004` BCE.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp191-cell-context.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-191 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_stage_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        for key in ("mechanism", "control", "ships_at", "aggregation", "shape"):
            self.assertIn(key, bar, key)
        self.assertIn("mean_{|d|=1}", bar["mechanism"])
        self.assertIn("column-major", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 192*64+64)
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
        self.assertEqual(self.report["attribution"], "context-stage-fails")
        for name in ("the_context_stage_beats_the_banked_read", "the_control_does_not_lift",
                     "composition_is_additive"):
            self.assertEqual(self.report["verdicts"][name], "refused", name)

    def test_the_candidate_reads_between_the_shipped_and_banked_reads(self):
        for block, value in (("0", 0.491655), ("1", 0.494227), ("2", 0.513775)):
            own = self.report["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["context"], value, 6, block)
            self.assertLess(own["context"], own["truth"], block)

    def test_the_wrong_layout_is_not_worse(self):
        for block in ("0", "1"):
            claim = self.report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertLess(claim["context_minus_control"], 0.0, block)

    def test_the_unsolved_client_stays_unsolved(self):
        for block in ("0", "1", "2"):
            own = self.report["seeds"][block]["totals"]["own"]
            self.assertLess(own["context_client_median"]["realmatch_fourwide"], 0.35, block)
            self.assertLess(self.report["seeds"][block]["signal"]["truth"]["context"]["realmatch_fourwide"],
                            0.5, block)

    def test_the_two_layouts_fit_the_same_rows(self):
        for block in ("0", "1", "2"):
            stages = self.report["stages"][block]
            self.assertLess(abs(stages["context"]["final_bce"]-stages["control"]["final_bce"]), 0.01, block)
            self.assertEqual(stages["context"]["parameters"], 12352)

    def test_nothing_is_adopted_and_the_pages_agree(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-191 - `context-stage-fails`", cards)
        self.assertIn("**The adoption rule, applied.** `src/` takes nothing", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the field of view buys a fit inside a client", state)
        self.assertIn("field of view buys a fit inside a client", state)


if __name__ == "__main__":
    unittest.main()
