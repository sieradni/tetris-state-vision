"""EXP-189's verdict, pinned: the graph manifold carries structure and not the direction.

The candidate beats its wrong-structure control by `+0.048`-`+0.050` pooled and still reads `0.285642`/`0.273936`/
`0.283881` against `0.455638` shipped and `0.540030` banked; composition with the banked map reads
`0.371222`/`0.369644`/`0.360716`; and `fourwide`'s granted-frame AUROC moves `0.186`-class -> `0.329`-class without
crossing chance. The card's kill clause therefore fires and nothing is adopted.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp189-graph-map.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-189 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_estimator_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        for key in ("estimator", "graph", "control", "ships_at", "aggregation"):
            self.assertIn(key, bar, key)
        self.assertIn("lambda1", bar["estimator"])
        self.assertIn("normalised Laplacian", bar["estimator"])
        self.assertIn("unlabelled", bar["estimator"])
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)
        self.assertAlmostEqual(bar["auc"]["oriented_above"], 0.520, 12)

    def test_the_population_is_the_committed_one(self):
        population = load()["population"]
        self.assertEqual(population["held_out_boards"], 120)
        self.assertEqual(population["fit_boards_per_client"], 180)
        self.assertEqual(population["seeds"], [0, 1, 2])


class GateTests(unittest.TestCase):
    def test_every_block_reproduces_the_record(self):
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
        self.assertEqual(self.report["attribution"], "graph-map-fails")
        verdicts = self.report["verdicts"]
        self.assertEqual(verdicts["the_graph_map_beats_the_banked_read"], "refused")
        self.assertEqual(verdicts["the_control_does_not_lift"], "met")
        self.assertEqual(verdicts["composition_is_additive"], "refused")

    def test_the_candidate_is_far_below_both_reads(self):
        for block, value in (("0", 0.285642), ("1", 0.273936), ("2", 0.283881)):
            own = self.report["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["graph"], value, 6, block)
            self.assertLess(own["graph"], own["base"], block)
            self.assertLess(own["graph"], own["truth"], block)

    def test_the_client_s_own_graph_separates_from_the_wrong_one(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertGreaterEqual(claim["graph_minus_swapped"], 0.020, block)

    def test_fourwide_rises_and_stays_below_chance(self):
        values = []
        for block in ("0", "1", "2"):
            signal = self.report["seeds"][block]["signal"]["truth"]
            self.assertLess(signal["graph"]["realmatch_fourwide"], 0.5, block)
            self.assertGreater(signal["graph"]["realmatch_fourwide"],
                               signal["mixed"]["realmatch_fourwide"], block)
            values.append(round(signal["graph"]["realmatch_fourwide"], 4))
        self.assertEqual(values, [0.3363, 0.3294, 0.3291])

    def test_composition_displaces_the_banked_map(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["composition_is_additive"]
            self.assertLess(claim["composed_pooled"], claim["banked"], block)
            self.assertFalse(claim["clears"], block)

    def test_nothing_is_adopted_and_the_pages_agree(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-189 - `graph-map-fails`", cards)
        self.assertIn("**The adoption rule, applied.** `src/` takes nothing", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the graph manifold carries the client's structure", state)
        self.assertIn("the graph manifold carries the client's structure", state)


if __name__ == "__main__":
    unittest.main()
