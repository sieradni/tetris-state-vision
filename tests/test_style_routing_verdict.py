"""EXP-201's verdict, pinned: three routed experts carry information, the read loses, and the capacity ground closes.

The card averages every board's own `64` features into a descriptor, clusters the `540` fit descriptors with deterministic
k-means and no client label, fits one Newton expert per cluster on that cluster's cells, and routes each held-out board by its
descriptor. The routed read is `0.509645`/`0.539523`/`0.514599` against `0.489135`/`0.441354`/`0.488980` for the identical
experts under a random route, so the route carries `+0.020510`-`+0.098169` (claim `2`, met). It still loses the banked
`0.540030`/`0.534399`/`0.532207` and `fourwide`'s granted AUROC `0.373372`/`0.476789`/`0.371585` is below `0.520` in every
seed, so claim `1` is refused in all three and the card's kill fires: the read's capacity ground is closed with five
independent mechanisms. Claim `3` is refused because expert cosines are positive in two of three seeds. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp201-style-routed-experts.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp201_style_routed_experts.py"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
ROUTED = {"0": 0.509645, "1": 0.539523, "2": 0.514599}
CONTROL = {"0": 0.489135, "1": 0.441354, "2": 0.488980}
GAP = {"0": 0.020510, "1": 0.098169, "2": 0.025619}
AUROC = {"0": 0.373372, "1": 0.476789, "2": 0.371585}
ENCOUNTER = {"0": 0.531312, "1": 0.542563, "2": 0.513735}
BAR = 0.560030


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-201 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_one_decide_helper_covers_every_arm(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def decide(logits, shape, visible):", source)
        self.assertEqual(source.count("decide("), 4, "every arm must go through the shape gate (V-417)")
        self.assertNotIn("(logits > 0) & visible", source)

    def test_the_writer_records_the_contingency_it_promises(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"cluster_counts": counts, "contingency": contingency,', source)
        self.assertIn("V-418", BUGLOG.read_text(encoding="utf-8"))
        self.assertIn("V-417", BUGLOG.read_text(encoding="utf-8"))

    def test_the_solver_constants_are_imported_and_the_clusters_fixed(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic", source)
        self.assertNotIn("LAMBDA = ", source)
        bar = load()["bar"]
        self.assertEqual(bar["clusters"], 3)
        self.assertEqual(bar["lloyd_iterations"], 25)


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_table_matches_the_report(self):
        report = load()
        self.assertFalse(report["void"])
        self.assertEqual(len(report["merged_from"]), 3)
        for block in ("0", "1", "2"):
            seed = report["seeds"][block]
            self.assertTrue(all(seed["gates"].values()), seed["gates"])
            own = seed["totals"]["own"]
            self.assertAlmostEqual(own["base"], 0.455638, 6)
            self.assertAlmostEqual(own["truth"], BANKED[block], 6)
            self.assertAlmostEqual(own["routed"], ROUTED[block], 6)
            self.assertAlmostEqual(own["routed_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["ensembled"], ENCOUNTER[block], 6)
            self.assertAlmostEqual(own["routed"]-own["routed_control"], GAP[block], 6)

    def test_the_nesting_gate_is_green_in_every_seed(self):
        report = load()
        for block in ("0", "1", "2"):
            self.assertTrue(report["seeds"][block]["gates"]["single_cluster_reduces_to_truth"])
            self.assertTrue(report["seeds"][block]["gates"]["truth_arm_reproduces_exp143"])

    def test_the_route_carries_the_signal_and_the_read_still_loses(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]
            self.assertTrue(claim["the_router_carries_the_signal"]["clears"])
            self.assertGreaterEqual(claim["the_router_carries_the_signal"]["routed_minus_control"], 0.020 - 1e-9)
            self.assertFalse(claim["the_routed_read_beats_the_banked_read"]["clears"])
            self.assertLess(report["seeds"][block]["totals"]["own"]["routed"], BAR)
            self.assertAlmostEqual(report["seeds"][block]["signal"]["truth"]["routed"]["realmatch_fourwide"],
                                   AUROC[block], 6)

    def test_the_kill_fires_and_the_ground_closes(self):
        report = load()
        for block in ("0", "1", "2"):
            self.assertFalse(report["seeds"][block]["claims"]["the_routed_read_beats_the_banked_read"]["clears"])
            self.assertLess(report["seeds"][block]["signal"]["truth"]["routed"]["realmatch_fourwide"], 0.520)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("The kill fires, and the ground closes", card)
        self.assertIn("No further accuracy card is admitted on this read family", DIRECTION.read_text(encoding="utf-8"))

    def test_the_experts_do_not_hold_two_directions(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_experts_hold_two_directions"]
            cosines = claim["cosines"]
            self.assertEqual(sorted(name for name in cosines if name != "truth_routed"), ["0-1", "0-2", "1-2"])
        self.assertGreater(report["seeds"]["0"]["mechanism"]["cosines"]["0-1"], 0.0)
        self.assertGreater(report["seeds"]["1"]["mechanism"]["cosines"]["1-2"], 0.0)
        self.assertLess(report["seeds"]["2"]["mechanism"]["cosines"]["1-2"], 0.0)


class VerdictTests(unittest.TestCase):
    def test_the_verdicts_are_the_ones_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "routing-lifts-but-harms-a-client")
        self.assertEqual(report["verdicts"]["the_routed_read_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_router_carries_the_signal"], "met")
        self.assertEqual(report["verdicts"]["the_experts_hold_two_directions"], "refused")

    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for value in ("0.509645", "0.539523", "0.514599"):
                self.assertIn(value, text, path.name)
            for value in ("0.489135", "0.441354", "0.488980"):
                self.assertIn(value, text, path.name)

    def test_the_entry_points_name_the_newest_ground(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-seven", direction)
        self.assertIn("eighty-three", STATE.read_text(encoding="utf-8"))
        self.assertIn("EXP-201", README.read_text(encoding="utf-8"))
        self.assertRegex(STATE.read_text(encoding="utf-8"), r"runs/suite-checkpoint-r1[0-9][0-9]-job\.json")


if __name__ == "__main__":
    unittest.main()
