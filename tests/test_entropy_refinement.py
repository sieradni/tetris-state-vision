"""EXP-152's record must be the run its card pre-registered, and nothing more.

The card fixed the rule, the three claims and their bars before the run; the report is only admissible if it
carries those same bars, the declared population, every gate green and an attribution the card's fixed
interpretation rule can produce. This module is the executable form of that contract, so a later edit cannot
quietly widen a bar, ship the arm, or rename a verdict.
"""
import json
import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp152-entropy-refinement.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
ATTRIBUTIONS = ("label-free-refinement-deploys", "refines-at-a-client-cost",
                "diagnostic-climb-only", "refinement-stalls", "void")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-152")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class EntropyRefinementTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_fixes_the_rule_before_the_run(self):
        for phrase in ("entropy", "balanced prior", "pi = 0.5", "held at the initial",
                       "1 / mean(||x||^2)", "descent guard", "200` steps", "no anchor",
                       "score > 0", "deterministic"):
            self.assertIn(phrase, self.card, phrase)
        self.assertIn("No target-client label", self.card)

    def test_every_claim_bar_is_the_card_numeral(self):
        claims = self.report["bar"]["claims"]
        for seed in ("0", "1", "2"):
            for value in (claims["refines_at_shipping"]["pooled_bar"][seed],
                          claims["climbs_at_granted"]["fourwide_pooled_bar"][seed],
                          claims["climbs_at_granted"]["fourwide_auroc_bar"][seed],
                          claims["holds_clients"]["fourtris_median_bar"][seed],
                          claims["holds_clients"]["blueprint_median_bar"][seed]):
                self.assertIn("%.6f" % value, self.card, "bar %.6f must be the card's" % value)
        for value in (claims["refines_at_shipping"]["fourwide_board_median_bar"],
                      claims["climbs_at_granted"]["fourwide_board_median_bar"],
                      claims["holds_clients"]["fourwide_median_bar"],
                      claims["holds_clients"]["pooled_bar"],
                      claims["holds_clients"]["board_median_bar"]):
            self.assertIn("%.6f" % value, self.card, "bar %.6f must be the card's" % value)

    def test_the_ceiling_is_its_own_and_not_the_granted_bound(self):
        ceiling = self.report["bar"]["ceiling"]
        self.assertAlmostEqual(ceiling["pooled"], 0.6511066398390343, places=12)
        self.assertIn("0.651107", self.card)
        self.assertEqual(ceiling["frame"], "own")
        self.assertLess(ceiling["pooled"], self.report["bar"]["bound"])

    def test_the_population_is_the_declared_one(self):
        # The card says "the 120 held-out boards" and "540 fit boards"; the instrument draws them per client,
        # 40 and 180 across the three held-out clients, and the totals are what the card declares (V-378).
        population = self.report["population"]
        self.assertEqual(population["held_out_boards_per_client"], 40)
        self.assertEqual(population["fit_boards_per_client"], 180)
        self.assertEqual(population["held_out_boards_per_client"]*3, 120)
        self.assertEqual(population["fit_boards_per_client"]*3, 540)
        self.assertEqual(population["seeds"], [0, 1, 2])
        self.assertEqual(population["steps"], 200)
        self.assertEqual(population["prior"], 0.5)

    def test_the_arm_ships_nothing(self):
        self.assertFalse(self.report["deployable"])
        self.assertIn("ships nothing", self.card)

    def test_every_gate_holds_unless_the_run_is_void(self):
        seeds = self.report["seeds"]
        self.assertEqual(sorted(seeds), ["0", "1", "2"])
        all_gates = all(all(seed["gates"].values()) for seed in seeds.values())
        self.assertEqual(self.report["void"], not all_gates)
        if not self.report["void"]:
            for name, seed in seeds.items():
                for gate, value in seed["gates"].items():
                    self.assertTrue(value, "%s failed in seed %s" % (gate, name))

    def test_the_refinement_is_well_posed_in_every_cell(self):
        for seed in self.report["seeds"].values():
            for frame in ("own", "truth"):
                for trace in seed["refinement"][frame].values():
                    self.assertLessEqual(trace["entropy_final"], trace["entropy_initial"]+1e-12)
                    self.assertLessEqual(trace["norm_error"], 1e-9)
                    self.assertLessEqual(trace["prior_error"], 1e-9)
                    self.assertEqual(trace["steps"], 200)
                    self.assertLessEqual(trace["steps_used"], 200)
                    self.assertAlmostEqual(trace["occupied_mass"], 0.5, places=8)

    def test_the_attribution_follows_the_fixed_rule(self):
        self.assertIn(self.report["attribution"], ATTRIBUTIONS)
        met = {name: self.report["aggregation"][name]["met"]
               for name in ("refines_at_shipping", "climbs_at_granted", "holds_clients")}
        if self.report["void"]:
            expected = "void"
        elif met["refines_at_shipping"] and met["holds_clients"]:
            expected = "label-free-refinement-deploys"
        elif met["refines_at_shipping"]:
            expected = "refines-at-a-client-cost"
        elif met["climbs_at_granted"]:
            expected = "diagnostic-climb-only"
        else:
            expected = "refinement-stalls"
        self.assertEqual(self.report["attribution"], expected)
        for name, value in met.items():
            self.assertEqual(self.report["verdicts"][name],
                             "void" if self.report["void"] else ("met" if value else "refused"))

    def test_the_state_page_carries_the_result_and_its_gate(self):
        state = read(STATE)
        self.assertIn("EXP-152", state)
        self.assertIn("docs/exp152-entropy-refinement.json", state)
        self.assertRegex(state, re.escape("runs/suite-checkpoint-r38-job.json"))


if __name__ == "__main__":
    unittest.main()
