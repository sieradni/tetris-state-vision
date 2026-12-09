"""EXP-153's record must be the run its card pre-registered, and nothing more.

The card fixed the closure rule, the two claims and their bars before the run; the report is only admissible if it
carries those bars, the declared population, the selector's own figure, every gate green and the attribution the
fixed closure rule can produce. This module is the executable form of that contract, so a later edit cannot quietly
widen a bar, credit the arm as an upgrade, or rename a closure. It also pins the contiguity gate's predicate: the
first complete run was voided by a gate that counted the surface's own lower boundary as a hole (V-380), and that
predicate must not come back.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp153-composition.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
ATTRIBUTIONS = ("independent-signals", "independent-at-a-client-cost", "same-information", "void")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-153")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_closure_rule_before_any_number(self):
        for phrase in ("closure rule, stated before any number is read", "independent-signals",
                       "independent-at-a-client-cost", "same-information",
                       "No outcome here can beat the standing `0.540030` deployable read",
                       "cannot be an upgrade"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_card_keeps_the_constraint_the_selector_and_the_floor(self):
        for phrase in ("EXP-138's `constrained`", "maximises", "a tie going to the lowest",
                       "every cell's decision",
                       "EXP-147's soft", "`0.020` floor", "`0.020` trade", "0.475638", "0.418020"):
            self.assertIn(phrase, self.card, phrase)

    def test_every_claim_bar_is_the_card_numeral(self):
        claims = self.report["bar"]["claims"]
        for seed in ("0", "1", "2"):
            for value in (claims["composes"]["pooled_bar"][seed],
                          claims["holds_clients"]["fourtris_median_bar"][seed],
                          claims["holds_clients"]["blueprint_median_bar"][seed]):
                self.assertIn("%.6f" % value, self.card, "bar %.6f must be the card's" % value)
        for value in (claims["holds_clients"]["fourwide_median_bar"],
                      claims["holds_clients"]["pooled_bar"],
                      claims["holds_clients"]["board_median_bar"]):
            self.assertIn("%.6f" % value, self.card, "bar %.6f must be the card's" % value)

    def test_the_population_is_the_declared_one(self):
        population = self.report["population"]
        self.assertEqual(population["held_out_boards_per_client"], 40)
        self.assertEqual(population["fit_boards_per_client"], 180)
        self.assertEqual(population["held_out_boards_per_client"]*3, 120)
        self.assertEqual(population["fit_boards_per_client"]*3, 540)
        self.assertEqual(population["seeds"], [0, 1, 2])
        self.assertEqual(population["decision"], "score > 0")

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

    def test_the_attribution_follows_the_fixed_closure_rule(self):
        self.assertIn(self.report["attribution"], ATTRIBUTIONS)
        met = {name: self.report["aggregation"][name]["met"] for name in ("composes", "holds_clients")}
        if self.report["void"]:
            expected = "void"
        elif met["composes"] and met["holds_clients"]:
            expected = "independent-signals"
        elif met["composes"]:
            expected = "independent-at-a-client-cost"
        else:
            expected = "same-information"
        self.assertEqual(self.report["attribution"], expected)
        for name, value in met.items():
            self.assertEqual(self.report["verdicts"][name],
                             "void" if self.report["void"] else ("met" if value else "refused"))

    def test_the_contiguity_gate_carries_no_orientation(self):
        # V-380: `holes()` counts an occupied cell with an empty one below it, which is the surface's own
        # lower boundary for the top-anchored array `constrained()` returns. The gate must use the
        # orientation-free predicate, so this pins both the semantics and the source that runs.
        import numpy as np
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from exp138_refusal_rule import holes, is_monotone
        surface = np.zeros((20, 10), dtype=bool)
        surface[:10, :] = True
        self.assertTrue(is_monotone(surface))
        self.assertEqual(holes(surface), 10)
        instrument = read(ROOT / "scripts" / "exp153_composition.py")
        self.assertIn("is_monotone(composed)", instrument)
        self.assertNotIn("holes(composed)", instrument)

    def test_the_state_page_carries_the_result_and_its_report(self):
        state = read(STATE)
        self.assertIn("EXP-153", state)
        self.assertIn("docs/exp153-composition.json", state)


if __name__ == "__main__":
    unittest.main()
