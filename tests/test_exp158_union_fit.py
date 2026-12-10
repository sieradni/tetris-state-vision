"""EXP-158's record must be the union its card pre-registered, and nothing more.

The card fixed the union's members, the widened deciding population, the gates, the four-component bar and the
artifact-determination rule before the run. This module keeps the report honest: the record's same-kind refit and
the deployed read must reproduce on the line's own `120` boards before any claim, the claim is read on the card's
`240`-board population, a refused bar stays refused, and the determination is derived from the run's own numbers.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp158-union-fit.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CORE = ROOT / "docs" / "CORE_GOALS.md"
RUNGS = ("union_2700", "union_7452")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-158")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class UnionFitTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_union_and_the_bar_before_the_run(self):
        for phrase in ("`540` / `2,700` / `7,452`", "`240` boards", "`0.041909`", "0.059250",
                       "0.5400303927057506", "0.4556379977009091", "`0.050`", "0.020",
                       "`union_holds_both`", "`union_is_orderly`", "Artifact determination",
                       "pre-registered before its gated run", "`4,608` MiB", "`3,600` s",
                       "20261119", "space=\"v4b\""):
            self.assertIn(phrase, self.card, phrase)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-158")
        self.assertEqual(self.report["rungs"]["rung_names"], list(RUNGS))
        self.assertEqual(self.report["rungs"]["fitted_boards"], [2700, 7452])
        self.assertEqual(self.report["rungs"]["views"], [0, 1, 2])
        self.assertEqual(self.report["rungs"]["seed"], 20261119)
        bar = self.report["bar"]
        self.assertEqual(bar["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(bar["margin"], 0.050)
        self.assertEqual(bar["hold"], 0.020)
        # both bars are per held-out client; the population block below states the totals
        self.assertEqual(bar["deciding_boards"], 80)
        self.assertEqual(bar["gate_boards"], 40)

    def test_the_bar_is_decidable_above_the_arms_resolution(self):
        resolvable = self.report["bar"]["resolvable"]
        self.assertAlmostEqual(resolvable["mde"], 0.041909, places=6)
        self.assertAlmostEqual(resolvable["gate_mde"], 0.059250, places=6)
        self.assertGreater(resolvable["cases"], 120)
        self.assertGreater(self.report["bar"]["margin"], resolvable["mde"])

    def test_the_record_read_is_reproduced_before_any_claim(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["baseline_reproduced", "population_is_the_declared_block",
                                         "record_board_median_reproduced",
                                         "record_client_medians_reproduced", "record_refit_reproduced"])
        self.assertTrue(all(gates.values()))
        self.assertFalse(self.report["void"])
        gate = self.report["gate_population"]
        self.assertEqual(gate["boards"], 120)
        self.assertEqual(gate["boards_per_client"], 40)
        self.assertAlmostEqual(gate["totals"]["deployed"]["pooled_f1"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(gate["totals"]["repro_540"]["pooled_f1"], 0.5400303927057506, places=6)
        for client, value in self.report["bar"]["record_client_median"].items():
            self.assertAlmostEqual(gate["totals"]["repro_540"]["client_median"][client], value, places=6)

    def test_the_claim_is_read_on_the_widened_population(self):
        population = self.report["population"]
        self.assertEqual(population["boards"], 240)
        self.assertEqual(population["boards_per_client"], 80)
        self.assertEqual(len(self.report["boards"]), 240)
        self.assertEqual(len({row["client"] for row in self.report["boards"]}), 3)
        self.assertEqual(sorted(population["totals"]["repro_540"]["client_median"]),
                         sorted(self.report["bar"]["record_client_median"]))

    def test_a_refused_bar_stays_refused(self):
        claims = self.report["claims"]
        checks = claims["union_holds_both"]["checks"]
        self.assertEqual(checks["met"], bool(checks["pooled_clears"] and checks["client_holds_clear"]
                                            and checks["client_holds"]["realmatch_fourwide"]["clears"]))
        self.assertEqual(claims["union_holds_both"]["verdict"],
                         "void" if self.report["void"] else ("met" if checks["met"] else "refused"))
        self.assertEqual(claims["union_is_orderly"]["verdict"],
                         "met" if self.report["curve"]["monotone"] else "refused")
        self.assertEqual(self.report["verdict"], "void" if self.report["void"] else "union-scored")
        self.assertAlmostEqual(checks["pooled_min"], checks["base_pooled"]+0.050, places=12)

    def test_the_union_rungs_are_the_card_s_boards_and_stay_inside_the_cap(self):
        totals = self.report["population"]["totals"]
        for name, boards in zip(RUNGS, (2700, 7452)):
            self.assertEqual(totals[name]["fit_boards"], boards)
            self.assertLess(totals[name]["iterations"], 25)
        curve = self.report["curve"]["pooled_f1"]
        self.assertEqual(curve, [totals[name]["pooled_f1"] for name in RUNGS])
        self.assertEqual(self.report["curve"]["monotone"], curve[0] <= curve[1])

    def test_the_determination_follows_from_the_runs_own_numbers(self):
        observed = self.report["resolution"]["observed"]
        self.assertEqual(self.report["resolution"]["cases"], 240)
        cap = [name for name in RUNGS
               if self.report["population"]["totals"][name]["iterations"] >= 25]
        self.assertEqual(cap, [], "a rung hit the fit-budget cap; the determination must then be the budget one")
        expected = "statistical-artifact" if abs(observed["mean"]) <= observed["mde"] else "union-effect"
        self.assertEqual(self.report["determination"]["kind"], expected)

    def test_each_client_move_is_reported_against_its_own_spread(self):
        per_client = self.report["resolution"]["per_client"]
        self.assertEqual(len(per_client), 3)
        for client, entry in per_client.items():
            self.assertEqual(entry["cases"], 80)
            self.assertEqual(entry["separable"], abs(entry["mean"]) > entry["mde"])

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])

    def test_the_pages_carry_the_result_and_the_next_lever(self):
        for page in (read(DIRECTION), read(PLAN), read(CORE), read(STATE)):
            self.assertIn("EXP-158", page)
        self.assertIn("docs/exp158-union-fit.json", read(STATE))


if __name__ == "__main__":
    unittest.main()
