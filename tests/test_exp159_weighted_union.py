"""EXP-159's record must be the declared-weight union its card pre-registered, and nothing more.

The card fixed the weight ladder, the rule that selects among it, the widened deciding population, the gates and the
artifact-determination rule before the run. This module keeps the report honest: the deployed read, the record refit
and EXP-158's own union must reproduce before any claim, the selection must follow the declared rule rather than the
best rung, a refused claim stays refused, and the determination is derived from the run's own numbers.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp159-weighted-union.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CORE = ROOT / "docs" / "CORE_GOALS.md"
WEIGHTS = ("w4", "w16", "w64")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-159")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class WeightedUnionTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_weights_and_the_bar_before_the_run(self):
        for phrase in ("`w in {4, 16, 64}`", "`360` boards", "`0.032613`", "`0.039942`",
                       "0.5400303927057506", "0.4556379977009091", "0.5676362609432364",
                       "`weighted_union_holds_both`", "`weighted_union_is_orderly`",
                       "Artifact determination", "pre-registered before its gated run",
                       "`4,608` MiB", "`3,600` s", "20261119", "space=\"v4b\"",
                       "smallest weight whose rung meets all four components"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-159")
        weights = self.report["weights"]
        self.assertEqual(weights["ladder"], [4, 16, 64])
        self.assertEqual(weights["control"], 1)
        self.assertEqual(weights["names"], list(WEIGHTS))
        self.assertEqual(weights["selection_rule"], self.report["bar"]["selection_rule"])
        bar = self.report["bar"]
        self.assertEqual(bar["margin"], 0.050)
        self.assertEqual(bar["hold"], 0.020)
        self.assertEqual(bar["deciding_boards"], 120)
        self.assertEqual(bar["gate_boards"], 40)
        self.assertEqual(bar["corpus_cases"], 6912)

    def test_the_bar_is_decidable_above_both_resolutions(self):
        resolvable = self.report["bar"]["resolvable"]
        self.assertAlmostEqual(resolvable["mde"], 0.032613, places=6)
        self.assertAlmostEqual(resolvable["gate_mde"], 0.039942, places=6)
        self.assertEqual(resolvable["cases"], 360)
        self.assertGreater(self.report["bar"]["margin"], resolvable["mde"])
        self.assertGreater(self.report["bar"]["margin"], resolvable["gate_mde"])

    def test_the_three_gates_hold_before_any_claim(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["baseline_reproduced", "population_is_the_declared_block",
                                         "record_board_median_reproduced",
                                         "record_client_medians_reproduced", "record_refit_reproduced",
                                         "weighted_path_reproduces_exp158"])
        self.assertTrue(all(gates.values()))
        self.assertFalse(self.report["void"])
        gate = self.report["gate_population"]
        self.assertEqual(gate["boards"], 120)
        self.assertAlmostEqual(gate["totals"]["deployed"]["pooled_f1"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(gate["totals"]["repro_540"]["pooled_f1"], 0.5400303927057506, places=6)
        self.assertAlmostEqual(gate["totals"]["control_w1"]["pooled_f1"], 0.5676362609432364, places=6)

    def test_the_claim_is_read_on_the_widened_population(self):
        population = self.report["population"]
        self.assertEqual(population["boards"], 360)
        self.assertEqual(population["boards_per_client"], 120)
        self.assertEqual(len(self.report["boards"]), 360)
        self.assertEqual(len({row["client"] for row in self.report["boards"]}), 3)
        for name, weight in zip(WEIGHTS, (4, 16, 64)):
            self.assertEqual(population["totals"][name]["weight"], weight)
            self.assertEqual(population["totals"][name]["cells"], 1490400)
        # the card's 1,418,400 is corrected in its own result section; the run fits 7,452 boards x 200 cells
        cells = self.report["cells"]
        self.assertEqual(cells["total"], 1490400)
        self.assertEqual(cells["same_kind"], 108000)
        self.assertEqual(cells["corpus"], 1382400)
        self.assertEqual(cells["same_kind"]+cells["corpus"], cells["total"])

    def test_the_selection_follows_the_declared_rule(self):
        weights = self.report["weights"]
        rungs = self.report["rungs"]
        for name in WEIGHTS:
            checks = rungs[name]["checks"]
            self.assertEqual(rungs[name]["met"], bool(checks["pooled_clears"] and checks["client_holds_clear"]
                                                     and checks["client_holds"]["realmatch_fourwide"]["clears"]))
        first = next((name for name in WEIGHTS if rungs[name]["met"]), None)
        self.assertEqual(weights["selected"], first)
        self.assertEqual(weights["selected_weight"], rungs[first]["weight"] if first else None)
        claim = self.report["claims"]["weighted_union_holds_both"]
        self.assertEqual(claim["verdict"], "void" if self.report["void"] else ("met" if first else "refused"))
        self.assertEqual(self.report["claims"]["weighted_union_is_orderly"]["verdict"],
                         "met" if self.report["curve"]["monotone"] else "refused")

    def test_a_refused_bar_stays_refused(self):
        chosen = self.report["resolution"]["chosen"]
        self.assertEqual(chosen, self.report["weights"]["selected"] or WEIGHTS[-1])
        checks = self.report["claims"]["weighted_union_holds_both"]["checks"]
        self.assertAlmostEqual(checks["pooled_min"], checks["base_pooled"]+0.050, places=12)
        curve = self.report["curve"]["pooled_f1"]
        self.assertEqual(curve, [self.report["rungs"][name]["pooled_f1"] for name in WEIGHTS])
        self.assertEqual(self.report["curve"]["monotone"], curve[0] <= curve[1] <= curve[2])

    def test_the_determination_follows_from_the_runs_own_numbers(self):
        observed = self.report["resolution"]["observed"]
        self.assertEqual(self.report["resolution"]["cases"], 360)
        cap = [name for name in WEIGHTS if self.report["rungs"][name]["iterations"] >= 25]
        self.assertEqual(cap, [], "a rung hit the fit-budget cap; the determination must then be the budget one")
        expected = "statistical-artifact" if abs(observed["mean"]) <= observed["mde"] else "weighting-effect"
        self.assertEqual(self.report["determination"]["kind"], expected)

    def test_each_client_move_is_reported_against_its_own_spread(self):
        per_client = self.report["resolution"]["per_client"]
        self.assertEqual(len(per_client), 3)
        for client, entry in per_client.items():
            self.assertEqual(entry["cases"], 120)
            self.assertEqual(entry["separable"], abs(entry["mean"]) > entry["mde"])

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])

    def test_the_pages_carry_the_result_and_the_next_lever(self):
        for page in (read(DIRECTION), read(PLAN), read(CORE), read(STATE)):
            self.assertIn("EXP-159", page)
        self.assertIn("docs/exp159-weighted-union.json", read(STATE))


if __name__ == "__main__":
    unittest.main()
