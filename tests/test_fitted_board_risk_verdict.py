"""EXP-204's verdict, pinned: the fitted risk ranks the balanced currency and loses the pooled one; the kill does not fire.

The card's confidence is a three-feature logistic score fitted on the fit boards' own correctness only - the mean predicted
occupancy probability, the mean `|logit|` margin and three-view disagreement - with no client or family label anywhere. At
coverage `0.75` the settled pooled error is `0.213111`/`0.190444`/`0.215500` against the margin control's `0.182833`
(ratios `1.165603`/`1.041629`/`1.178669` against a `0.80` bar), the balanced ratio is `0.965185`/`0.969269`/`0.959430`, and
`fourwide` is harmed by `0.025701`-`0.037161` against a `0.020` bound; at `0.50` the pooled ratio is `0.997120`/`0.827414`/
`1.005951` and the balanced ratio `0.848887`/`0.858014`/`0.847734`. The fitted score's AUROC for the median split is
`0.863611`/`0.853889`/`0.863889`, above the kill's `0.520` bar, so both claims are refused and the kill does **not** fire.
`src/` takes nothing and the deployed read settles every cell.

The module also pins what the workspace guard did not enforce (V-421): the fitting path reads no client, family or held-out
field, the only supervision is the per-board correctness label on fit boards, and both banked nesting gates reproduce EXP-203.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp204-fitted-board-risk.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp204_fitted_board_risk.py"
SEEDS = ("0", "1", "2")

POPULATION = 0.217042
POPULATION_BALANCED = 0.316701
CANDIDATE = (0.213111, 0.190444, 0.215500)
CONTROL = 0.182833
RATIO = (1.165603, 1.041629, 1.178669)
BALANCED_RATIO = (0.965185, 0.969269, 0.959430)
LOW = (0.216417, 0.179583, 0.218333)
LOW_RATIO = (0.997120, 0.827414, 1.005951)
LOW_BALANCED_RATIO = (0.848887, 0.858014, 0.847734)
AUROC = (0.863611, 0.853889, 0.863889)
CONTROL_AUROC = 0.558056
GATES = ("base_reproduced", "shipped_board_median_reproduced", "margin_control_reproduces_exp203",
         "density_arm_reproduces_exp203", "coverage_matched", "median_split_has_two_classes",
         "confidence_is_label_free")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-204 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


def card_block(text):
    start = text.index("## EXP-204")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-204")
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["attribution"], "fitted-risk-fails")
        self.assertEqual(sorted(self.report["seeds"]), list(SEEDS))
        self.assertEqual(self.report["population"]["fit_boards"], 180)
        self.assertEqual(self.report["population"]["held_out_boards"], 120)
        self.assertEqual(self.report["population"]["views"], 3)

    def test_every_gate_is_green_in_every_seed(self):
        for block in SEEDS:
            gates = self.report["seeds"][block]["gates"]
            self.assertEqual(sorted(gates), sorted(GATES))
            self.assertTrue(all(gates.values()), (block, gates))

    def test_the_banked_nesting_gates_reproduce_the_prior_cards(self):
        for block in SEEDS:
            risk = self.report["seeds"][block]["risk"]["curves"]
            self.assertAlmostEqual(risk["margin"]["0.75"], CONTROL, places=6)
            self.assertAlmostEqual(risk["density"]["0.75"], 0.195111, places=6)
        self.assertAlmostEqual(self.report["totals"]["base_pooled"], 0.455638, places=6)
        self.assertAlmostEqual(self.report["totals"]["base_board_median"], 0.398020, places=6)

    def test_both_claims_are_refused_on_every_clause_with_their_numbers(self):
        self.assertEqual(self.report["verdicts"],
                         {"the_fitted_risk_ranks_the_reads_errors": "refused",
                          "the_fitted_risk_beats_chance_at_its_own_coverage": "refused"})
        for index, block in enumerate(SEEDS):
            claims = self.report["seeds"][block]["claims"]
            one = claims["the_fitted_risk_ranks_the_reads_errors"]
            self.assertFalse(one["clears"])
            self.assertAlmostEqual(one["candidate"], CANDIDATE[index], places=6)
            self.assertAlmostEqual(one["ratio_to_control"], RATIO[index], places=6)
            self.assertAlmostEqual(one["balanced_ratio_to_control"], BALANCED_RATIO[index], places=6)
            self.assertGreater(one["ratio_to_control"], 1.0)
            self.assertFalse(one["balanced_met"])
            self.assertFalse(one["clients_held"])
            two = claims["the_fitted_risk_beats_chance_at_its_own_coverage"]
            self.assertFalse(two["clears"])
            self.assertAlmostEqual(two["candidate"], LOW[index], places=6)
            self.assertAlmostEqual(two["ratio_to_population"], LOW_RATIO[index], places=6)
            self.assertAlmostEqual(two["balanced_ratio_to_population"], LOW_BALANCED_RATIO[index], places=6)

    def test_the_per_client_bound_is_refused_on_fourwide_with_its_numbers(self):
        for block in SEEDS:
            change = self.report["seeds"][block]["per_client"]["realmatch_fourwide"]["change"]
            self.assertGreater(change, 0.020)
            self.assertTrue(0.025 < change < 0.038)

    def test_the_kill_is_measurable_and_does_not_fire(self):
        split = self.report["totals"]["split"]
        self.assertEqual(split["below"], 60)
        self.assertEqual(split["at_or_above"], 60)
        self.assertAlmostEqual(split["median"], 0.337444, places=6)
        for index, block in enumerate(SEEDS):
            signal = self.report["seeds"][block]["signal"]
            self.assertAlmostEqual(signal["candidate"], AUROC[index], places=6)
            self.assertAlmostEqual(signal["control"], CONTROL_AUROC, places=6)
            self.assertGreater(signal["candidate"], signal["bar"])

    def test_the_fit_is_label_free_by_construction(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def features(probability, logit, visible, masks)", source)
        self.assertIn("def score(weights, bias, mean, deviation, row)", source)
        import ast
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["features"].args.args],
                         ["probability", "logit", "visible", "masks"])
        self.assertEqual([arg.arg for arg in functions["score"].args.args],
                         ["weights", "bias", "mean", "deviation", "row"])
        for name in ("features", "score", "settle", "pooled", "balanced"):
            found = {node.id for node in ast.walk(functions[name]) if isinstance(node, ast.Name)}
            found |= {node.attr for node in ast.walk(functions[name]) if isinstance(node, ast.Attribute)}
            for forbidden in ("client", "clients", "client_index", "held_out", "family", "archetype",
                              "REAL_MATCH_CLIENTS_V4", "ARCHETYPE_ORDER"):
                self.assertNotIn(forbidden, found, (name, forbidden))
        self.assertIn("\"supervision\"", self.report["bar"] and json.dumps(self.report["bar"]))
        supervision = load()["bar"]["supervision"]
        self.assertIn("fit boards only", supervision)
        self.assertIn("no client name, no family name, no held-out board", supervision)
        self.assertNotIn("client", json.dumps(load()["seeds"]["0"]["fit"]).replace("fit boards", ""))


class PropagationTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block(CARDS.read_text(encoding="utf-8"))
        self.state = STATE.read_text(encoding="utf-8")

    def test_the_card_records_the_result_with_the_headline_figures(self):
        for phrase in ("Result: EXP-204", "`0.213111`", "`0.190444`", "`0.215500`", "`1.165603`", "`1.041629`",
                       "`1.178669`", "`0.965185`", "`0.969269`", "`0.959430`", "`0.997120`", "`0.827414`", "`1.005951`",
                       "`0.848887`", "`0.858014`", "`0.847734`", "`0.863611`", "`0.853889`", "`0.863889`",
                       "`0.558056`", "`0.182833`", "`0.217042`", "`0.316701`", "the kill does not fire",
                       "`src/` is untouched", "V-421"):
            self.assertIn(phrase, self.card, phrase)
        self.assertIn("refused", self.card)

    def test_the_docs_carry_the_same_verdict_and_figures(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and thirty", direction)
        self.assertIn("The kill does **not** fire", direction)
        self.assertIn("`1.165603`", direction)
        goals = GOALS.read_text(encoding="utf-8")
        self.assertIn("EXP-204 fitted a three-feature risk score", goals)
        self.assertIn("`0.863611`", goals)
        readme = README.read_text(encoding="utf-8")
        self.assertIn("EXP-204 (2026-12-14)", readme)
        self.assertIn("`1.178669`", readme)

    def test_the_state_page_carries_the_lead_the_checkpoint_and_the_receipt(self):
        self.assertIn("(eighty-six)", self.state)
        self.assertIn("`0.213111`", self.state)
        self.assertIn("eighty-six", self.state)
        self.assertIn("fitted risk ranks the balanced currency", self.state)
        self.assertIn("the fitted-risk ground is not closed", self.state.lower())
        self.assertIn("runs/suite-checkpoint-r167-job.json", self.state)
        self.assertIn("V-421", BUGLOG.read_text(encoding="utf-8"))
        self.assertIn("V-422", BUGLOG.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
