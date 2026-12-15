"""EXP-205's verdict, pinned: the pooled target collapses to the margin rule and the kill does not fire.

The card refitted EXP-204's three label-free features - softmax occupancy density, mean `|logit|` margin, three-view
disagreement - to the board's **pooled** per-cell error rate against the fit median, with no client or family label anywhere.
At coverage `0.75` the fitted score settles `0.180611`/`0.181167`/`0.182833` against the margin control's `0.182833` (pooled
ratios `0.987846`/`0.990884`/`1.000000`, balanced `0.999279`/`1.001746`/`1.000000`, bar `0.80`), and `0.151167`/`0.151167`/
`0.147833` at `0.50` (pooled ratios `0.696487`/`0.696487`/`0.681129`, balanced `1.003637`/`1.003637`/`0.950765`). The per-client
bound is met (`fourwide` improves by `0.022625`-`0.042625`). The weights put most on the margin (`1.285510`/`0.906824`/
`1.626741` against density `-1.385625`/`-1.022600`/`-0.141332`) and seed `2` settles the identical set. The AUROC for the median
split is `0.521389`/`0.521944`/`0.556111`, above the kill's `0.520` bar, so both claims are refused and the kill does **not**
fire. `src/` takes nothing and the deployed read settles every cell.

The module also pins the label-free exclusion the workspace guard does not enforce itself (V-421): the feature and score
functions take only the read's own arrays, and the only supervision is the fit boards' pooled per-cell error rate.
"""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp205-pooled-board-risk.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
SCRIPT = ROOT / "scripts" / "exp205_pooled_board_risk.py"
SEEDS = ("0", "1", "2")

POPULATION = 0.217042
POPULATION_BALANCED = 0.316701
CANDIDATE = (0.180611, 0.181167, 0.182833)
CONTROL = 0.182833
RATIO = (0.987846, 0.990884, 1.000000)
BALANCED_RATIO = (0.999279, 1.001746, 1.000000)
LOW = (0.151167, 0.151167, 0.147833)
LOW_RATIO = (0.696487, 0.696487, 0.681129)
LOW_BALANCED_RATIO = (1.003637, 1.003637, 0.950765)
AUROC = (0.521389, 0.521944, 0.556111)
CONTROL_AUROC = 0.558056
GATES = ("base_reproduced", "shipped_board_median_reproduced", "margin_control_reproduces_exp203",
         "density_arm_reproduces_exp203", "fit_target_is_the_pooled_rate", "coverage_matched",
         "median_split_has_two_classes", "confidence_is_label_free")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-205 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


def card_block(text):
    start = text.index("## EXP-205")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-205")
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["attribution"], "pooled-target-fails")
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

    def test_both_claims_are_refused_with_their_numbers(self):
        self.assertEqual(self.report["verdicts"],
                         {"the_pooled_target_ranks_the_reads_errors": "refused",
                          "the_pooled_target_beats_chance_at_its_own_coverage": "refused"})
        for index, block in enumerate(SEEDS):
            claims = self.report["seeds"][block]["claims"]
            one = claims["the_pooled_target_ranks_the_reads_errors"]
            self.assertFalse(one["clears"])
            self.assertAlmostEqual(one["candidate"], CANDIDATE[index], places=6)
            self.assertAlmostEqual(one["ratio_to_control"], RATIO[index], places=6)
            self.assertAlmostEqual(one["balanced_ratio_to_control"], BALANCED_RATIO[index], places=6)
            self.assertFalse(one["ratio_met"])
            self.assertFalse(one["balanced_met"])
            self.assertTrue(one["clients_held"])
            two = claims["the_pooled_target_beats_chance_at_its_own_coverage"]
            self.assertFalse(two["clears"])
            self.assertAlmostEqual(two["candidate"], LOW[index], places=6)
            self.assertAlmostEqual(two["ratio_to_population"], LOW_RATIO[index], places=6)
            self.assertAlmostEqual(two["balanced_ratio_to_population"], LOW_BALANCED_RATIO[index], places=6)
            self.assertTrue(two["ratio_met"])
            self.assertFalse(two["balanced_met"])

    def test_the_per_client_bound_is_met_and_fourwide_improves(self):
        for block in SEEDS:
            clients = self.report["seeds"][block]["per_client"]
            for name, row in clients.items():
                self.assertLessEqual(row["change"], 0.020, (block, name))
            self.assertLess(clients["realmatch_fourwide"]["change"], -0.020)

    def test_the_fit_collapses_to_the_margin_rule(self):
        for block in SEEDS:
            weights = self.report["seeds"][block]["fit"]["weights"]
            self.assertGreater(weights[1], abs(weights[0]) if block == "2" else weights[0])
        self.assertAlmostEqual(self.report["seeds"]["2"]["claims"]["the_pooled_target_ranks_the_reads_errors"]
                               ["ratio_to_control"], 1.0, places=6)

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
        supervision = self.report["bar"]["supervision"]
        self.assertIn("fit boards only", supervision)
        self.assertIn("no client name, no family name, no held-out board", supervision)
        self.assertNotIn("client", json.dumps(self.report["seeds"]["0"]["fit"]).replace("fit boards", ""))


class PropagationTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block(CARDS.read_text(encoding="utf-8"))
        self.state = STATE.read_text(encoding="utf-8")

    def test_the_card_records_the_result_with_the_headline_figures(self):
        for phrase in ("Result: EXP-205", "`0.180611`", "`0.181167`", "`0.182833`", "`0.987846`", "`0.990884`",
                       "`1.000000`", "`0.999279`", "`1.001746`", "`0.151167`", "`0.147833`", "`0.696487`",
                       "`0.681129`", "`1.003637`", "`0.950765`", "`0.521389`", "`0.521944`", "`0.556111`",
                       "`0.558056`", "`0.217042`", "`0.316701`", "the kill does not fire", "`src/` is", "V-419"):
            self.assertIn(phrase, self.card, phrase)
        self.assertIn("refused", self.card)

    def test_the_docs_carry_the_same_verdict_and_figures(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and thirty-one", direction)
        self.assertIn("The kill does **not** fire", direction)
        self.assertIn("`0.987846`", direction)
        goals = GOALS.read_text(encoding="utf-8")
        self.assertIn("EXP-205 fitted the same risk to the pooled per-cell rate", goals)
        self.assertIn("`0.521389`", goals)
        readme = README.read_text(encoding="utf-8")
        self.assertIn("EXP-205 (2026-12-14)", readme)
        self.assertIn("`1.000000`", readme)

    def test_the_state_page_carries_the_lead_the_checkpoint_and_the_receipt(self):
        self.assertIn("(eighty-seven)", self.state)
        self.assertIn("`0.180611`", self.state)
        self.assertIn("the pooled target collapses to the margin rule", self.state.lower())
        self.assertIn("the kill does not fire", self.state.lower())
        self.assertIn("runs/suite-checkpoint-r168-job.json", self.state)


if __name__ == "__main__":
    unittest.main()
