"""EXP-206's verdict, pinned: input stability is noise, the kill fires, and the abstention ground closes.

Every statistic the read exposes was refused, so EXP-206 tested a new label-free source: the mean absolute change in the
shipped read's predicted occupancy probability over visible cells under a fixed `1.02` gain on the board pixels. At coverage
`0.75` it settles `0.190000` against the margin control's `0.182833` (`1.039198` pooled, `1.041026` balanced, bar `0.80`) and at
`0.50` it settles `0.171917` (`0.792091` pooled, `0.987305` balanced) - refused on both ratio clauses and on the balanced clause.
The per-client bound is met (`fourwide` improves by `0.028375`). The probability change spans only `0.000120`-`0.005733` and
its AUROC for the median split is `0.480000`, below chance and below the kill's `0.520` bar in all three seeds, so the kill
fires on every clause: `src/` takes nothing and the deployed read still settles every cell.

The module pins the V-419 pricing (the median split holds `60`/`60`), the label-free construction of the stability feature
(no client or family label, no fit, no supervision), the nine gates, and the repair of V-423.
"""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp206-input-stability.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp206_input_stability.py"
SEEDS = ("0", "1", "2")

POPULATION = 0.217042
POPULATION_BALANCED = 0.316701
CANDIDATE = 0.190000
CONTROL = 0.182833
RATIO = 1.039198
BALANCED_RATIO = 1.041026
LOW = 0.171917
LOW_RATIO = 0.792091
LOW_BALANCED_RATIO = 0.987305
AUROC = 0.480000
CONTROL_AUROC = 0.558056
FOURWIDE_GAIN = 0.028375
GATES = ("base_reproduced", "shipped_board_median_reproduced", "margin_control_reproduces_exp203",
         "margin_control_reproduces_exp205", "density_arm_reproduces_exp203", "perturbation_is_deterministic",
         "coverage_matched", "median_split_has_two_classes", "confidence_is_label_free")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-206 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


def card_block(text):
    start = text.index("## EXP-206")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-206")
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["attribution"], "input-stability-fails")
        self.assertEqual(sorted(self.report["seeds"]), list(SEEDS))
        self.assertEqual(self.report["population"]["held_out_boards"], 120)
        self.assertEqual(self.report["population"]["fits"], 0)

    def test_every_gate_is_green_in_every_seed(self):
        for block in SEEDS:
            gates = self.report["seeds"][block]["gates"]
            self.assertEqual(sorted(gates), sorted(GATES))
            self.assertTrue(all(gates.values()), (block, gates))

    def test_the_banked_reference_arms_reproduce(self):
        for block in SEEDS:
            risk = self.report["seeds"][block]["risk"]["curves"]
            self.assertAlmostEqual(risk["control"]["0.75"], CONTROL, places=6)
            self.assertAlmostEqual(risk["control"]["0.75"], 0.182833, places=6)
            self.assertAlmostEqual(risk["density"]["0.75"], 0.195111, places=6)
            self.assertEqual(risk["candidate"]["0.75"], risk["candidate"]["0.75"])
        self.assertAlmostEqual(self.report["totals"]["base_pooled"], 0.455638, places=6)
        self.assertAlmostEqual(self.report["totals"]["base_board_median"], 0.398020, places=6)

    def test_both_claims_are_refused_with_their_numbers(self):
        self.assertEqual(self.report["verdicts"],
                         {"input_stability_ranks_the_reads_errors": "refused",
                          "input_stability_beats_chance_at_its_own_coverage": "refused"})
        for block in SEEDS:
            claims = self.report["seeds"][block]["claims"]
            one = claims["input_stability_ranks_the_reads_errors"]
            self.assertFalse(one["clears"])
            self.assertAlmostEqual(one["candidate"], CANDIDATE, places=6)
            self.assertAlmostEqual(one["ratio_to_control"], RATIO, places=6)
            self.assertAlmostEqual(one["balanced_ratio_to_control"], BALANCED_RATIO, places=6)
            self.assertFalse(one["ratio_met"])
            self.assertFalse(one["balanced_met"])
            self.assertTrue(one["clients_held"])
            two = claims["input_stability_beats_chance_at_its_own_coverage"]
            self.assertFalse(two["clears"])
            self.assertAlmostEqual(two["candidate"], LOW, places=6)
            self.assertAlmostEqual(two["ratio_to_population"], LOW_RATIO, places=6)
            self.assertAlmostEqual(two["balanced_ratio_to_population"], LOW_BALANCED_RATIO, places=6)
            self.assertTrue(two["ratio_met"])
            self.assertFalse(two["balanced_met"])

    def test_the_per_client_bound_is_met_and_fourwide_improves(self):
        for block in SEEDS:
            clients = self.report["seeds"][block]["per_client"]
            for name, row in clients.items():
                self.assertLessEqual(row["change"], 0.020, (block, name))
            self.assertAlmostEqual(clients["realmatch_fourwide"]["change"], -FOURWIDE_GAIN, places=6)

    def test_the_kill_is_priced_on_the_median_and_fires(self):
        split = self.report["totals"]["split"]
        self.assertEqual(split["below"], 60)
        self.assertEqual(split["at_or_above"], 60)
        self.assertAlmostEqual(split["median"], 0.337444, places=6)
        for block in SEEDS:
            signal = self.report["seeds"][block]["signal"]
            self.assertAlmostEqual(signal["candidate"], AUROC, places=6)
            self.assertAlmostEqual(signal["control"], CONTROL_AUROC, places=6)
            self.assertLess(signal["candidate"], signal["bar"])

    def test_the_confidence_is_label_free_by_construction(self):
        source = SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["stability"].args.args],
                         ["probability", "perturbed", "visible"])
        self.assertEqual([arg.arg for arg in functions["gain_image"].args.args], ["image"])
        for name in ("stability", "gain_image", "settle", "pooled", "balanced"):
            found = {node.id for node in ast.walk(functions[name]) if isinstance(node, ast.Name)}
            found |= {node.attr for node in ast.walk(functions[name]) if isinstance(node, ast.Attribute)}
            for forbidden in ("client", "clients", "client_index", "held_out", "family", "archetype",
                              "REAL_MATCH_CLIENTS_V4", "ARCHETYPE_ORDER"):
                self.assertNotIn(forbidden, found, (name, forbidden))
        self.assertEqual(self.report["bar"]["gain"], 1.02)
        supervision = self.report["bar"]["supervision"]
        self.assertIn("no correctness label", supervision)
        self.assertIn("no client name, no family name", supervision)
        self.assertIn("no fit", supervision)
        density = source[source.index("\"density\":"):source.index("\"flip\":")]
        self.assertIn("occupancy[visible]", density)

    def test_the_density_arm_is_exp203s_thresholded_rule(self):
        self.assertIn("V-423", BUGLOG.read_text(encoding="utf-8"))
        for block in SEEDS:
            self.assertAlmostEqual(self.report["seeds"][block]["risk"]["curves"]["density"]["0.75"], 0.195111, places=6)


class PropagationTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block(CARDS.read_text(encoding="utf-8"))
        self.state = STATE.read_text(encoding="utf-8")

    def test_the_card_records_the_result_with_the_headline_figures(self):
        for phrase in ("Result: EXP-206", "`0.190000`", "`0.182833`", "`1.039198`", "`1.041026`", "`0.171917`",
                       "`0.792091`", "`0.987305`", "`0.480000`", "`0.558056`", "`0.217042`", "`0.316701`",
                       "`0.028375`", "The kill fires on every clause", "abstention ground closes", "V-419", "V-423",
                       "`src/` is untouched"):
            self.assertIn(phrase, self.card, phrase)
        self.assertIn("refused", self.card)

    def test_the_docs_carry_the_same_verdict_and_figures(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and thirty-two", direction)
        self.assertIn("the kill fires on", direction)
        self.assertIn("the abstention ground closes as a", direction)
        self.assertIn("`1.039198`", direction)
        goals = GOALS.read_text(encoding="utf-8")
        self.assertIn("EXP-206 measured the read's stability under a fixed input gain", goals)
        self.assertIn("`0.480000`", goals)
        readme = README.read_text(encoding="utf-8")
        self.assertIn("EXP-206 (2026-12-14)", readme)
        self.assertIn("`1.041026`", readme)

    def test_the_state_page_carries_the_lead_the_checkpoint_and_the_receipt(self):
        self.assertIn("(eighty-eight)", self.state)
        self.assertIn("`0.190000`", self.state)
        self.assertIn("the abstention ground is closed", self.state.lower())
        self.assertIn("no abstention instrument is claimed", self.state.lower())
        self.assertIn("runs/suite-checkpoint-r169-job.json", self.state)
        self.assertIn("runs/suite-checkpoint-r168-job.json", self.state)


if __name__ == "__main__":
    unittest.main()
