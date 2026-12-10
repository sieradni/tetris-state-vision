"""EXP-162's card and instrument must be the ladder it pre-registered, and nothing more.

The card names two rungs, one control, the same `1,440`-board population EXP-161 declares, the four components and
a selection rule that cannot be changed after the result. This module binds those constants to the card so the
ladder cannot be widened, re-priced or selected post hoc, and - when the report exists - it re-derives the two
verdicts and the determination from the run's own numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from exp162_weight_ladder import BAR, RUNGS  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp162-weight-ladder.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CLIENTS = ("realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-162")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class WeightLadderCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_ladder(self):
        for phrase in ("`w = 16`", "`w = 32`", "`1,440` boards", "`480` per held-out", "base(pooled) + 0.030",
                       "base(median) - 0.020", "base(median) + 0.020", "direction check",
                       "0.4556379977009091", "0.5400303927057506", "0.5676362609432364",
                       "0.5787458776319734", "0.5375370309136429", "0.581148938130557", "1e-9",
                       "Population:", "Admission:", "- Kill:", "Cost:", "Disk:",
                       "pre-registered before its gated run", "`4,608` MiB", "`7,200` s",
                       "a_global_weight_holds_all_three", "the_trade_is_opposed_at_every_rung",
                       "Artifact determination", "space=\"v4b\""):
            self.assertIn(phrase, self.card, phrase)

    def test_the_selection_rule_is_the_smallest_clearing_rung(self):
        self.assertIn("smallest", self.card)
        self.assertIn("selects nothing", self.card)
        self.assertEqual(tuple(BAR["rungs"]), RUNGS)
        self.assertIn("smallest declared rung that clears all four components is selected", BAR["selection_rule"])

    def test_the_bars_sit_above_their_own_resolution(self):
        resolvable = BAR["resolvable"]
        self.assertEqual(resolvable["cases"], 1440)
        self.assertAlmostEqual(resolvable["pooled_mde"], 0.014678, places=6)
        for client, entry in resolvable["per_client"].items():
            self.assertGreater(entry["sd"], entry["mde"])
            self.assertGreater(entry["mde"], 0.0)
        for client in ("realmatch_blueprint", "realmatch_fourtris"):
            self.assertGreater(BAR["hold"], resolvable["per_client"][client]["mde"], client)
        self.assertGreater(resolvable["per_client"]["realmatch_fourwide"]["mde"], BAR["fourwide_margin"])
        self.assertEqual(resolvable["fourwide_decision_boards"], 1950)

    def test_the_gate_constants_are_the_banked_objects(self):
        report = json.loads(read(ROOT / "docs" / "exp161-client-unit.json"))
        self.assertEqual(BAR["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(BAR["baseline_pooled_f1"], 0.4556379977009091)
        self.assertEqual(BAR["control_pooled_f1"], 0.5676362609432364)
        self.assertEqual(BAR["exp161_reproduction"]["pooled"], report["rung"]["pooled_f1"])
        self.assertEqual(BAR["exp161_reproduction"]["base_pooled"], report["base"]["pooled_f1"])
        self.assertEqual(BAR["exp161_reproduction"]["board_median"], report["rung"]["board_median"])
        self.assertEqual(BAR["exp161_reproduction"]["client_median"], report["rung"]["client_median"])
        self.assertEqual(BAR["exp160_prefix"],
                         json.loads(read(ROOT / "docs" / "exp161-client-unit.json"))["bar"]["exp160_prefix"]["pooled"])


class WeightLadderReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-162 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_ladder_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-162")
        self.assertEqual(tuple(self.report["bar"]["rungs"]), RUNGS)
        self.assertEqual(self.report["bar"]["margin"], 0.030)
        self.assertEqual(self.report["bar"]["hold"], 0.020)
        self.assertEqual(self.report["population"]["boards"], 1440)
        self.assertEqual(len(self.report["boards"]), 1440)
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        self.assertFalse(self.report["void"])
        for row in self.report["boards"]:
            self.assertEqual(row["prefix"], row["index"] < 240)

    def test_the_selection_is_the_smallest_clearing_rung(self):
        readings = self.report["rungs"]
        clearing = [name for name in ("w16", "w32") if readings[name]["checks"]["met"]]
        self.assertEqual(self.report["claims"]["a_global_weight_holds_all_three"]["clearing"], clearing)
        self.assertEqual(self.report["ladder"]["selected"], clearing[0] if clearing else None)
        self.assertEqual(self.report["claims"]["a_global_weight_holds_all_three"]["verdict"],
                         "met" if clearing else "refused")
        self.assertEqual(self.report["deployable"], bool(clearing))

    def test_the_components_are_the_declared_ones(self):
        base = self.report["base"]
        for name, reading in self.report["rungs"].items():
            checks = reading["checks"]
            self.assertAlmostEqual(checks["pooled_min"], base["pooled_f1"]+0.030, places=12)
            self.assertEqual(checks["pooled_clears"], checks["pooled"] >= checks["pooled_min"])
            for client, entry in checks["client_holds"].items():
                direction = client == "realmatch_fourwide"
                self.assertEqual(entry["direction"], direction)
                self.assertAlmostEqual(entry["floor"], entry["base"]+(0.020 if direction else -0.020), places=12)
                self.assertEqual(entry["clears"], entry["value"] >= entry["floor"])
            self.assertEqual(checks["met"], bool(checks["pooled_clears"] and checks["client_holds_clear"]
                                                 and checks["fourwide_clears"]))

    def test_the_shape_and_the_determination_follow_the_runs_numbers(self):
        opposed = all(reading["resolution"]["opposed"] for reading in self.report["rungs"].values())
        claim = self.report["claims"]["the_trade_is_opposed_at_every_rung"]
        self.assertEqual(claim["verdict"], "met" if opposed else "refused")
        for name, reading in self.report["rungs"].items():
            separated = reading["resolution"]["separated"]
            means = [reading["resolution"]["per_client"][client]["mean"] for client in separated]
            expected = len(separated) >= 2 and min(means) < 0 < max(means)
            self.assertEqual(reading["resolution"]["opposed"], expected, name)
        clearing = [name for name in ("w16", "w32") if self.report["rungs"][name]["checks"]["met"]]
        cap = [name for name, reading in self.report["rungs"].items() if reading["iterations"] >= 25]
        if cap:
            expected = "fit-budget-artifact"
        elif clearing:
            expected = "global-weight-holds"
        elif opposed:
            expected = "trade-wall"
        else:
            expected = "weight-window-closed"
        self.assertEqual(self.report["determination"]["kind"], expected)


if __name__ == "__main__":
    unittest.main()
