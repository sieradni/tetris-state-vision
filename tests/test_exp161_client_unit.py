"""EXP-161's record must be the client-unit card its author pre-registered, and nothing more.

The card names one weight, `1,440` deciding boards, the per-client bars, the resolution arithmetic that prices them and
the gates. This module keeps the report honest: the three banked reads and EXP-160's `720`-board prefix must reproduce
before any claim, the two same-kind holds must decide the claim while `fourwide` stays a direction check, a refusal
stays refused, and the determination is derived from the run's own numbers.
"""
import json
from pathlib import Path
import unittest

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from exp161_client_unit import pooled_entries  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp161-client-unit.json"
EXP160 = ROOT / "docs" / "exp160-repriced-union.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CORE = ROOT / "docs" / "CORE_GOALS.md"
CLIENTS = ("realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide")
GATES = ("baseline_reproduced", "exp160_prefix_reproduced", "population_is_the_declared_block",
         "record_board_median_reproduced", "record_client_medians_reproduced", "record_refit_reproduced",
         "weighted_path_reproduces_exp159_control")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-161")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class ClientUnitTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_population_weight_and_bars_before_the_run(self):
        for phrase in ("`1,440` boards", "`480` per held-out client", "`w = 8`", "`0.012946`", "`0.013044`",
                       "`0.040271`", "`+0.030`", "base(median) - 0.020", "base(median) + 0.020",
                       "0.5400303927057506", "0.4556379977009091",
                       "0.5676362609432364", "0.581148938130557", "`client_unit_resolves`",
                       "`client_unit_moves_are_separable`", "Artifact determination",
                       "pre-registered before its gated run", "`4,608` MiB", "`3,600` s", "`7,200` s",
                       "Pre-run amendment", "20261119",
                       "space=\"v4b\"", "direction check", "`1,950` boards per client"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_gate_constants_are_the_banked_objects(self):
        report = json.loads(read(EXP160))
        totals = report["population"]["totals"]
        prefix = self.report["bar"]["exp160_prefix"]
        self.assertEqual(prefix["pooled"], totals["w8"]["pooled_f1"])
        self.assertEqual(prefix["refit"], totals["repro_540"]["pooled_f1"])
        self.assertEqual(prefix["control"], totals["control_w1"]["pooled_f1"])
        self.assertEqual(self.report["bar"]["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(self.report["bar"]["baseline_pooled_f1"], 0.4556379977009091)
        self.assertEqual(self.report["bar"]["control_pooled_f1"], 0.5676362609432364)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-161")
        weight = self.report["weight"]
        self.assertEqual(weight["declared"], 8)
        self.assertEqual(weight["control"], 1)
        self.assertEqual(weight["rung"], "w8")
        self.assertEqual(weight["selection_rule"], self.report["bar"]["selection_rule"])
        bar = self.report["bar"]
        self.assertEqual(bar["margin"], 0.030)
        self.assertEqual(bar["hold"], 0.020)
        self.assertEqual(bar["fourwide_margin"], 0.020)
        self.assertEqual(bar["deciding_boards"], 480)
        self.assertEqual(bar["prefix_boards"], 240)
        self.assertEqual(bar["gate_boards"], 40)
        self.assertEqual(bar["weight"], 8)
        self.assertEqual(bar["corpus_cases"], 6912)
        self.assertIn("EXP-160", bar["replaces"])

    def test_the_bars_sit_above_their_own_resolution(self):
        resolvable = self.report["bar"]["resolvable"]
        self.assertEqual(resolvable["cases"], 1440)
        self.assertAlmostEqual(resolvable["pooled_mde"], 0.014822, places=6)
        for client, entry in resolvable["per_client"].items():
            # The card pre-registers its MDEs to six decimals, so the halving is pinned at that declared precision
            # rather than at full float resolution (V-383).
            self.assertAlmostEqual(entry["mde"], entry["mde_at_240"]/2**0.5, places=5, msg=client)
        holds = [resolvable["per_client"][client]["mde"] for client in CLIENTS
                 if client != "realmatch_fourwide"]
        self.assertTrue(all(self.report["bar"]["hold"] > mde for mde in holds))
        self.assertGreater(resolvable["per_client"]["realmatch_fourwide"]["mde"],
                           self.report["bar"]["fourwide_margin"])
        self.assertEqual(resolvable["fourwide_decision_boards"], 1950)

    def test_the_four_reads_are_reproduced_before_any_claim(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), list(GATES))
        self.assertTrue(all(gates.values()), gates)
        self.assertFalse(self.report["void"])
        gate = self.report["gate_population"]
        self.assertEqual(gate["boards"], 120)
        self.assertAlmostEqual(gate["totals"]["deployed"]["pooled_f1"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(gate["totals"]["repro_540"]["pooled_f1"], 0.5400303927057506, places=6)
        self.assertAlmostEqual(gate["totals"]["control_w1"]["pooled_f1"], 0.5676362609432364, places=6)
        prefix = self.report["prefix"]
        self.assertEqual(prefix["boards_per_client"], 240)
        self.assertTrue(prefix["reproduced"])
        self.assertAlmostEqual(prefix["pooled"]["w8"], prefix["exp160"]["pooled"], places=9)

    def test_the_claim_is_read_on_480_boards_per_client(self):
        population = self.report["population"]
        self.assertEqual(population["boards"], 1440)
        self.assertEqual(population["boards_per_client"], 480)
        self.assertEqual(population["prefix_boards_per_client"], 240)
        self.assertEqual(len(self.report["boards"]), 1440)
        self.assertEqual(len({row["client"] for row in self.report["boards"]}), 3)
        for row in self.report["boards"]:
            self.assertEqual(row["prefix"], row["index"] < 240)
        self.assertEqual(population["totals"]["w8"]["weight"], 8)
        self.assertEqual(population["totals"]["w8"]["cells"], 1490400)
        cells = self.report["cells"]
        self.assertEqual(cells["same_kind"]+cells["corpus"], cells["total"])

    def test_the_two_holds_decide_and_fourwide_does_not(self):
        rung = self.report["rung"]
        checks = rung["checks"]
        holds = checks["client_holds"]
        self.assertEqual(sorted(holds), list(CLIENTS))
        for client in CLIENTS:
            direction = client == "realmatch_fourwide"
            self.assertEqual(holds[client]["direction"], direction)
            expected = holds[client]["base"]+(0.020 if direction else -0.020)
            self.assertAlmostEqual(holds[client]["floor"], expected, places=12)
            self.assertEqual(holds[client]["clears"], holds[client]["value"] >= holds[client]["floor"])
        self.assertEqual(checks["fourwide_clears"], holds["realmatch_fourwide"]["clears"])
        self.assertEqual(checks["met"], bool(checks["pooled_clears"] and holds["realmatch_blueprint"]["clears"]
                                            and holds["realmatch_fourtris"]["clears"]))
        self.assertEqual(rung["met"], checks["met"])
        claim = self.report["claims"]["client_unit_resolves"]
        self.assertEqual(claim["verdict"], "void" if self.report["void"] else ("met" if checks["met"] else "refused"))

    def test_the_separability_shape_follows_the_runs_own_numbers(self):
        per_client = self.report["resolution"]["per_client"]
        self.assertEqual(len(per_client), 3)
        for client, entry in per_client.items():
            self.assertEqual(entry["cases"], 480)
            self.assertEqual(entry["separable"], abs(entry["mean"]) > entry["mde"])
        separated = [client for client, entry in per_client.items() if entry["separable"]]
        claim = self.report["claims"]["client_unit_moves_are_separable"]
        self.assertEqual(claim["verdict"], "met" if len(separated) == 3 else "refused")
        self.assertEqual(claim["separated"], sorted(separated))
        self.assertEqual(self.report["resolution"]["cases"], 1440)

    def test_the_determination_follows_from_the_runs_own_numbers(self):
        observed = self.report["resolution"]["observed"]
        per_client = self.report["resolution"]["per_client"]
        separated = [client for client, entry in per_client.items() if entry["separable"]]
        cap = [name for name in ("repro_540", "control_w1", "w8")
               if self.report["population"]["totals"][name]["iterations"] >= 25]
        self.assertEqual(cap, [], "a head hit the fit-budget cap; the determination must then be the budget one")
        if len(separated) >= 2:
            expected = "client-unit-effect"
        elif abs(observed["mean"]) > observed["mde"]:
            expected = "pooled-only-effect"
        else:
            expected = "statistical-artifact"
        self.assertEqual(self.report["determination"]["kind"], expected)

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])

    def test_the_pages_carry_the_result_and_the_next_lever(self):
        for page in (read(DIRECTION), read(PLAN), read(CORE), read(STATE)):
            self.assertIn("EXP-161", page)
        self.assertIn("docs/exp161-client-unit.json", read(STATE))


class PrefixPoolingTests(unittest.TestCase):
    """The prefix gate pools only the declared boards; `r3` crashed here and wrote no number."""

    def test_the_prefix_pooling_uses_the_declared_boards_only(self):
        entries = [
            {"truth": np.array([True, True]), "base": np.array([True, False]),
             "rungs": {"w8": np.array([True, True])}, "prefix": True},
            {"truth": np.array([False, False]), "base": np.array([True, True]),
             "rungs": {"w8": np.array([False, False])}, "prefix": True},
            {"truth": np.array([True, True]), "base": np.array([False, False]),
             "rungs": {"w8": np.array([True, True])}, "prefix": False},
        ]
        ahead = [entry for entry in entries if entry["prefix"]]
        self.assertEqual(len(ahead), 2)
        self.assertEqual(pooled_entries(ahead, "w8"), 1.0)
        self.assertLess(pooled_entries(entries, "base"), pooled_entries(ahead, "base"))
        self.assertEqual(pooled_entries(entries, "w8"), 1.0)


if __name__ == "__main__":
    unittest.main()
