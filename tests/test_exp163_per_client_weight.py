"""EXP-163's card, instrument and report must be the rule it pre-registered, and nothing more.

The card fixes the four-weight ladder, the two-coordinate descriptor, the nearest-training-client rule, the bars and
the gates. This module binds those constants to the card, re-derives the rule's geometry from the declared clients so
the pre-registered distances cannot drift, and - once the report exists - re-derives every claim and the determination
from the run's own numbers.
"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from exp163_per_client_weight import (BAR, CLIENTS, DESCRIPTOR, HOLD, LADDER,  # noqa: E402
                                      TRAIN_BOARDS, TRAIN_CLIENTS, TRAIN_SEED, descriptor_vector)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp163-per-client-weight.json"
DIRECTION = ROOT / "docs" / "DIRECTION.md"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-163")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class PerClientWeightCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_rule(self):
        for phrase in ("`w in {1, 8, 16, 32}`", "`0.0000` from `tetrio-singleplayer`", "`0.3579`",
                       "`0.4440` from `tetra-league`", "`1.3461`", "`1.6459`", "`1.7901`", "`2.0337`", "`3.7586`",
                       "`4.0061`", "`0.018860`", "`0.020`", "`0.013346`", "`0.013649`", "`0.039503`",
                       "`240` **fresh** boards", "`480` per held-out", "`1,440` rows", "`1e-9`", "`25`-step cap",
                       "Population:", "Admission:", "- Kill:", "Cost:", "Disk:", "`4,608` MiB", "`7,200` s",
                       "`8,172` read passes", "pre-registered before its gated run",
                       "training_optima_are_not_uniform", "the_blind_rule_holds_every_held_out_client",
                       "the_blind_rule_finds_the_label_chosen_rung", "Artifact determination",
                       "per-client-rule-holds", "per-client-rule-partial", "per-client-rule-misses",
                       "rule-uniform", "space=\"v4b\""):
            self.assertIn(phrase, self.card, phrase)

    def test_the_ladder_and_the_descriptor_are_the_declared_ones(self):
        self.assertEqual(tuple(LADDER), (1, 8, 16, 32))
        self.assertEqual(tuple(DESCRIPTOR), ("cell", "capture"))
        self.assertEqual(HOLD, 0.020)
        self.assertEqual(BAR["margin"], 0.020)
        self.assertEqual(tuple(BAR["ladder"]), LADDER)
        self.assertEqual(tuple(BAR["descriptor"]), DESCRIPTOR)
        self.assertEqual(BAR["train_boards"], TRAIN_BOARDS)
        self.assertEqual(BAR["train_seed"], TRAIN_SEED)
        self.assertEqual(TRAIN_BOARDS, 240)
        self.assertEqual(TRAIN_SEED, 900000)
        self.assertEqual(BAR["deciding_boards"], 480)

    def test_the_rule_is_the_nearest_training_client(self):
        for phrase in ("nearest", "Euclidean", "smaller weight", "never reads a held-out label"):
            self.assertIn(phrase, self.card)
        self.assertIn("nearest", BAR["selection_rule"])

    def test_the_pre_registered_geometry_is_the_declared_clients(self):
        design = np.array([descriptor_vector(client) for client in REAL_MATCH_CLIENTS_V4])
        mean, deviation = design.mean(0), design.std(0)+1e-9
        self.assertAlmostEqual(mean[0], 29.666667, places=6)
        self.assertAlmostEqual(mean[1], 925.833333, places=6)
        self.assertAlmostEqual(deviation[0], 5.587685, places=6)
        self.assertAlmostEqual(deviation[1], 125.640249, places=6)
        standardised = (design-mean)/deviation
        positions = {client.name: index for index, client in enumerate(REAL_MATCH_CLIENTS_V4)}
        expected = {"realmatch_blueprint": {"realmatch_tetrio_singleplayer": 0.0000},
                    "realmatch_fourtris": {"realmatch_tetrio_singleplayer": 0.3579},
                    "realmatch_fourwide": {"realmatch_tetrio_tetra_league": 0.4440}}
        for client, nearest in expected.items():
            point = standardised[positions[client]]
            distances = {name: float(np.linalg.norm(point-standardised[positions[name]]))
                         for name in TRAIN_CLIENTS}
            (name, value), = nearest.items()
            self.assertAlmostEqual(distances[name], value, places=4, msg=f"{client} -> {name}")
            self.assertEqual(min(distances, key=distances.get), name, client)

    def test_the_gate_constants_are_the_banked_objects(self):
        self.assertEqual(BAR["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(BAR["baseline_pooled_f1"], 0.4556379977009091)
        self.assertEqual(BAR["control_pooled_f1"], 0.5676362609432364)
        self.assertEqual(BAR["exp162"]["pooled"]["w8"], 0.5787458776319734)
        committed = json.loads(read(ROOT / "docs" / "exp162-weight-ladder.json"))
        for name, value in BAR["exp162"]["client_median"]["w8"].items():
            self.assertEqual(value, committed["rungs"]["w8"]["client_median"][name])
        self.assertEqual(BAR["resolvable"]["train_mde_at_240"], 0.018860)


class PerClientWeightReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-163 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_rule_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-163")
        self.assertEqual(tuple(self.report["bar"]["ladder"]), LADDER)
        self.assertEqual(tuple(self.report["bar"]["descriptor"]), DESCRIPTOR)
        self.assertEqual(self.report["held_out"]["boards"], 1440)
        self.assertEqual(self.report["training"]["boards_per_client"], 240)
        self.assertEqual(sorted(self.report["training"]["clients"]), sorted(TRAIN_CLIENTS))
        self.assertFalse(self.report["void"])
        self.assertFalse(self.report["deployable"])

    def test_the_gates_are_all_green(self):
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        for name in ("w8", "w16", "w32"):
            self.assertIn(f"{name}_fit_reproduced", self.report["gates"])
            self.assertIn(f"{name}_medians_reproduce_from_rows", self.report["gates"])

    def test_the_rule_is_the_declared_nearest_client(self):
        applied = self.report["applied"]
        rule = self.report["rule"]["per_client"]
        for client, entry in applied.items():
            self.assertEqual(entry["predicted_weight"], rule[client]["predicted_weight"])
            nearest = rule[client]["nearest"]
            self.assertEqual(entry["predicted_weight"],
                             self.report["training"]["clients"][nearest]["optimum"])
            distances = rule[client]["distances"]
            self.assertEqual(nearest, min(distances, key=distances.get))

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        training = self.report["training"]["clients"]
        optima = {client: entry["optimum"] for client, entry in training.items()}
        uniform = len(set(optima.values())) == 1
        claims = self.report["claims"]
        self.assertEqual(claims["training_optima_are_not_uniform"]["verdict"],
                         "met" if not uniform else "refused")
        applied = self.report["applied"]
        for client, entry in applied.items():
            self.assertEqual(entry["clears_w8"], entry["median"] >= entry["incumbent_w8"]-HOLD)
            self.assertEqual(entry["finds_label_chosen"],
                             entry["median"] >= entry["label_chosen_median"]-HOLD)
            self.assertEqual(entry["label_chosen_median"],
                             max(self.report["held_out"]["medians"][rung]["client_median"][client]
                                 for rung in ("control_w1", "w8", "w16", "w32")))
        self.assertEqual(claims["the_blind_rule_holds_every_held_out_client"]["verdict"],
                         "met" if all(entry["clears_w8"] for entry in applied.values()) else "refused")
        self.assertEqual(claims["the_blind_rule_finds_the_label_chosen_rung"]["verdict"],
                         "met" if all(entry["finds_label_chosen"] for entry in applied.values()) else "refused")
        if uniform:
            expected = "rule-uniform"
        elif all(entry["clears_w8"] for entry in applied.values()) and all(
                entry["finds_label_chosen"] for entry in applied.values()):
            expected = "per-client-rule-holds"
        elif all(entry["clears_w8"] for entry in applied.values()):
            expected = "per-client-rule-partial"
        else:
            expected = "per-client-rule-misses"
        self.assertEqual(self.report["determination"]["kind"], expected)


if __name__ == "__main__":
    unittest.main()
