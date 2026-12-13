"""EXP-170's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the silhouette hold read, its one declared empty rule, the block, the four claims and the nine gates.
This module binds those constants to the card and - once the report exists - re-derives every claim and the
determination from its numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from exp164_panel_icon import HOLDOUT, TRAIN  # noqa: E402
from exp170_hold_silhouette import (BAR, BOARDS, DECIDE_SEED, EMPTY_BAR, EXP164_EXACT, EXP164_PENALTY,  # noqa: E402
                                    FIT_SEED, GAIN_BAR, IDENTITY_BAR, INK_FLOOR, POOLED_EMPTY_BAR, STRIDE)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp170-hold-silhouette.json"
PILOT = ROOT / "docs" / "exp170-hold-pilot.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-170")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class HoldCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp170_hold_silhouette.py`", "`_draw_hold`",
                       "`rotated_shape(piece, 0)`", "`EMPTY`", "920000 + client_index*1000 + index",
                       "930000 + client_index*1000 + index", "`240` boards", "`720`", "`1,768`", "`0.031`",
                       "`+0.20`", "`0.90`", "`0.95`", "`0.10`",
                       "the_hold_piece_is_named_on_every_held_out_client", "the_empty_hold_is_named",
                       "the_silhouette_is_not_worse_per_board", "the_silhouette_gain_is_real_on_the_block",
                       "Population:", "Admission:", "- Kill:", "- Cost:", "- Disk:", "Artifact determination",
                       "hold-reads", "hold-partial", "hold-fails", "void", "`1,536` MiB", "`1,800` s",
                       "`2,000` work items", "`docs/exp170-hold-pilot.json`"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 240)
        self.assertEqual(FIT_SEED, 920000)
        self.assertEqual(DECIDE_SEED, 930000)
        self.assertEqual(STRIDE, 1000)
        self.assertEqual(INK_FLOOR, 0.10)
        self.assertEqual((IDENTITY_BAR, EMPTY_BAR, POOLED_EMPTY_BAR, GAIN_BAR), (0.90, 0.90, 0.95, 0.20))
        self.assertEqual(BAR["boards_per_client"], BOARDS)
        self.assertEqual(BAR["silhouette"]["ink_floor"], INK_FLOOR)
        self.assertEqual([entry["bar"] for entry in BAR["claims"].values()], [0.90, 0.90, 0.0, 0.20])
        self.assertEqual(EXP164_PENALTY, 0.1)
        self.assertEqual(sorted(EXP164_EXACT), sorted(HOLDOUT))

    def test_the_population_is_the_declared_clients(self):
        self.assertEqual(sorted(TRAIN), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                               if not client.held_out))
        self.assertEqual(sorted(HOLDOUT), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                                 if client.held_out))
        self.assertFalse(set(TRAIN) & set(HOLDOUT))

    def test_the_pilot_is_the_admission_measurement_the_card_cites(self):
        if not PILOT.is_file():
            self.skipTest("the pilot report is not committed")
        pilot = json.loads(read(PILOT))
        self.assertEqual(pilot["seed"], 982000)
        self.assertEqual(pilot["clients"]["realmatch_fourwide"]["empty_recall"], 1.0)
        self.assertEqual(pilot["accuracy"], 1.0)


class HoldReportTests(unittest.TestCase):
    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-170 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-170")
        self.assertEqual(self.report["block"]["boards_per_client"], BOARDS)
        self.assertEqual(sorted(self.report["silhouette"]["clients"]), sorted(HOLDOUT))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertEqual(tuple(self.report["claims"]), tuple(BAR["claims"]))

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        held = self.report["silhouette"]["clients"]
        paired = self.report["paired"]["per_client"]
        claims = self.report["claims"]
        identity = all(entry["exact_accuracy"] >= 0.90 for entry in held.values())
        empty = all(entry["empty_recall"] is not None and entry["empty_recall"] >= 0.90 for entry in held.values())
        pooled_empty_boards = sum(entry["empty_boards"] for entry in held.values())
        pooled_empty_hits = sum(entry["empty_called_empty"] for entry in held.values())
        empty = bool(empty and pooled_empty_boards
                     and pooled_empty_hits/pooled_empty_boards >= 0.95)
        not_worse = all(row["difference"] >= 0.0 for row in paired.values())
        pooled = self.report["paired"]["pooled_difference"] >= 0.20
        self.assertEqual(claims["the_hold_piece_is_named_on_every_held_out_client"]["verdict"],
                         "met" if identity else "refused")
        self.assertEqual(claims["the_empty_hold_is_named"]["verdict"], "met" if empty else "refused")
        self.assertEqual(claims["the_silhouette_is_not_worse_per_board"]["verdict"],
                         "met" if not_worse else "refused")
        self.assertEqual(claims["the_silhouette_gain_is_real_on_the_block"]["verdict"],
                         "met" if pooled else "refused")
        for name, entry in held.items():
            self.assertAlmostEqual(entry["exact_accuracy"], entry["exact"]/entry["boards"], places=12, msg=name)
        for name, row in paired.items():
            self.assertAlmostEqual(row["difference"], row["silhouette"]-row["incumbent"], places=12, msg=name)
            self.assertEqual(row["incumbent_exact"], self.report["incumbent"]["clients"][name]["exact"], name)
        verdicts = [identity, empty, not_worse, pooled]
        if self.report["void"]:
            expected = "void"
        elif all(verdicts):
            expected = "hold-reads"
        elif any(verdicts):
            expected = "hold-partial"
        else:
            expected = "hold-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)


if __name__ == "__main__":
    unittest.main()
