"""EXP-169's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the silhouette read, the block, the three claims and the eight gates. This module binds those constants to
the card and - once the report exists - re-derives every claim and the determination from its numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from exp165_queue_panel import HOLDOUT, TRAIN  # noqa: E402
from exp169_silhouette_slots import BAR, BOARDS, DECIDE_SEED, FIT_SEED, STRIDE  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp169-silhouette-slots.json"
PILOT = ROOT / "docs" / "exp169-shape-pilot.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-169")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class SilhouetteCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp169_silhouette_slots.py`",
                       "Granted versus measured", "deterministic instrument", "`_mini_icon`", "`rotated_shape(piece, 0)`",
                       "920000 + client_index*1000 + index", "930000 + client_index*1000 + index", "`240` boards",
                       "`2,880`", "`1,768`", "`0.006`", "`0.90`", "`0.020`",
                       "the_silhouette_reads_every_held_out_client", "the_silhouette_is_not_worse_on_any_held_out_client",
                       "the_silhouette_gain_is_real_on_the_pool", "Population:", "Admission:", "- Kill:", "- Cost:",
                       "- Disk:", "Artifact determination", "silhouette-reads", "silhouette-partial",
                       "silhouette-fails", "void", "`1,536` MiB", "`1,800` s", "`2,000` work items",
                       "Admission measurement"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 240)
        self.assertEqual(FIT_SEED, 920000)
        self.assertEqual(DECIDE_SEED, 930000)
        self.assertEqual(STRIDE, 1000)
        self.assertEqual(BAR["boards_per_client"], BOARDS)
        self.assertEqual(BAR["fit_seed"], FIT_SEED)
        self.assertEqual(BAR["decide_seed"], DECIDE_SEED)
        self.assertEqual([entry["bar"] for entry in BAR["claims"].values()], [0.90, 0.0, 0.020])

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
        self.assertEqual(pilot["seed"], 980000)
        self.assertEqual(pilot["accuracy"], 1.0)
        self.assertEqual(pilot["held_out_accuracy"], 1.0)


class SilhouetteReportTests(unittest.TestCase):
    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-169 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-169")
        self.assertEqual(self.report["block"]["boards_per_client"], BOARDS)
        self.assertEqual(sorted(self.report["silhouette"]["clients"]), sorted(HOLDOUT))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertEqual(tuple(self.report["claims"]), tuple(BAR["claims"]))

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        held = self.report["silhouette"]["clients"]
        paired = self.report["paired"]["per_client"]
        claims = self.report["claims"]
        reads = all(entry["slot_accuracy"] >= 0.90 for entry in held.values())
        worse = all(row["difference"] >= 0.0 for row in paired.values())
        pooled = self.report["paired"]["pooled_difference"] >= 0.020
        self.assertEqual(claims["the_silhouette_reads_every_held_out_client"]["verdict"],
                         "met" if reads else "refused")
        self.assertEqual(claims["the_silhouette_is_not_worse_on_any_held_out_client"]["verdict"],
                         "met" if worse else "refused")
        self.assertEqual(claims["the_silhouette_gain_is_real_on_the_pool"]["verdict"],
                         "met" if pooled else "refused")
        for name, entry in held.items():
            self.assertEqual(entry["slot_total"], entry["boards"]*entry["slots"], name)
            self.assertAlmostEqual(entry["slot_accuracy"], entry["slot_hits"]/entry["slot_total"], places=12, msg=name)
        for name, row in paired.items():
            self.assertAlmostEqual(row["difference"], row["silhouette"]-row["incumbent"], places=12, msg=name)
        verdicts = [reads, worse, pooled]
        if self.report["void"]:
            expected = "void"
        elif all(verdicts):
            expected = "silhouette-reads"
        elif any(verdicts):
            expected = "silhouette-partial"
        else:
            expected = "silhouette-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)


if __name__ == "__main__":
    unittest.main()
