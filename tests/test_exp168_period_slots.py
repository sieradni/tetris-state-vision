"""EXP-168's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the detector (the strongest periodic component's own tiling), its constants, the seed block, the four bars
and the admission gates. This module binds those constants to the card and - once the report exists - re-derives every
claim and the determination from its numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from exp168_period_slots import (BAR, BOARDS, CARD, DECIDE_SEED, DETECTED_KEYS, EMPTY_SHARE,  # noqa: E402
                                 FIT_SEED, HOLDOUT, MAX_STACK, SLOT_MARGIN, STACK, TOLERANCE, TRAIN)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp168-period-slots.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-168")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class PeriodicityCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp168_period_slots.py`",
                       "Granted versus measured", "deterministic read-out", "960000", "970000", "`60` **fresh** boards",
                       "`0.90`", "every frequent quantised colour", "`6`-`90` px", "`3`-to-`6`-slot",
                       "the detector given the frame alone", "empty hold", "`EMPTY`",
                       "Control, fixed here", "Population:", "Admission gates", "- **Kill.**", "- **Cost.**",
                       "- **Disk.**", "Artifact determination", "periodic-found", "periodic-partial", "periodic-fails",
                       "void", "`1,536` MiB", "`1,800` s", "`2,000` work items", "Admission measurement"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 60)
        self.assertEqual(FIT_SEED, 960000)
        self.assertEqual(DECIDE_SEED, 970000)
        self.assertEqual((STACK, MAX_STACK), (3, 6))
        self.assertEqual(TOLERANCE, 0.90)
        self.assertEqual(BAR, 0.90)
        self.assertEqual(EMPTY_SHARE, 0.5)
        self.assertEqual(SLOT_MARGIN, 2)
        self.assertEqual(CARD["boards_per_client"], BOARDS)
        self.assertEqual(CARD["detector"]["slot_margin"], SLOT_MARGIN)
        self.assertEqual(tuple(CARD["claims"]), ("the_queue_slots_are_recovered", "the_hold_slot_is_recovered",
                                                 "the_empty_hold_is_recovered", "the_pieces_are_carried"))

    def test_the_population_is_the_declared_clients(self):
        self.assertEqual(sorted(TRAIN), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                               if not client.held_out))
        self.assertEqual(sorted(HOLDOUT), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                                 if client.held_out))
        self.assertFalse(set(TRAIN) & set(HOLDOUT))

    def test_the_detector_declares_the_keys_the_report_carries(self):
        self.assertEqual(DETECTED_KEYS, ("hold", "queue", "period", "strength"))


class PeriodicityReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-168 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-168")
        self.assertEqual(self.report["block"]["boards_per_client"], BOARDS)
        self.assertEqual(self.report["block"]["empty_share"], EMPTY_SHARE)
        self.assertEqual(sorted(self.report["held_out"]), sorted(HOLDOUT))
        self.assertEqual(sorted(self.report["training"]), sorted(TRAIN))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertEqual(self.report["bar"]["tolerance"], TOLERANCE)

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        held = self.report["held_out"]
        claims = self.report["claims"]
        queue = all((entry["queue_accuracy"] or 0.0) >= BAR for entry in held.values())
        hold = all(entry["hold_accuracy"] >= BAR for entry in held.values())
        empty = all((entry["empty_accuracy"] or 0.0) >= BAR for entry in held.values())
        content = all((entry["content_accuracy"] or 0.0) >= BAR for entry in held.values())
        self.assertEqual(claims["the_queue_slots_are_recovered"]["verdict"], "met" if queue else "refused")
        self.assertEqual(claims["the_hold_slot_is_recovered"]["verdict"], "met" if hold else "refused")
        self.assertEqual(claims["the_empty_hold_is_recovered"]["verdict"], "met" if empty else "refused")
        self.assertEqual(claims["the_pieces_are_carried"]["verdict"], "met" if content else "refused")
        for name, entry in held.items():
            self.assertEqual(entry["queue_slots"], entry["boards"]*self._queue_count(name), name)
            self.assertEqual(entry["hold_slots"], entry["boards"], name)
            self.assertEqual(entry["empty_boards"], entry["boards"]//2, name)
            if entry["queue_slots"]:
                self.assertAlmostEqual(entry["queue_accuracy"], entry["queue_hits"]/entry["queue_slots"],
                                       places=12, msg=name)
            self.assertLessEqual(entry["queue_hits"], entry["queue_slots"], name)
        verdicts = [queue, hold, empty, content]
        if self.report["void"]:
            expected = "void"
        elif all(verdicts):
            expected = "periodic-found"
        elif any(verdicts):
            expected = "periodic-partial"
        else:
            expected = "periodic-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)

    @staticmethod
    def _queue_count(name):
        return next(client.queue_count for client in REAL_MATCH_CLIENTS_V4 if client.name == name)


if __name__ == "__main__":
    unittest.main()
