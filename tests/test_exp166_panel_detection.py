"""EXP-166's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the detector (a column of equal-width fills at one even stride, the hold fill at the queue's top), its
seven constants, the seed block, the four bars and the admission gates. This module binds those constants to the card,
re-derives the granted slot geometry from the renderer's own declarations so it cannot drift, and - once the report
exists - re-derives every claim and the determination from its numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from exp165_queue_panel import HEADER, INSET  # noqa: E402
from exp166_panel_detection import (BAR, BOARDS, CARD, DECIDE_SEED, EMPTY_SHARE, FIT_SEED, HOLDOUT,  # noqa: E402
                                    MAX_STACK, STACK, STRIDE_SLACK, TOLERANCE, TRAIN, slot_boxes)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp166-panel-detection.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-166")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class PanelDetectionCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp166_panel_detection.py`",
                       "Granted versus measured", "deterministic read-out", "960000", "970000", "`60` **fresh** boards",
                       "`0.90`", "`24` most frequent", "`40` wide, `12` tall", "`300` pixels", "`3` to `6` slots",
                       "`±3` pixels", "`±4` pixels", "no client, no layout, no palette and no canvas size",
                       "empty hold", "`EMPTY`", "Control, fixed here", "Population:", "Admission:", "- Kill:", "Cost:",
                       "Disk:", "Artifact determination", "slots-found", "slots-partial", "slots-fails", "void",
                       "`1,024` MiB", "`1,800` s", "`2,000` work items", "`runs/exp166-panel-detection-r1-job.json`",
                       "measured inset", "outline-based read"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 60)
        self.assertEqual(FIT_SEED, 960000)
        self.assertEqual(DECIDE_SEED, 970000)
        self.assertEqual((STACK, MAX_STACK), (3, 6))
        self.assertEqual(STRIDE_SLACK, 3)
        self.assertEqual(TOLERANCE, 0.90)
        self.assertEqual(BAR, 0.90)
        self.assertEqual(EMPTY_SHARE, 0.5)
        self.assertEqual(CARD["boards_per_client"], BOARDS)
        self.assertEqual(CARD["tolerance"], TOLERANCE)
        self.assertEqual(tuple(CARD["claims"]), ("the_queue_slots_are_recovered", "the_hold_slot_is_recovered",
                                                 "the_empty_hold_is_recovered", "the_pieces_are_carried"))

    def test_the_population_is_the_declared_clients(self):
        self.assertEqual(sorted(TRAIN), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                               if not client.held_out))
        self.assertEqual(sorted(HOLDOUT), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                                 if client.held_out))
        self.assertFalse(set(TRAIN) & set(HOLDOUT))


class PanelDetectionReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-166 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-166")
        self.assertEqual(self.report["block"]["boards_per_client"], BOARDS)
        self.assertEqual(self.report["block"]["empty_share"], EMPTY_SHARE)
        self.assertEqual(sorted(self.report["held_out"]), sorted(HOLDOUT))
        self.assertEqual(sorted(self.report["training"]), sorted(TRAIN))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertEqual(self.report["bar"]["tolerance"], TOLERANCE)

    def test_the_gates_are_the_declared_ones(self):
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        for name in ("population_is_the_declared_block", "the_capture_is_not_rotated",
                     "the_granted_box_is_the_renderers_own", "the_slot_count_is_the_panels_own",
                     "every_granted_slot_is_drawn", "the_empty_hold_is_half_of_every_block",
                     "the_detector_sees_no_layout", "the_control_is_one_rectangle_per_frame"):
            self.assertIn(name, self.report["gates"])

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
            if entry["queue_slots"]:
                self.assertAlmostEqual(entry["queue_accuracy"], entry["queue_hits"]/entry["queue_slots"],
                                       places=12, msg=name)
            self.assertAlmostEqual(entry["hold_accuracy"], entry["hold_hits"]/entry["hold_slots"], places=12, msg=name)
            self.assertEqual(entry["empty_boards"], entry["boards"]//2, name)
            self.assertLessEqual(entry["boards_without_a_prediction"], entry["boards"], name)
            self.assertLessEqual(entry["queue_hits"], entry["queue_slots"], name)
        verdicts = [queue, hold, empty, content]
        if self.report["void"]:
            expected = "void"
        elif all(verdicts):
            expected = "slots-found"
        elif any(verdicts):
            expected = "slots-partial"
        else:
            expected = "slots-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)

    @staticmethod
    def _queue_count(name):
        return next(client.queue_count for client in REAL_MATCH_CLIENTS_V4 if client.name == name)


class PanelDetectionGeometryTests(unittest.TestCase):
    def test_every_granted_slot_is_the_renderers_own(self):
        for client in REAL_MATCH_CLIENTS_V4:
            self.assertEqual(client.rotate, 0, client.name)
            drawn = render_case_v4(simulate(FIT_SEED+REAL_MATCH_CLIENTS_V4.index(client), "flat",
                                            queue_length=client.queue_count), client, 0x5EED)
            granted = slot_boxes(drawn, client)
            self.assertIsNotNone(granted, client.name)
            self.assertEqual(len(granted["queue"]), client.queue_count, client.name)
            scale = float(drawn.meta["resample_scale"])
            for box in [granted["hold"]]+granted["queue"]:
                self.assertGreater(box[2], box[0], client.name)
                self.assertGreater(box[3], box[1], client.name)
                self.assertGreaterEqual(box[0], 0)
                self.assertGreaterEqual(box[1], 0)
                self.assertLessEqual(box[2], drawn.image.width, client.name)
                self.assertLessEqual(box[3], drawn.image.height, client.name)
            width = granted["queue"][0][2]-granted["queue"][0][0]
            self.assertAlmostEqual(granted["hold"][2]-granted["hold"][0], width, places=6, msg=client.name)
            self.assertAlmostEqual((granted["queue"][1][1]-granted["queue"][0][1]),
                                   (granted["queue"][2][1]-granted["queue"][1][1]), places=6, msg=client.name)


if __name__ == "__main__":
    unittest.main()
