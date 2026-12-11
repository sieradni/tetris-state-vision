"""EXP-165's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the crop (the saved image's slot, computed in the source layout and scaled once), the reader (one-vs-all
ridge over the seven pieces on two pooled grey-level grids), the seed block, the two bars and the seven gates. This
module binds those constants to the card, re-derives the slot geometry from the renderer's own declarations so it
cannot drift, and - once the report exists - re-derives every claim and the determination from its numbers.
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
from tetris_vision.state import PIECES  # noqa: E402
from exp165_queue_panel import (BAR, BOARDS, CLASSES, DECIDE_SEED, FIT_SEED, HEADER, HOLDOUT,  # noqa: E402
                                INSET, JOINT_BAR, POOLS, RIDGE_GRID, SLOT_BAR, TRAIN, slot_boxes)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp165-queue-panel.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-165")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class QueuePanelCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp165_queue_panel.py`", "resample_scale",
                       "max(6, min(14, _icon(client.cell)))", "`16 x 8`", "`8 x 4`", "920000", "930000",
                       "`240` **fresh** boards", "`0.90`", "`0.90 ** queue_count`", "`0.59049`", "`0.6561`",
                       "`0.729`", "`{1e-3, 1e-2, 1e-1}`", "leave-one-training-client-out", "world's own queue",
                       "`ink_aliases_v4`", "granted", "information-and-transfer ceiling", "Population:",
                       "Admission:", "- Kill:", "Cost:", "Disk:", "Pilot", "Artifact determination",
                       "queue-transfers", "queue-partial", "queue-fails", "void", "`1,024` MiB", "`1,800` s",
                       "`2,000` work items", "`runs/exp165-queue-panel-r1-job.json`"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 240)
        self.assertEqual(FIT_SEED, 920000)
        self.assertEqual(DECIDE_SEED, 930000)
        self.assertEqual(HEADER, 30)
        self.assertEqual(INSET, 6)
        self.assertEqual(tuple(POOLS), ((16, 8), (8, 4)))
        self.assertEqual(tuple(RIDGE_GRID), (1e-3, 1e-2, 1e-1))
        self.assertEqual(tuple(CLASSES), tuple(sorted(PIECES)))
        self.assertEqual(SLOT_BAR, 0.90)
        self.assertEqual(JOINT_BAR, 0.90)
        self.assertEqual(tuple(BAR["classes"]), tuple(CLASSES))
        self.assertEqual(tuple(BAR["ridge_grid"]), tuple(RIDGE_GRID))
        self.assertEqual(BAR["boards_per_client"], BOARDS)
        self.assertEqual(BAR["crop"]["header_px"], HEADER)
        self.assertEqual(BAR["crop"]["inset_px"], INSET)

    def test_the_population_is_the_declared_clients(self):
        self.assertEqual(sorted(TRAIN), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                               if not client.held_out))
        self.assertEqual(sorted(HOLDOUT), sorted(client.name for client in REAL_MATCH_CLIENTS_V4
                                                 if client.held_out))
        self.assertFalse(set(TRAIN) & set(HOLDOUT))

    def test_every_slot_is_the_renderers_own_box(self):
        for client in REAL_MATCH_CLIENTS_V4:
            self.assertEqual(client.rotate, 0, client.name)
            drawn = render_case_v4(simulate(FIT_SEED+REAL_MATCH_CLIENTS_V4.index(client), "flat",
                                            queue_length=client.queue_count), client, 0x5EED)
            boxes = slot_boxes(drawn, client)
            self.assertIsNotNone(boxes, client.name)
            self.assertEqual(len(boxes), client.queue_count, client.name)
            scale = float(drawn.meta["resample_scale"])
            icon = max(6, min(14, _icon(client.cell)))*scale
            for box in boxes:
                self.assertAlmostEqual(box[2]-box[0], 4*icon, places=6, msg=client.name)
                self.assertAlmostEqual(box[3]-box[1], 2*icon, places=6, msg=client.name)
                self.assertGreaterEqual(box[0], 0)
                self.assertGreaterEqual(box[1], 0)
                self.assertLessEqual(box[2], drawn.image.width, client.name)
                self.assertLessEqual(box[3], drawn.image.height, client.name)
            tops = [box[1] for box in boxes]
            self.assertEqual(tops, sorted(tops), client.name)


class QueuePanelReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-165 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-165")
        self.assertEqual(tuple(self.report["bar"]["classes"]), tuple(CLASSES))
        self.assertEqual(tuple(self.report["bar"]["ridge_grid"]), tuple(RIDGE_GRID))
        self.assertEqual(self.report["queue"]["boards_per_client"], BOARDS)
        self.assertEqual(sorted(self.report["queue"]["clients"]), sorted(HOLDOUT))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertIn(self.report["reader"]["penalty"], RIDGE_GRID)

    def test_the_gates_are_the_declared_ones(self):
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        for name in ("population_is_the_declared_block", "the_capture_is_not_rotated",
                     "the_slot_count_is_the_panels_own", "every_slot_crop_is_inside_the_canvas",
                     "every_slot_crop_carries_content", "corpus_label_is_the_declared_ink_rule",
                     "class_coverage_is_the_declared_one"):
            self.assertIn(name, self.report["gates"])

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        queue = self.report["queue"]["clients"]
        claims = self.report["claims"]
        slots = all(entry["slot_accuracy"] >= SLOT_BAR for entry in queue.values())
        joint = all(entry["joint_accuracy"] >= JOINT_BAR**entry["slots"] for entry in queue.values())
        self.assertEqual(claims["queue_slot_identity_transfers"]["verdict"], "met" if slots else "refused")
        self.assertEqual(claims["the_queue_board_is_exact"]["verdict"], "met" if joint else "refused")
        for name, entry in queue.items():
            self.assertEqual(entry["slots"], len(entry["per_index_accuracy"]), name)
            self.assertAlmostEqual(entry["slot_accuracy"], entry["slot_hits"]/entry["slot_total"], places=12, msg=name)
            self.assertAlmostEqual(entry["joint_accuracy"],
                                   entry["joint_exact_boards"]/entry["boards"], places=12, msg=name)
            self.assertAlmostEqual(sum(entry["per_index_accuracy"])/entry["slots"], entry["slot_accuracy"],
                                   places=12, msg=name)
            self.assertGreaterEqual(entry["joint_exact_boards"], 0)
        if self.report["void"]:
            expected = "void"
        elif slots and joint:
            expected = "queue-transfers"
        elif slots or joint:
            expected = "queue-partial"
        else:
            expected = "queue-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)

    def test_the_census_is_the_declared_truth_rule(self):
        for name, row in self.report["census"].items():
            self.assertEqual(row["boards"], BOARDS, name)
            self.assertEqual(row["declared_observed"]+row["declared_unknown"], row["slots"], name)
            self.assertAlmostEqual(row["known_fraction"], row["declared_observed"]/row["slots"], places=12, msg=name)


if __name__ == "__main__":
    unittest.main()
