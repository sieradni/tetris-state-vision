"""EXP-164's card, instrument and report must be the read it pre-registered, and nothing more.

The card fixes the crop (the saved image's slot, scaled by `resample_scale`, then a centred `4 x 2` icon box), the
reader (one-vs-all ridge over eight classes on two pooled grey-level grids), the seed block, the bars and the gates.
This module binds those constants to the card, re-derives the crop from the renderer's own declarations so the
geometry cannot drift, and - once the report exists - re-derives every claim and the determination from its numbers.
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
from exp164_panel_icon import (BAR, BOARDS, CLASSES, DECIDE_SEED, EMPTY_BAR, FIT_SEED, HEADER,  # noqa: E402
                               HOLDOUT, IDENTITY_BAR, INSET, POOLS, POOLED_EMPTY_BAR, RIDGE_GRID, TRAIN, slot_box)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp164-panel-icon.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-164")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


class PanelIconCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered before its gated run", "`scripts/exp164_panel_icon.py`",
                       "resample_scale", "max(6, min(14, _icon(client.cell)))", "`16 x 8`", "`8 x 4`",
                       "920000", "930000", "`240` **fresh** boards", "`0.90`", "`0.95`", "`{1e-3, 1e-2, 1e-1}`",
                       "leave-one-training-client-out", "world's own held piece", "`ink_aliases_v4`",
                       "granted", "information-and-transfer ceiling", "Population:", "Admission:", "- Kill:",
                       "Cost:", "Disk:", "Pilot", "Artifact determination", "icon-transfers", "icon-partial",
                       "icon-fails", "void", "`1,024` MiB", "`1,800` s", "`2,000` work items",
                       "`runs/exp164-panel-icon-r1-job.json`"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 240)
        self.assertEqual(FIT_SEED, 920000)
        self.assertEqual(DECIDE_SEED, 930000)
        self.assertEqual(HEADER, 30)
        self.assertEqual(INSET, 6)
        self.assertEqual(tuple(POOLS), ((16, 8), (8, 4)))
        self.assertEqual(tuple(RIDGE_GRID), (1e-3, 1e-2, 1e-1))
        self.assertEqual(tuple(CLASSES), tuple(sorted(PIECES))+("empty",))
        self.assertEqual(IDENTITY_BAR, 0.90)
        self.assertEqual(EMPTY_BAR, 0.90)
        self.assertEqual(POOLED_EMPTY_BAR, 0.95)
        self.assertEqual(tuple(BAR["classes"]), tuple(CLASSES))
        self.assertEqual(tuple(BAR["ridge_grid"]), tuple(RIDGE_GRID))
        self.assertEqual(BAR["boards_per_client"], BOARDS)
        self.assertEqual(BAR["crop"]["header_px"], HEADER)
        self.assertEqual(BAR["crop"]["inset_px"], INSET)

    def test_the_population_is_the_declared_clients(self):
        names = [client.name for client in REAL_MATCH_CLIENTS_V4]
        self.assertEqual(sorted(TRAIN), sorted(name for name, client in zip(names, REAL_MATCH_CLIENTS_V4)
                                               if not client.held_out))
        self.assertEqual(sorted(HOLDOUT), sorted(name for name, client in zip(names, REAL_MATCH_CLIENTS_V4)
                                                 if client.held_out))
        self.assertEqual(len(TRAIN), 3)
        self.assertEqual(len(HOLDOUT), 3)
        self.assertFalse(set(TRAIN) & set(HOLDOUT))

    def test_the_crop_is_the_saved_image_slot(self):
        for client in REAL_MATCH_CLIENTS_V4:
            self.assertEqual(client.rotate, 0, client.name)
            drawn = render_case_v4(simulate(920000+REAL_MATCH_CLIENTS_V4.index(client), "flat",
                                            queue_length=client.queue_count), client, 0x5EED)
            box = slot_box(drawn, client)
            self.assertIsNotNone(box, client.name)
            scale = float(drawn.meta["resample_scale"])
            icon = max(6, min(14, _icon(client.cell)))*scale
            self.assertAlmostEqual(box[2]-box[0], 4*icon, places=6, msg=client.name)
            self.assertAlmostEqual(box[3]-box[1], 2*icon, places=6, msg=client.name)
            self.assertGreaterEqual(box[0], 0)
            self.assertGreaterEqual(box[1], 0)
            self.assertLessEqual(box[2], drawn.image.width, client.name)
            self.assertLessEqual(box[3], drawn.image.height, client.name)


class PanelIconReportTests(unittest.TestCase):
    """The report is read only once it exists; before the run the card tests above are the whole contract."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-164 has not been run yet")
        self.report = json.loads(read(REPORT))

    def test_the_report_is_the_read_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-164")
        self.assertEqual(tuple(self.report["bar"]["classes"]), tuple(CLASSES))
        self.assertEqual(tuple(self.report["bar"]["ridge_grid"]), tuple(RIDGE_GRID))
        self.assertEqual(self.report["hold"]["boards_per_client"], BOARDS)
        self.assertEqual(sorted(self.report["hold"]["clients"]), sorted(HOLDOUT))
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["void"], not all(self.report["gates"].values()))
        self.assertIn(self.report["reader"]["penalty"], RIDGE_GRID)

    def test_the_gates_are_the_declared_ones(self):
        self.assertTrue(all(self.report["gates"].values()), self.report["gates"])
        for name in ("population_is_the_declared_block", "the_capture_is_not_rotated",
                     "every_crop_is_inside_the_canvas", "every_crop_carries_content",
                     "corpus_label_is_the_declared_ink_rule", "class_coverage_is_the_declared_one"):
            self.assertIn(name, self.report["gates"])

    def test_every_verdict_and_the_determination_follow_the_runs_numbers(self):
        hold = self.report["hold"]["clients"]
        claims = self.report["claims"]
        identity = all(entry["exact_accuracy"] >= IDENTITY_BAR for entry in hold.values())
        empty = (self.report["claims"]["empty_is_read_from_the_panel"]["pooled"]["value"] >= POOLED_EMPTY_BAR
                 and all(entry["empty_recall"] is not None and entry["empty_recall"] >= EMPTY_BAR
                         for entry in hold.values()))
        self.assertEqual(claims["icon_identity_transfers"]["verdict"], "met" if identity else "refused")
        self.assertEqual(claims["empty_is_read_from_the_panel"]["verdict"], "met" if empty else "refused")
        for name, entry in hold.items():
            self.assertAlmostEqual(entry["exact_accuracy"], entry["exact"]/entry["boards"], places=12, msg=name)
            self.assertEqual(entry["empty_called_empty"]+sum(
                count for label, row in entry["confusion"].items() if label == "empty"
                for cell, count in row.items() if cell != "empty"),
                sum(entry["confusion"].get("empty", {}).values()))
        if self.report["void"]:
            expected = "void"
        elif identity and empty:
            expected = "icon-transfers"
        elif identity or empty:
            expected = "icon-partial"
        else:
            expected = "icon-fails"
        self.assertEqual(self.report["determination"]["kind"], expected)

    def test_the_census_is_the_declared_truth_rule(self):
        for name, row in self.report["census"].items():
            self.assertEqual(row["boards"], BOARDS, name)
            self.assertEqual(row["declared_observed"]+row["declared_empty"]+row["declared_unknown"], BOARDS, name)
            self.assertAlmostEqual(row["known_fraction"],
                                   (row["declared_observed"]+row["declared_empty"])/BOARDS, places=12, msg=name)
            self.assertLessEqual(row["pieces_hidden_by_the_ink_rule"], row["declared_unknown"], name)


if __name__ == "__main__":
    unittest.main()
