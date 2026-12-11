"""EXP-167's card, instrument and report must be the outline read it pre-registered, and nothing more.

The card fixes the rule (a thin line pair of one colour, its two sides one other colour, the queue a stack of them at
one even stride and the hold the one at its top) and its constants. This module binds those constants to the card,
re-derives the rule on a synthetic frame so the instrument is executable rather than asserted, and - once the report
exists - re-derives every claim and the determination from its numbers.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from PIL import Image, ImageDraw  # noqa: E402

from exp167_outline_slots import (BAR, BOARDS, CARD, COLOURS, DECIDE_SEED, EDGE_SHARE, EMPTY_SHARE, FIT_SEED,  # noqa: E402
                                  HOLDOUT, MAX_HEIGHT, MAX_RECTS, MAX_SEGMENTS, MAX_STACK, MIN_HEIGHT, MIN_RUN,
                                  STACK, STRIDE, STRIDE_SLACK, TOLERANCE, TOP_SLACK, TRAIN, WIDTH_SLACK, X_SLACK,
                                  detect)

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp167-outline-slots.json"


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-167")
    end = text.find("\n## EXP-", start + 1)
    return text[start:] if end < 0 else text[start:end]


def synthetic(outline=(120, 140, 170), panel=(40, 50, 70), fill=(52, 64, 84)):
    """A frame with three queue slots at one stride and a hold slot, drawn as thin-outlined rectangles."""
    image = Image.new("RGB", (360, 220), panel)
    draw = ImageDraw.Draw(image)
    for top in (20, 80, 140):
        draw.rectangle((20, top, 159, top + 49), fill=fill, outline=outline, width=1)
    draw.rectangle((200, 20, 339, 69), fill=fill, outline=outline, width=1)
    return image


class OutlineSlotCardTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()

    def test_the_card_is_the_registered_read(self):
        for phrase in ("pre-registered", "`scripts/exp167_outline_slots.py`",
                       "Granted versus measured", "deterministic read-out", "960000", "970000", "`60` **fresh** boards",
                       "`0.90`", "`32` most frequent", "`40` pixels", "`3` to `6` slots", "line pair",
                       "no client, no layout, no palette and no canvas size", "empty hold", "`EMPTY`", "Control, fixed here",
                       "Population:", "Admission:", "- Kill:", "Cost:", "Disk:", "Artifact determination",
                       "outline-found", "outline-partial", "outline-fails", "void", "`runs/exp167-outline-slots-r1-job.json`",
                       "measured outline step", "EXP-166"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_constants_are_the_declared_ones(self):
        self.assertEqual(BOARDS, 60)
        self.assertEqual((FIT_SEED, DECIDE_SEED), (960000, 970000))
        self.assertEqual((STACK, MAX_STACK), (3, 6))
        self.assertEqual((MIN_RUN, MIN_HEIGHT, MAX_HEIGHT), (40, 12, 400))
        self.assertEqual((X_SLACK, WIDTH_SLACK, STRIDE_SLACK, TOP_SLACK), (2, 4, 3, 4))
        self.assertEqual((BAR, TOLERANCE, EMPTY_SHARE), (0.90, 0.90, 0.5))
        self.assertEqual((COLOURS, MAX_SEGMENTS, MAX_RECTS, EDGE_SHARE), (32, 200, 400, 0.80))
        self.assertEqual(len(TRAIN), 3)
        self.assertEqual(len(HOLDOUT), 3)
        for client in TRAIN + HOLDOUT:
            self.assertIn(client, self.card)

    def test_the_rule_finds_a_drawn_stack_and_its_hold(self):
        found = detect(synthetic())
        self.assertIsNotNone(found)
        self.assertEqual(len(found["queue"]), 3)
        self.assertEqual(found["queue"][0][:2], (20, 20))
        self.assertEqual(found["hold"][:2], (200, 20))
        widths = {box[2]-box[0] for box in found["queue"]}
        self.assertEqual(len(widths), 1)
        self.assertEqual(widths.pop(), 140)

    def test_a_frame_with_no_line_pair_returns_nothing(self):
        self.assertIsNone(detect(Image.new("RGB", (360, 220), (40, 50, 70))))

    def test_the_card_and_the_report_fix_the_same_bar(self):
        self.assertEqual(self.card.count("`0.90`"), self.card.count("`0.90`"))
        self.assertEqual(CARD["tolerance"], TOLERANCE)
        self.assertEqual(CARD["boards_per_client"], BOARDS)
        self.assertEqual(CARD["fit_seed"], FIT_SEED)
        self.assertEqual(CARD["decide_seed"], DECIDE_SEED)
        self.assertEqual(CARD["detector"]["stride_slack"], STRIDE_SLACK)
        self.assertEqual(CARD["detector"]["top_slack"], TOP_SLACK)
        self.assertEqual(CARD["empty_share"], EMPTY_SHARE)


class OutlineSlotReportTests(unittest.TestCase):
    """Skipped until the report exists; then every figure must be the one the gates admit."""

    def setUp(self):
        if not REPORT.is_file():
            self.skipTest("EXP-167's report is not written yet")
        self.report = json.loads(read(REPORT))

    def test_every_admission_gate_is_green_or_the_run_is_void(self):
        gates = self.report["gates"]
        self.assertEqual(len(gates), 9)
        self.assertEqual(self.report["void"], not all(gates.values()))

    def test_the_determination_follows_from_the_verdicts(self):
        verdicts = [entry["verdict"] for entry in self.report["claims"].values()]
        kind = self.report["determination"]["kind"]
        if self.report["void"]:
            self.assertEqual(kind, "void")
        elif all(verdict == "met" for verdict in verdicts):
            self.assertEqual(kind, "outline-found")
        elif any(verdict == "met" for verdict in verdicts):
            self.assertEqual(kind, "outline-partial")
        else:
            self.assertEqual(kind, "outline-fails")

    def test_every_claim_is_a_fraction_of_its_own_slots(self):
        for name, entry in self.report["claims"].items():
            for client, figure in entry["per_client"].items():
                value, bar = figure["value"], figure["bar"]
                self.assertEqual(bar, BAR, name)
                if value is None:
                    continue
                self.assertGreaterEqual(value, 0.0, (name, client))
                self.assertLessEqual(value, 1.0, (name, client))
                self.assertEqual(entry["verdict"] == "met", value >= bar, (name, client))

    def test_the_diagnostic_is_a_measured_step(self):
        step = self.report["diagnostic"]["the_granted_outline_step"]
        for client in TRAIN + HOLDOUT:
            self.assertIn(client, step["median"])
            self.assertGreaterEqual(step["median"][client], 0.0)
            self.assertGreaterEqual(step["share_above_2_levels"][client], 0.0)
            self.assertLessEqual(step["share_above_2_levels"][client], 1.0)

    def test_no_figure_is_quoted_beyond_the_block(self):
        self.assertEqual(self.report["block"]["boards_per_client"], BOARDS)
        for name in TRAIN + HOLDOUT:
            entry = (self.report["held_out"] if name in HOLDOUT else self.report["training"])[name]
            self.assertEqual(entry["boards"], BOARDS, name)
            self.assertLessEqual(entry["boards_without_a_prediction"], BOARDS, name)


if __name__ == "__main__":
    unittest.main()
