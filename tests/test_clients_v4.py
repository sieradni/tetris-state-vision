"""Corpus v4 client contracts: structural split, identifiability and the fixed eval slice."""

import sys
from collections import Counter
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m2_stream_v4 import EVAL_CASES_PER_CLIENT, evaluation_cases_v4
from tetris_vision.clients_v4 import (
    ALL_CLIENTS_V4, AUDIT_CLIENTS_V4, DEV_CLIENTS_V4, HELD_OUT_LAYOUTS,
    TRAIN_CLIENTS_V4, UI_FAMILIES, ink_aliases_v4, known_piece_types,
    sample_client_v4, split_clients_v4,
)
from tetris_vision.holdout import board_block, split_groups


class SplitTests(unittest.TestCase):
    def test_declared_split(self):
        self.assertEqual((len(TRAIN_CLIENTS_V4), len(DEV_CLIENTS_V4), len(AUDIT_CLIENTS_V4)),
                         (14, 3, 3))
        self.assertEqual(len(ALL_CLIENTS_V4), 20)
        names = [client.name for client in ALL_CLIENTS_V4]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(UI_FAMILIES), 10)
        self.assertEqual({client.ui for client in ALL_CLIENTS_V4}, set(UI_FAMILIES))

    def test_structural_holdout_is_not_a_palette_swap(self):
        training = {client.ui for client in TRAIN_CLIENTS_V4}
        development = {client.ui for client in DEV_CLIENTS_V4}
        audit = {client.ui for client in AUDIT_CLIENTS_V4}
        self.assertFalse(training & set(HELD_OUT_LAYOUTS))
        self.assertLessEqual(development, set(HELD_OUT_LAYOUTS))
        self.assertLessEqual(audit, set(HELD_OUT_LAYOUTS))
        # Development and audit may share a held-out family with different variants (the TV
        # console is colour in development and mono in audit); what matters is that neither
        # shares a layout with training.
        self.assertNotEqual(development, audit)
        for client in DEV_CLIENTS_V4 + AUDIT_CLIENTS_V4:
            self.assertTrue(client.held_out)
        for client in TRAIN_CLIENTS_V4:
            self.assertFalse(client.held_out)

    def test_clients_are_structurally_varied(self):
        self.assertGreaterEqual(len({client.piece for client in ALL_CLIENTS_V4}), 6)
        self.assertGreaterEqual(len({client.ghost for client in ALL_CLIENTS_V4}), 5)
        self.assertGreaterEqual(len({client.frame for client in ALL_CLIENTS_V4}), 4)
        self.assertGreaterEqual(len({client.capture for client in ALL_CLIENTS_V4}), 4)
        self.assertGreater(len({client.queue_count for client in ALL_CLIENTS_V4}), 2)
        self.assertTrue(any(client.touch for client in ALL_CLIENTS_V4))
        self.assertTrue(any(client.webcam and client.chat for client in ALL_CLIENTS_V4))
        self.assertTrue(any(client.players for client in ALL_CLIENTS_V4))
        self.assertTrue(any(not client.hold for client in ALL_CLIENTS_V4))

    def test_client_rules(self):
        for client in ALL_CLIENTS_V4:
            if client.ui == "handheld":
                self.assertFalse(client.hold)
                self.assertEqual(client.queue_count, 1)
            if client.ui == "mobile":
                self.assertTrue(client.touch)
            if client.ui == "stream":
                self.assertTrue(client.webcam and client.chat)
            if client.ui == "console":
                self.assertGreaterEqual(client.players, 2)
            self.assertTrue(1 <= client.queue_count <= 5)
            self.assertGreaterEqual(client.cell, 10)

    def test_identifiability_is_palette_derived(self):
        for client in ALL_CLIENTS_V4:
            aliases = ink_aliases_v4(client)
            known = set(known_piece_types(client))
            self.assertEqual(known, {piece for piece in "IOTSZJL" if piece not in aliases})
        self.assertEqual(ink_aliases_v4(split_clients_v4("training")[0]), ())
        two_tone = next(client for client in ALL_CLIENTS_V4 if client.palette == "two_tone")
        gameboy = next(client for client in ALL_CLIENTS_V4 if client.palette == "gameboy")
        self.assertGreater(len(ink_aliases_v4(two_tone)), 0)
        self.assertGreater(len(ink_aliases_v4(gameboy)), 0)

    def test_sample_client_is_split_local_and_deterministic(self):
        for split, pool in (("training", TRAIN_CLIENTS_V4),
                            ("development", DEV_CLIENTS_V4),
                            ("audit", AUDIT_CLIENTS_V4)):
            for group in (0, 1, 7, 31):
                for view in (0, 1, 2):
                    first = sample_client_v4(group, view, split)
                    second = sample_client_v4(group, view, split)
                    self.assertIs(first, second)
                    self.assertIn(first, pool)
        with self.assertRaises(ValueError):
            sample_client_v4(-1, 0, "training")
        with self.assertRaises(ValueError):
            sample_client_v4(0, 0, "nope")


class EvaluationSliceTests(unittest.TestCase):
    def test_fixed_slice_covers_every_client(self):
        rows = evaluation_cases_v4()
        self.assertEqual(len(rows), len(ALL_CLIENTS_V4) * EVAL_CASES_PER_CLIENT)
        counts = Counter((row["split"], row["client"]) for row in rows)
        self.assertEqual(set(counts.values()), {EVAL_CASES_PER_CLIENT})
        self.assertEqual(Counter(row["split"] for row in rows),
                         {"training": 350, "development": 75, "audit": 75})
        for row in rows:
            self.assertIn(row["group_index"], split_groups(row["split"]))
            self.assertIs(sample_client_v4(
                row["group_index"] - split_group_start(row["split"]), row["view"], row["split"]),
                next(client for client in ALL_CLIENTS_V4 if client.name == row["client"]))

    def test_slice_is_stable(self):
        first = evaluation_cases_v4()
        second = evaluation_cases_v4()
        self.assertEqual(first, second)


def split_group_start(split):
    return board_block(split)[0]


if __name__ == "__main__":
    unittest.main()
