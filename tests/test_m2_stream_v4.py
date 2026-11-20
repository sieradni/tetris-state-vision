"""Corpus v4 streaming sampler: determinism, split policy, world validity and records."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m2_stream_v4 import EVAL_SEED, _archetype, sample_case_v4
from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4
from tetris_vision.corpus_validity import bag_prefix_valid, ghost_is_hard_drop, support_stats
from tetris_vision.holdout import RESERVED_ARCHETYPES, leakage
from tetris_vision.shapes import rotated_shape


class _Pose:
    def __init__(self, piece, column, row, rotation):
        self.piece, self.column, self.row, self.rotation = piece, column, row, rotation
        self.cells = tuple((c + column, r + row)
                           for c, r in rotated_shape(piece, rotation))


class SamplerTests(unittest.TestCase):
    def test_record_is_complete_and_deterministic(self):
        first = sample_case_v4(0, 0, "training", EVAL_SEED)
        second = sample_case_v4(0, 0, "training", EVAL_SEED)
        record = first.record
        self.assertEqual(record["corpus"], "v4")
        self.assertEqual(record["split"], "training")
        self.assertEqual(record["group_index"], 0)
        self.assertEqual(record["seed"], EVAL_SEED)
        self.assertEqual(record["queue_length"], CLIENTS_BY_NAME_V4[record["client"]].queue_count)
        self.assertEqual(max(first.frame.image.size), record["capture_side"])
        self.assertEqual(first.frame.image.tobytes(), second.frame.image.tobytes())
        self.assertEqual(first.frame.state.to_json(), second.frame.state.to_json())
        self.assertEqual(record["image_pixels_sha256"], second.record["image_pixels_sha256"])
        self.assertEqual(record["state_sha256"], second.record["state_sha256"])
        for key in ("client", "ui", "archetype", "layout", "appearance", "decision", "world"):
            self.assertIn(key, record)

    def test_split_clients_are_held_out(self):
        development = sample_case_v4(3072, 0, "development", EVAL_SEED)
        audit = sample_case_v4(3840, 0, "audit", EVAL_SEED)
        self.assertTrue(development.record["held_out"])
        self.assertTrue(audit.record["held_out"])
        self.assertEqual(development.record["client_family"], "mobile")
        self.assertIn(audit.record["client_family"], ("stream", "console"))

    def test_world_is_valid(self):
        # Group 120 exposed the full-scale garbage hole-pattern bug: an isolated garbage
        # cell above two adjacent holes. Keep that exact case in the regression set.
        for group, view, split in ((0, 0, "training"), (0, 1, "training"),
                                   (120, 0, "training"),
                                   (3072, 0, "development"), (3840, 0, "audit")):
            case = sample_case_v4(group, view, split, EVAL_SEED)
            world = case.record["world"]
            support = support_stats(tuple(tuple(row) for row in world["locked"]))
            self.assertEqual(support["unsupported_components"], 0)
            self.assertEqual(support["floating_cells"], 0)
            self.assertTrue(bag_prefix_valid(tuple(world["queue"])))
            active = _Pose(*world["active"])
            ghost = _Pose(*world["ghost"])
            self.assertTrue(ghost_is_hard_drop(tuple(tuple(row) for row in world["locked"]),
                                               active, ghost))

    def test_archetype_reservations(self):
        for group in range(0, 192):
            for view in (0, 1, 2):
                training = _archetype("training", group, view)
                development = _archetype("development", group, view)
                audit = _archetype("audit", group, view)
                self.assertNotIn(training, RESERVED_ARCHETYPES["training"])
                self.assertIn(development, RESERVED_ARCHETYPES["development"])
                self.assertIn(audit, RESERVED_ARCHETYPES["audit"])

    def test_observed_rows_do_not_leak(self):
        rows = []
        for group, view, split in ((0, 0, "training"), (1, 0, "training"),
                                   (3072, 0, "development"), (3073, 0, "development"),
                                   (3840, 0, "audit"), (3841, 0, "audit")):
            case = sample_case_v4(group, view, split, EVAL_SEED)
            rows.append((split, group, case.record["archetype"], case.record["client"]))
        self.assertEqual(leakage(rows), [])

    def test_decision_matches_identifiability(self):
        clean = sample_case_v4(0, 0, "training", EVAL_SEED)
        self.assertEqual(clean.frame.state.decision, "accepted")
        stream = sample_case_v4(3840, 0, "audit", EVAL_SEED)
        self.assertEqual(stream.record["client_family"], "stream")
        self.assertEqual(stream.frame.state.decision, "accepted")
        self.assertEqual(stream.record["appearance"]["occupancy_unknown"], 0)
        perspective = sample_case_v4(3842, 0, "audit", EVAL_SEED)
        self.assertEqual(perspective.record["client"], "console_green_v4")
        self.assertEqual(perspective.frame.state.decision, "needs_review")
        self.assertEqual(perspective.record["appearance"]["occupancy_unknown"], 200)


if __name__ == "__main__":
    unittest.main()
