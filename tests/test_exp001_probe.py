"""Small contract tests for the EXP-001 corner probe's target geometry."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp001_corner_probe import percentile, target_metadata  # noqa: E402
from tetris_vision.state import Lattice  # noqa: E402


def _case(corners, image_size=(191, 517)):
    lattice = Lattice(corners[0], corners[1], corners[2])
    board = SimpleNamespace(lattice=lattice)
    state = SimpleNamespace(board=board)
    image = SimpleNamespace(size=image_size)
    record = {"sample_id": "synthetic", "split": "development",
              "client": "heldout_custom_same", "group_index": 0, "view": 0,
              "appearance": {"effective_cell": 16.0}}
    return SimpleNamespace(frame=SimpleNamespace(state=state, image=image), record=record)


class Exp001ProbeTests(unittest.TestCase):
    def test_percentile_is_linear_and_empty_safe(self):
        self.assertEqual(percentile([0, 1, 2, 3], 95), 2.85)
        self.assertEqual(percentile([4], 95), 4)
        self.assertIsNone(percentile([], 95))

    def test_targets_scale_to_prepared_pixels_and_mask_cropped_corner(self):
        # Source 191x517 -> 189x512 after prepare_image, padded to 192x512.
        inside = _case(((10.0, 400.0), (8.0, 0.0), (0.0, -8.0)))
        row = target_metadata(inside, 512)
        self.assertEqual(row["resized_size"], [189, 512])
        self.assertEqual(row["padded_size"], [192, 512])
        self.assertTrue(row["all_visible"])
        self.assertEqual(row["target_corners_px"][0], [9.89528796, 396.13152805])
        self.assertAlmostEqual(row["target_corners_normalized"][0][0], 9.89528796 / 192)
        self.assertAlmostEqual(row["target_corners_normalized"][0][1], 396.13152805 / 512)

        cropped = _case(((185.0, 400.0), (8.0, 0.0), (0.0, -8.0)))
        row = target_metadata(cropped, 512)
        self.assertFalse(row["all_visible"])
        self.assertEqual(row["inside_count"], 2)
        self.assertEqual(row["visible"], [True, False, True, False])

    def test_effective_cell_is_the_audit_scale(self):
        row = target_metadata(_case(((10.0, 400.0), (8.0, 0.0), (0.0, -8.0))), 512)
        self.assertEqual(row["effective_cell_px"], 16.0)


if __name__ == "__main__":
    unittest.main()
