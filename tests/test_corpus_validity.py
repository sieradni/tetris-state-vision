"""World-validity instruments: support, hard drop and 7-bag prefixes.

These are corpus-sampling contracts, not label policies. They are tested on hand-built
boards so a failure points at the instrument rather than at the generator.
"""

import unittest

from tetris_vision.corpus_validity import (bag_prefix_valid, ghost_is_hard_drop,
                                          hard_drop_cells, support_stats)
from tetris_vision.render import Pose


def board(filled):
    rows = [[None] * 10 for _ in range(20)]
    for c, r in filled:
        rows[r][c] = "T"
    return tuple(tuple(row) for row in rows)


class SupportTests(unittest.TestCase):
    def test_floor_component_is_supported(self):
        stats = support_stats(board({(3, 0), (3, 1), (4, 1)}))
        self.assertEqual((stats["components"], stats["unsupported_components"]), (1, 0))
        self.assertEqual(stats["floating_cells"], 0)

    def test_isolated_material_floats(self):
        stats = support_stats(board({(0, 0), (5, 9)}))
        self.assertEqual(stats["components"], 2)
        self.assertEqual(stats["unsupported_components"], 1)
        self.assertEqual(stats["floating_cells"], 1)
        self.assertEqual(stats["floating_cells_by_row"], [9])

    def test_horizontal_bridge_does_not_support_itself(self):
        # A shelf touching neither the floor nor anything below it is unsupported.
        stats = support_stats(board({(2, 7), (3, 7), (4, 7)}))
        self.assertEqual(stats["unsupported_components"], 1)
        self.assertEqual(stats["floating_cells"], 3)

    def test_empty_board_is_valid(self):
        stats = support_stats(board(set()))
        self.assertEqual((stats["components"], stats["floating_cells"]), (0, 0))


class HardDropTests(unittest.TestCase):
    def test_piece_lands_on_the_floor(self):
        cells, drop = hard_drop_cells(board(set()), "O", 3, 16)
        self.assertEqual(drop, 16)
        self.assertEqual(min(r for _, r in cells), 0)

    def test_piece_rests_on_material(self):
        locked = board({(3, 0), (4, 0)})
        cells, drop = hard_drop_cells(locked, "O", 3, 16)
        self.assertEqual(min(r for _, r in cells), 1)
        self.assertEqual(drop, 15)

    def test_ghost_must_equal_the_landing_position(self):
        locked = board({(3, 0), (4, 0)})
        active = Pose("O", 3, 16)
        landing, _ = hard_drop_cells(locked, "O", 3, 16)
        self.assertTrue(ghost_is_hard_drop(locked, active, Pose("O", 3, 1)))
        self.assertFalse(ghost_is_hard_drop(locked, active, Pose("O", 3, 10)))
        self.assertEqual(tuple(sorted(landing)), tuple(sorted(Pose("O", 3, 1).cells)))

    def test_missing_layer_is_not_a_claim(self):
        self.assertIsNone(ghost_is_hard_drop(board(set()), Pose("O", 3, 16), None))


class BagTests(unittest.TestCase):
    def test_full_bag_and_partial_bag_are_valid(self):
        self.assertTrue(bag_prefix_valid(("I", "O", "T", "S", "Z", "J", "L")))
        self.assertTrue(bag_prefix_valid(("I", "O", "T", "S", "Z", "J", "L", "I", "O", "T")))

    def test_repeat_inside_a_bag_is_invalid(self):
        self.assertFalse(bag_prefix_valid(("I", "I", "O", "T", "S", "Z", "J")))
        self.assertFalse(bag_prefix_valid(("I", "O", "T", "S", "Z", "J", "L", "I", "I")))

    def test_new_bag_may_repeat_the_previous_bag(self):
        self.assertTrue(bag_prefix_valid(("I", "O", "T", "S", "Z", "J", "L", "I")))
        self.assertFalse(bag_prefix_valid(("I", "O", "T", "S", "Z", "J", "L", "G")))


if __name__ == "__main__":
    unittest.main()
