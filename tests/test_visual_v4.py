"""Corpus v4 per-image usability contracts."""

import dataclasses
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from review_v4_native import select_worlds
from tetris_vision.clients_v4 import ALL_CLIENTS_V4, CLIENTS_BY_NAME_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.visual_v4 import check_rendered_v4, contrast_ratio


class VisualContractTests(unittest.TestCase):
    def test_every_client_passes_the_flat_slice(self):
        for index, client in enumerate(ALL_CLIENTS_V4):
            world = simulate(70000 + index, "flat", queue_length=client.queue_count)
            rendered = render_case_v4(world, client, 90000 + index)
            check = check_rendered_v4(rendered, client, world, sample_id=client.name)
            self.assertTrue(check["passed"], (client.name, check["defects"]))
            self.assertGreaterEqual(check["metrics"]["min_text_px"], 10.0, client.name)
            self.assertGreaterEqual(check["metrics"]["min_piece_contrast"], 2.0, client.name)

    def test_active_piece_separates_where_it_touches_the_stack(self):
        client = CLIENTS_BY_NAME_V4["custom_glass_v4"]
        index = ALL_CLIENTS_V4.index(client)
        world = select_worlds(client, index)["active_mid"]
        # Put one settled cell directly under the floating piece so this contract measures a
        # real boundary instead of a piece that happens to be alone in its column.
        active_cells = set(world.active.cells)
        column, row = max((cell for cell in active_cells
                           if cell[1] > 0 and (cell[0], cell[1] - 1) not in active_cells),
                          key=lambda cell: cell[1])
        locked = [list(line) for line in world.locked]
        locked[row - 1][column] = "T"
        world = dataclasses.replace(world, locked=tuple(tuple(line) for line in locked))
        rendered = render_case_v4(world, client, 90200)
        check = check_rendered_v4(rendered, client, world, sample_id="custom-active")
        self.assertTrue(check["passed"], check["defects"])
        self.assertIsNotNone(check["metrics"]["min_active_separation"])
        self.assertGreaterEqual(check["metrics"]["min_active_separation"], 2.0)

    def test_contrast_is_symmetric_and_ordered(self):
        black, white = (0, 0, 0), (255, 255, 255)
        self.assertAlmostEqual(contrast_ratio(black, white), 21.0, places=2)
        self.assertEqual(contrast_ratio(black, black), 1.0)
        self.assertEqual(contrast_ratio(white, black), contrast_ratio(black, white))


if __name__ == "__main__":
    unittest.main()
