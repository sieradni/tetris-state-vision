"""The clean read keeps its answer when the same screenshot is captured differently."""
import unittest

import numpy as np
from PIL import Image

from tests.test_clean_read import (BOTTOM, CELL, LEFT, TOP, _block, _cell_box, clean_scene,
                                   empty_board_scene)
from tetris_vision.clean import _window_box, read_clean
from tetris_vision.runtime import MAX_WORKING_PIXELS, ImageParser
from tetris_vision import example


def fields(state):
    return ([["#" if cell.occupied else "." for cell in row] for row in state.board.rows],
            [icon.piece for icon in state.queue.items], (state.hold.status, state.hold.piece),
            state.active.piece, state.ghost.piece)


class WindowTests(unittest.TestCase):
    def test_a_window_on_a_flat_desktop_reads_like_its_own_crop(self):
        scene = clean_scene()
        expected = fields(read_clean(scene)[0])
        for color in ((24, 26, 30), (236, 238, 242)):
            desktop = Image.new("RGB", (1600, 1100), color)
            desktop.paste(scene, (610, 90))
            state, info = read_clean(desktop)
            self.assertIsNotNone(state, color)
            self.assertEqual(fields(state), expected, color)
            # The lattice is reported in the pixels of the whole screenshot.
            self.assertAlmostEqual(info["lattice"].origin[0], LEFT + 610, delta=3)
            self.assertAlmostEqual(info["lattice"].origin[1], BOTTOM + 90, delta=3)
            self.assertAlmostEqual(info["lattice"].u[0], CELL, delta=0.3)

    def test_a_side_panel_edge_is_not_a_window_edge(self):
        array = np.full((520, 720, 3), 24.0, dtype=np.float32)
        array[30:490, 286:368] = 60.0
        array[95:416, 96:256] = 90.0
        self.assertIsNone(_window_box(array))


class BackgroundGlyphTests(unittest.TestCase):
    def scene(self):
        image, draw = empty_board_scene()
        for column in range(10):
            if column != 3:
                _block(draw, column, 0, "J")
        return image, draw

    def occupied(self, image):
        state, _ = read_clean(image)
        return {(c, r) for r, row in enumerate(state.board.rows)
                for c, cell in enumerate(row) if cell.occupied}

    def test_strokes_of_a_background_digit_are_not_garbage(self):
        image, draw = self.scene()
        plain = self.occupied(image)
        # A one drawn off the cell grid with a stroke as wide as most of a cell.
        x0, y0 = LEFT + int(3.15 * CELL), TOP + int(5.5 * CELL)
        draw.rectangle((x0, y0, x0 + int(0.7 * CELL), y0 + int(3.1 * CELL)), fill=(92, 92, 92))
        self.assertEqual(self.occupied(image), plain)

    def test_floating_garbage_on_the_grid_is_kept(self):
        image, draw = self.scene()
        plain = self.occupied(image)
        added = {(4, 10), (5, 10), (4, 11), (4, 12)}
        for column, row in added:
            x0, y0, x1, y1 = _cell_box(column, row)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(92, 92, 92))
        self.assertEqual(self.occupied(image), plain | added)


class LargeFrameTests(unittest.TestCase):
    def test_a_4k_frame_is_read_and_located_in_its_own_pixels(self):
        scene = clean_scene()
        scale = 5
        large = scene.resize((640 * scale, 640 * scale), Image.Resampling.NEAREST)
        self.assertGreater(large.width * large.height, MAX_WORKING_PIXELS)
        parser = ImageParser.from_checkpoint(example.example_checkpoint())
        small_state, _ = parser.parse_image_with_confidence(scene)
        state, _ = parser.parse_image_with_confidence(large)
        self.assertEqual(fields(state), fields(small_state))
        self.assertAlmostEqual(state.board.lattice.u[0], CELL * scale, delta=1.5)
        self.assertAlmostEqual(state.board.lattice.origin[0], LEFT * scale, delta=3 * scale)
        self.assertAlmostEqual(state.board.lattice.origin[1], BOTTOM * scale, delta=3 * scale)


if __name__ == "__main__":
    unittest.main()
