"""Rules for boards drawn unlike the fixtures: light fields, gaps, marked ghosts, pale previews."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import clean_read_zoo as zoo
from tetris_vision import clean
from tetris_vision.state import Lattice

CELL, LEFT, BOTTOM = 30, 210, 640
TOP = BOTTOM - 20 * CELL
ACTIVE = {(3, 18), (4, 18), (5, 18), (4, 19)}
LANDING = {(3, 1), (4, 1), (5, 1), (4, 2)}
STACK = {(column, 0) for column in range(10) if column != 8}
PURPLE, BLUE = (160, 60, 200), (50, 90, 210)


def board(field, page, active=ACTIVE, gap=0, ghost=None, stack=STACK):
    """A bordered 10x20 field with a T in the air over one row of blocks."""
    image = Image.new("RGB", (720, 700), page)
    draw = ImageDraw.Draw(image)
    draw.rectangle((LEFT - 3, TOP - 3, LEFT + 10 * CELL + 2, BOTTOM + 2), outline=(120, 124, 130), width=3)
    draw.rectangle((LEFT, TOP, LEFT + 10 * CELL - 1, BOTTOM - 1), fill=field)

    def cell(column, row, color, inset):
        x, y = LEFT + column * CELL, BOTTOM - (row + 1) * CELL
        draw.rectangle((x + inset, y + inset, x + CELL - 1 - inset, y + CELL - 1 - inset), fill=color)

    for column, row in stack:
        cell(column, row, BLUE, 0)
    for column, row in active:
        cell(column, row, PURPLE, gap)
    if ghost is not None:
        for column, row in LANDING:
            ghost(draw, LEFT + column * CELL, BOTTOM - (row + 1) * CELL)
    return image


def occupied(state):
    return {(c, r) for r, row in enumerate(state.board.rows) for c, cell in enumerate(row) if cell.occupied}


class FieldColourTests(unittest.TestCase):
    def test_the_same_board_reads_alike_on_dark_grey_and_white_fields(self):
        for field, page in (((0, 0, 0), (20, 22, 26)), ((70, 74, 82), (30, 32, 38)),
                            ((238, 238, 234), (214, 216, 220))):
            tint = tuple(int(round(0.35 * p + 0.65 * f)) for p, f in zip(PURPLE, field))

            def ghost(draw, x, y):
                draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=tint)

            with self.subTest(field=field):
                state, _ = clean.read_clean(board(field, page, ghost=ghost))
                self.assertEqual(occupied(state), STACK)
                self.assertEqual(set(state.active.cells), ACTIVE)
                self.assertEqual(set(state.ghost.cells), LANDING)

    def test_a_black_field_is_left_alone(self):
        array = clean._rgb(board((0, 0, 0), (20, 22, 26)))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0.0), (0.0, -CELL))
        painted, tone = clean._clear_field(array, lattice)
        self.assertIs(painted, array)
        self.assertIsNone(tone)


class DrawingStyleTests(unittest.TestCase):
    def test_a_piece_with_a_gap_around_each_block_is_found(self):
        state, _ = clean.read_clean(board((0, 0, 0), (20, 22, 26), gap=4))
        self.assertEqual(set(state.active.cells), ACTIVE)
        self.assertEqual(occupied(state), STACK)

    def test_a_ghost_drawn_as_dots_is_a_ghost_and_not_blocks(self):
        def dots(draw, x, y):
            for dy in (6, 14, 22):
                for dx in (6, 14, 22):
                    draw.rectangle((x + dx - 2, y + dy - 2, x + dx + 2, y + dy + 2), fill=(230, 230, 230))

        state, _ = clean.read_clean(board((0, 0, 0), (20, 22, 26), ghost=dots))
        self.assertEqual(set(state.ghost.cells), LANDING)
        self.assertEqual(occupied(state), STACK)


class BackgroundLevelTests(unittest.TestCase):
    @staticmethod
    def features(level):
        dark = {"strong": 0.0, "colored": 0.0, "fill": 0.0, "center": 12.0}
        gray = {"strong": 0.0, "colored": 0.0, "fill": 1.0, "center": level}
        return {(c, r): gray if r < 4 else dark for r in range(20) for c in range(10)}

    def test_gray_rows_on_an_unlit_field_are_not_the_background_but_a_glow_is(self):
        self.assertIsNone(clean._board_background_level(self.features(50.0)))
        self.assertEqual(clean._board_background_level(self.features(21.0)), 21.0)


class PreviewSlotTests(unittest.TestCase):
    LATTICE = Lattice((60.0, 640.0), (30.0, 0.0), (0.0, -30.0))

    def panel(self, tiles=None):
        image = Image.new("RGB", (640, 680), (34, 36, 42))
        draw = ImageDraw.Draw(image)
        for index, cells in enumerate(tiles or []):
            for column, row in cells:
                x, y = 440 + 16 * column, 90 + 80 * index + 16 * row
                draw.rectangle((x, y, x + 14, y + 14), fill=(240, 240, 240))
        return image, draw

    def test_white_previews_are_found_by_shape(self):
        image, _ = self.panel([[(1, 0), (0, 1), (1, 1), (2, 1)], [(0, 0), (1, 0), (1, 1), (2, 1)],
                               [(0, 0), (1, 0), (0, 1), (1, 1)]])
        queue, hold = clean._slot_panels(clean._rgb(image), self.LATTICE)
        self.assertEqual((queue, hold), (["T", "Z", "O"], "empty"))

    def test_a_short_bold_word_is_not_an_i_piece(self):
        image, draw = self.panel()
        for index, bars in enumerate(((0, 8), (3, 11), (6, 0), (9, 5))):  # four unlike letters, no gaps
            x = 440 + 15 * index
            draw.rectangle((x, 90, x + 14, 104), fill=(240, 240, 240))
            for bar in bars:
                draw.rectangle((x + 2, 90 + bar, x + 12, 92 + bar), fill=(34, 36, 42))
        self.assertEqual(clean._slot_icons(clean._rgb(image), self.LATTICE, True), [])

    def test_the_shape_reader_completes_the_panel_reader_and_never_replaces_it(self):
        prefer = clean._prefer_slots
        self.assertEqual(prefer(["T"], "J", None), (["T"], "J"))
        self.assertEqual(prefer(["T", "O"], "empty", (["T", "L", "O"], "S")), (["T", "L", "O"], "S"))
        self.assertEqual(prefer(["T", "L", "O", "Z"], "I", (["L", "O", "Z", "S"], "J")),
                         (["T", "L", "O", "Z", "S"], "J"))
        self.assertEqual(prefer(["T", "J"], "Z", (["S", "L", "O"], "T")), (["T", "J"], "Z"))
        self.assertEqual(prefer(["T", "J", "S"], "Z", (["T", "J", "S"], "I"))[1], "Z")


class GridFitTests(unittest.TestCase):
    def test_the_comb_moves_a_shifted_grid_onto_the_lines_and_keeps_a_good_one(self):
        profile = np.zeros(420)
        profile[[40 + 36 * k - 1 for k in range(11)]] = 20.0
        start, step = clean._comb_fit(profile, 43.0, 36.3, 10)
        self.assertAlmostEqual(start, 40.0, delta=1.1)
        self.assertAlmostEqual(step, 36.0, delta=0.2)
        self.assertEqual(clean._comb_fit(profile, 40.0, 36.0, 10), (40.0, 36.0))
        self.assertEqual(clean._comb_fit(np.zeros(420), 43.0, 36.3, 10), (43.0, 36.3))


class UnseenClientTests(unittest.TestCase):
    # Each of these was read wrong by 0.5.11, and each stands for one rule.
    CASES = (("minimal_light_v4", 1), ("custom_glass_v4", 0), ("custom_tile_v4", 0), ("battle_v4", 2),
             ("minimal_dark_v4", 2), ("access_mono_v4", 1), ("access_hc_v4", 0))

    def test_training_clients_of_the_generator_read_exactly(self):
        for name, index in self.CASES:
            client, world, rendered = zoo.draw("training", name, index)
            read, _ = clean.read_clean(rendered.image)
            with self.subTest(client=name, index=index):
                fields, wrong, _ = zoo.score(client, world, rendered.state, read)
                self.assertEqual(([k for k, good in fields.items() if not good], wrong), ([], []))


if __name__ == "__main__":
    unittest.main()
