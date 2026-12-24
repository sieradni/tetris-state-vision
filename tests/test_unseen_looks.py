"""Rules for boards drawn unlike the fixtures: light fields, gaps, marked ghosts, pale previews."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import clean_read_zoo as zoo
import metamorphic_real
from tetris_vision import clean, clean_open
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


class LitCellTests(unittest.TestCase):
    SLATE = {(0, 1), (4, 3), (7, 1)}

    def test_a_slate_block_standing_alone_is_a_block_on_a_dark_field(self):
        image = board((8, 9, 14), (20, 22, 26))
        draw = ImageDraw.Draw(image)
        for column, row in self.SLATE:
            x, y = LEFT + column * CELL, BOTTOM - (row + 1) * CELL
            draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=(56, 61, 80))
        state, _ = clean.read_clean(image)
        self.assertEqual(occupied(state), STACK | self.SLATE)

    def test_the_lighter_squares_of_a_checkered_field_are_empty(self):
        image = board((8, 8, 12), (20, 22, 26), stack=set(), active=set())
        draw = ImageDraw.Draw(image)
        for column in range(10):
            for row in range(20):
                x, y = LEFT + column * CELL, BOTTOM - (row + 1) * CELL
                if (column + row) % 2 and (column, row) not in STACK:
                    draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=(17, 16, 28))
                if (column, row) in STACK | ACTIVE:
                    draw.rectangle((x, y, x + CELL - 1, y + CELL - 1),
                                   fill=BLUE if row == 0 else PURPLE)
        state, _ = clean.read_clean(image)
        self.assertEqual(occupied(state), STACK)


class ClippedPieceTests(unittest.TestCase):
    CELLS, GHOST = {(8, 18), (9, 18), (9, 19), (9, 20)}, {(8, 1), (9, 1), (9, 2), (9, 3)}
    FULL = {(column, 0) for column in range(10)}

    def image(self, ghost):
        image = board((0, 0, 0), (20, 22, 26), stack=self.FULL,
                      active={cell for cell in self.CELLS if cell[1] < 20})
        draw = ImageDraw.Draw(image)
        for column, row in ghost:
            x, y = LEFT + column * CELL, BOTTOM - (row + 1) * CELL
            draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=(84, 32, 104))
        return image

    def test_the_darker_copy_below_names_a_piece_cut_by_the_top_border(self):
        state, _ = clean.read_clean(self.image(self.GHOST))
        self.assertEqual((state.active.piece, set(state.active.cells)), ("J", self.CELLS))
        self.assertEqual(set(state.ghost.cells), self.GHOST)
        self.assertEqual(occupied(state), self.FULL)

    def test_without_the_copy_no_hidden_cell_is_invented_by_this_rule(self):
        array = self.image(set())
        kinds, features = {}, {}
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0.0), (0.0, -CELL))
        for column in range(10):
            for row in range(20):
                feature = clean._features(clean._rgb(array), lattice, column, row)
                features[column, row], kinds[column, row] = feature, clean._classify(feature)
        self.assertEqual(clean._find_clipped_active(kinds, features), (None, set(), set()))


class NumberOverBoardTests(unittest.TestCase):
    """A counter floating over the stack hides a part of a cell and never its state."""

    def setUp(self):
        _, _, render = zoo.draw("training", "web_clean_v4", 0)
        self.image, self.truth = render.image.convert("RGB"), render.state
        lattice = self.truth.board.lattice
        self.place = {"origin": lattice.origin, "u": lattice.u, "v": lattice.v}

    def write(self, ink, outline, seed):
        return metamorphic_real._write_over(self.image, self.place, np.random.default_rng(seed),
                                            "28", 1.8, ink, outline, 8.0)

    def test_the_board_reads_the_same_under_a_number(self):
        for ink, outline in (("white", "black"), ("black", "white")):
            for seed in range(4):
                with self.subTest(ink=ink, seed=seed):
                    state, _ = clean.read_clean(self.write(ink, outline, seed))
                    self.assertEqual(occupied(state), occupied(self.truth))

    def test_the_board_reads_the_same_under_a_coloured_word(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                image = metamorphic_real._write_over(self.image, self.place, np.random.default_rng(seed),
                                                     "DOUBLE", 1.0, (90, 200, 160), "black", 4.0)
                self.assertIsNotNone(clean._word_mask(clean._rgb(image), self.truth.board.lattice))
                state, _ = clean.read_clean(image)
                self.assertEqual(occupied(state), occupied(self.truth))

    def test_landing_marks_in_a_row_are_no_word(self):
        # Three equal squares, each in the middle of its cell, look like letters but for their place.
        image = Image.new("RGB", (720, 700), "black")
        draw = ImageDraw.Draw(image)
        for column in (3, 4, 5):
            x, y = LEFT + column * CELL, BOTTOM - 2 * CELL
            draw.rectangle((x + 7, y + 7, x + 22, y + 22), outline=(120, 120, 120), width=2)
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0.0), (0.0, -CELL))
        self.assertIsNone(clean._word_mask(clean._rgb(image), lattice))

    def test_only_the_number_is_masked(self):
        image = self.write("white", "black", 1)
        lattice = self.truth.board.lattice
        mask = clean._stroke_mask(clean._rgb(image), lattice)
        changed = (np.asarray(image) != np.asarray(self.image)).any(2)
        self.assertGreater(float(mask[changed].mean()), 0.85)
        self.assertLess(float((mask & ~changed).sum()), 0.35 * float(changed.sum()))

    def test_a_board_without_a_number_has_no_mask(self):
        self.assertIsNone(clean._stroke_mask(clean._rgb(self.image), self.truth.board.lattice))
        self.assertIsNone(clean._word_mask(clean._rgb(self.image), self.truth.board.lattice))

    def test_the_covers_keep_the_picture_size_and_repeat(self):
        for name, cover in metamorphic_real.COVERS.items():
            with self.subTest(name):
                first, second = cover(self.image, self.place), cover(self.image, self.place)
                self.assertEqual(first.size, self.image.size)
                self.assertEqual(first.tobytes(), second.tobytes())
                self.assertNotEqual(first.tobytes(), self.image.tobytes())


class PictureWindowTests(unittest.TestCase):
    """A game window lying on a picture is found by its edges; a panel of the game is not one."""

    @staticmethod
    def picture(width, height):
        yy, xx = np.mgrid[0:height, 0:width]
        waves = np.sin(xx / 97.0 + yy / 61.0) + np.sin(xx / 41.0 - yy / 133.0)
        return Image.fromarray(np.stack([90 + 40 * waves, 110 + 30 * waves, 150 + 40 * waves],
                                        axis=2).astype(np.uint8))

    def test_the_box_is_exact_and_the_read_is_that_of_the_window(self):
        _, _, render = zoo.draw("training", "web_clean_v4", 0)
        image, truth = render.image.convert("RGB"), render.state
        desk = self.picture(round(image.width * 1.6), round(image.height * 1.4))
        desk.paste(image, (211, 97))
        self.assertEqual(clean._picture_window_box(clean._rgb(desk)),
                         ((211, 97, 211 + image.width, 97 + image.height), True))
        state, info = clean.read_clean(desk)
        self.assertEqual(info["window"], (211, 97, 211 + image.width, 97 + image.height))
        self.assertEqual(occupied(state), occupied(truth))
        self.assertEqual(state.active.cells, truth.active.cells)
        self.assertEqual([item.piece for item in state.queue.items],
                         [item.piece for item in truth.queue.items])
        self.assertAlmostEqual(state.board.lattice.origin[0],
                               truth.board.lattice.origin[0] + 211, delta=2.0)

    def test_a_pattern_beside_the_board_is_no_queue_and_no_crash(self):
        _, _, render = zoo.draw("training", "web_clean_v4", 0)
        read = clean._panel_read
        with mock.patch.object(clean, "_panel_read",
                               lambda *a, **k: (["O"] * 70, *read(*a, **k)[1:])):
            with mock.patch.object(clean_open, "second_opinion", lambda array, *first: first):
                state, _ = clean.read_clean(render.image.convert("RGB"))
            whole, _ = clean.read_clean(render.image.convert("RGB"))
        self.assertEqual((state.queue.items, state.queue.start_observed), ((), False))
        self.assertEqual(occupied(state), occupied(render.state))
        # The second reader looks beside the board for itself and finds the drawn queue.
        self.assertEqual([item.piece for item in whole.queue.items],
                         [item.piece for item in render.state.queue.items])

    def test_a_picture_without_a_window_has_none(self):
        self.assertIsNone(clean._picture_window_box(clean._rgb(self.picture(900, 700))))

    def test_edges_of_the_game_never_cost_a_complete_read(self):
        # The playfield's own frame makes a box with the frame's edge in each of these.
        for client, index in (("web_glass_v4", 5), ("web_flat_v4", 0), ("custom_tile_v4", 0)):
            _, _, render = zoo.draw("training", client, index)
            with self.subTest(client=client):
                image = render.image.convert("RGB")
                self.assertIsNotNone(clean._picture_window_box(clean._rgb(image)))
                state, _ = clean.read_clean(image)
                self.assertEqual(occupied(state), occupied(render.state))
                self.assertEqual(state.active.cells, render.state.active.cells)


class FieldGlowTests(unittest.TestCase):
    BASE = {"fill": 0.0, "strong": 0.0, "center": 13.0, "center_std": 0.2, "quarter_fill": 0.0,
            "neutral": 0.0, "colored": 0.0}

    def cells(self, **changed):
        features = {(column, row): dict(self.BASE) for column in range(10) for row in range(20)}
        features[4, 4].update(changed)
        return features, {cell: "empty" for cell in features}

    def test_a_glow_is_empty_an_outline_a_ghost_and_a_lit_face_a_block(self):
        for strong, center, expected in ((0.0, 23.0, "empty"), (0.25, 22.0, "ghost"),
                                         (0.9, 60.0, "colored")):
            features, kinds = self.cells(fill=1.0, strong=strong, center=center, colored=0.9)
            kinds[4, 4] = "colored"
            clean._drop_field_glow(kinds, features)
            self.assertEqual(kinds[4, 4], expected)

    def test_a_dark_flat_marker_counts_on_black_only_and_a_large_cover_never(self):
        flat = dict(fill=1.0, quarter_fill=1.0, neutral=1.0, center=19.0)
        for level, size, expected in ((0.0, 4, "garbage"), (13.0, 4, "empty"), (0.0, 12, "empty")):
            features, kinds = self.cells()
            for feature in features.values():
                feature["center"] = level
            marked = [(column, row) for row in range(3) for column in range(4)][:size]
            for cell in marked:
                features[cell].update(flat)
            clean._lift_flat_cells(kinds, features)
            self.assertEqual({kinds[cell] for cell in marked}, {expected})


class CellShapeTests(unittest.TestCase):
    def test_flat_and_tall_cells_are_read_at_their_own_row_height(self):
        for client in ("web_flat_v4", "web_sticker_v4"):
            _, _, render = zoo.draw("training", client, 0)
            truth = render.state
            with self.subTest(client=client):
                state, _ = clean.read_clean(render.image.convert("RGB"))
                self.assertNotAlmostEqual(truth.board.lattice.u[0], -truth.board.lattice.v[1], delta=2.0)
                self.assertAlmostEqual(state.board.lattice.v[1], truth.board.lattice.v[1], delta=0.3)
                self.assertEqual(occupied(state), occupied(truth))
                self.assertEqual(state.active.cells, truth.active.cells)
                self.assertEqual(state.ghost.cells, truth.ghost.cells)

    def test_a_square_board_keeps_its_rows_and_a_full_garbage_row_is_not_the_top(self):
        rows = {(column, row) for column in range(10) for row in range(16)}
        array = clean._rgb(board((0, 0, 0), (20, 22, 26), stack=rows, active=set()))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0.0), (0.0, -CELL))
        self.assertEqual(clean._refit_rows(array, lattice), lattice)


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
        queue, hold, in_a_row = clean._slot_panels(clean._rgb(image), self.LATTICE)
        self.assertEqual((queue, hold, in_a_row), (["T", "Z", "O"], "empty", False))

    def test_a_short_bold_word_is_not_an_i_piece(self):
        image, draw = self.panel()
        for index, bars in enumerate(((0, 8), (3, 11), (6, 0), (9, 5))):  # four unlike letters, no gaps
            x = 440 + 15 * index
            draw.rectangle((x, 90, x + 14, 104), fill=(240, 240, 240))
            for bar in bars:
                draw.rectangle((x + 2, 90 + bar, x + 12, 92 + bar), fill=(34, 36, 42))
        self.assertEqual(clean._slot_icons(clean._rgb(image), self.LATTICE, "right"), [])

    def test_the_shape_reader_completes_the_panel_reader_and_never_replaces_it(self):
        prefer = clean._prefer_slots
        self.assertEqual(prefer(["T"], "J", None), (["T"], "J"))
        self.assertEqual(prefer(["T", "O"], "empty", (["T", "L", "O"], "S", False)), (["T", "L", "O"], "S"))
        self.assertEqual(prefer(["T", "L", "O", "Z"], "I", (["L", "O", "Z", "S"], "J", False)),
                         (["T", "L", "O", "Z", "S"], "J"))
        self.assertEqual(prefer(["T", "J"], "Z", (["S", "L", "O"], "T", False)), (["T", "J"], "Z"))
        self.assertEqual(prefer(["T", "J", "S"], "Z", (["T", "J", "S"], "I", False))[1], "Z")
        self.assertEqual(prefer(["O"], "empty", (["T", "J", "S"], "Z", False)), (["T", "J", "S"], "Z"))


    def test_previews_in_a_row_above_the_board_keep_their_order(self):
        image = Image.new("RGB", (420, 700), (34, 36, 42))
        draw = ImageDraw.Draw(image)
        shapes = ([(0, 0), (1, 0), (0, 1), (1, 1)], [(1, 0), (0, 1), (1, 1), (2, 1)],
                  [(2, 0), (0, 1), (1, 1), (2, 1)])
        for index, cells in enumerate(shapes):
            for column, row in cells:
                x, y = 230 + 60 * index + 14 * column, 30 + 14 * row
                draw.rectangle((x, y, x + 12, y + 12), fill=(240, 240, 240))
        slots = clean._slot_panels(clean._rgb(image), Lattice((60.0, 690.0), (30.0, 0.0), (0.0, -30.0)))
        self.assertEqual(slots, (["O", "T", "L"], "empty", True))
        self.assertEqual(clean._prefer_slots(["T", "O", "L"], "J", slots)[0], ["O", "T", "L"])


class LetterTests(unittest.TestCase):
    def test_a_letter_over_the_board_is_not_a_block(self):
        # The middle bar and slanted legs of a large "A" light all four quarters of one cell.
        image = Image.new("L", (40, 40), 0)
        draw = ImageDraw.Draw(image)
        draw.polygon([(16, 2), (24, 2), (37, 38), (3, 38)], fill=255)
        draw.polygon([(17, 30), (23, 30), (26, 39), (14, 39)], fill=0)
        self.assertFalse(clean._is_drawn_square(np.asarray(image) > 18))
        square = np.zeros((40, 40), dtype=bool)
        square[5:35, 6:36] = True
        self.assertTrue(clean._is_drawn_square(square))

    def test_a_face_a_pixel_off_centre_is_measured_where_it_is(self):
        lum = np.zeros((40, 40), dtype=np.float32)
        lum[8:28, 5:25] = 200.0
        most, least = clean._centred_quarters(lum, 5, 5, 28, 28)
        self.assertLess(most, 1.0)
        self.assertGreater(least, 0.6)


class CoverTests(unittest.TestCase):
    def test_a_cover_lends_no_colour_to_the_cells_it_reaches_into(self):
        lattice = Lattice((60.0, 660.0), (30.0, 0.0), (0.0, -30.0))
        image = Image.new("RGB", (420, 720), (255, 245, 222))
        ImageDraw.Draw(image).rectangle((60, 300, 359, 432), fill=(110, 155, 220))
        array = clean._rgb(image)
        box = (60, 300, 360, 433)  # its lower edge crosses row 7 above the middle of the cell
        whole = clean._features(array, lattice, 4, 7)
        part = clean._visible_part(array, lattice, box, 4, 7)
        self.assertGreater(whole["colored"], 0.2)
        self.assertEqual(part["colored"], 0.0)
        self.assertIsNone(clean._visible_part(array, lattice, box, 4, 2))
        self.assertIsNone(clean._visible_part(array, lattice, box, 4, 9))


class RetryTests(unittest.TestCase):
    def test_a_field_that_reads_well_is_never_repainted(self):
        image = board((0, 0, 0), (20, 22, 26))
        kept, clean._clear_field = clean._clear_field, None
        try:
            state, _ = clean.read_clean(image)
        finally:
            clean._clear_field = kept
        self.assertEqual(set(state.active.cells), ACTIVE)

    def test_two_lattices_of_one_board_are_recognized(self):
        first = Lattice((60.0, 640.0), (30.0, 0.0), (0.0, -30.0))
        self.assertTrue(clean._same_board(first, Lattice((62.0, 646.0), (29.8, 0.0), (0.0, -30.3))))
        self.assertFalse(clean._same_board(first, Lattice((420.0, 640.0), (15.0, 0.0), (0.0, -15.0))))
        self.assertFalse(clean._same_board(None, first))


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
             ("minimal_dark_v4", 2), ("access_mono_v4", 1), ("access_hc_v4", 0), ("minimal_dark_v4", 3))

    def test_training_clients_of_the_generator_read_exactly(self):
        for name, index in self.CASES:
            client, world, rendered = zoo.draw("training", name, index)
            read, _ = clean.read_clean(rendered.image)
            with self.subTest(client=name, index=index):
                fields, wrong, _ = zoo.score(client, world, rendered.state, read)
                self.assertEqual(([k for k, good in fields.items() if not good], wrong), ([], []))


class DrawnGameTests(unittest.TestCase):
    """Training clients of the generator whose fields were read wrong before EXP-258."""

    def fields(self, name, index):
        client, world, rendered = zoo.draw("training", name, index)
        state, _ = clean.read_clean(rendered.image)
        return zoo.score(client, world, rendered.state, state)[0]

    def test_a_block_left_out_by_the_first_reader_is_found(self):
        self.assertTrue(all(self.fields("web_grid_v4", 4).values()))

    def test_a_shadow_on_the_top_rows_is_no_row_of_blocks(self):
        self.assertTrue(self.fields("handheld_light_v4", 0)["board"])

    def test_a_hold_box_below_the_queue_is_no_further_preview(self):
        fields = self.fields("minimal_pixel_v4", 6)
        self.assertTrue(fields["queue"] and fields["hold"])

    def test_only_a_cell_that_looks_like_a_block_counts_as_left_out(self):
        from dataclasses import replace
        image = board((0, 0, 0), (20, 22, 26))
        state, info = clean.read_clean(image)
        self.assertIn((0, 0), occupied(state))
        self.assertNotIn("blocks-left-out", clean_open.doubts(np.asarray(image), state, info))
        rows = [list(row) for row in state.board.rows]
        rows[0][0] = replace(rows[0][0], occupied=False)
        fewer = replace(state, board=replace(state.board, rows=tuple(map(tuple, rows))))
        self.assertIn("blocks-left-out", clean_open.doubts(np.asarray(image), fewer, info))
        # A plate in no block's paint, as lies under a number, is not a block left out.
        x, y = LEFT + 2 * CELL, BOTTOM - 10 * CELL
        ImageDraw.Draw(image).rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=(255, 255, 255))
        self.assertNotIn("blocks-left-out", clean_open.doubts(np.asarray(image), state, info))


if __name__ == "__main__":
    unittest.main()
