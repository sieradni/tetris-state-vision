"""The structural clean read: lattice, cells, garbage, active, ghost, queue and hold."""
import unittest

import numpy as np
from PIL import Image, ImageDraw

from tetris_vision.clean import (_classify, _edge_support, _find_active, _find_dim_ghost_pixels,
                                 _find_embedded_ghost, _find_ghost_pixels, _ghost_evidence,
                                 _inner_floor, _is_bright_ghost, _is_dim_colored,
                                 _is_dim_colour_ghost, _is_translucent_ghost, _panel_piece,
                                 _panel_read, _repair_overlay_cells, _rgb, _row_pitch,
                                 detect_lattice, read_clean, piece_from_cells)
from tetris_vision.state import Lattice
from tetris_vision.runtime import ImageParser
from tetris_vision import example

COLORS = {"T": (160, 60, 220), "Z": (210, 60, 60), "I": (60, 200, 220),
          "O": (230, 190, 40), "L": (230, 140, 30), "J": (70, 90, 220), "S": (90, 210, 70)}
CELL = 24
LEFT, BOTTOM = 200, 600
TOP = BOTTOM - 20 * CELL
RIGHT = LEFT + 10 * CELL


def _cell_box(column, row):
    x0 = LEFT + column * CELL
    y1 = BOTTOM - row * CELL
    return x0, y1 - CELL, x0 + CELL, y1


def _block(draw, column, row, piece):
    x0, y0, x1, y1 = _cell_box(column, row)
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=COLORS[piece])


def _ghost(draw, column, row):
    x0, y0, x1, y1 = _cell_box(column, row)
    draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), outline=(90, 90, 90), width=4)


def _piece(draw, origin_x, top_y, piece, cells):
    for c, r in cells:
        x0 = origin_x + c * CELL
        y0 = top_y + (max(rr for _, rr in cells) - r) * CELL
        draw.rectangle((x0, y0, x0 + CELL - 1, y0 + CELL - 1), fill=COLORS[piece])


def clean_scene():
    image = Image.new("RGB", (640, 640), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((LEFT, TOP, RIGHT, BOTTOM), outline=(240, 240, 240), width=2)
    for column in range(1, 10):
        x = LEFT + column * CELL
        draw.line((x, TOP, x, BOTTOM), fill=(40, 40, 40))
    for row in range(1, 20):
        y = BOTTOM - row * CELL
        draw.line((LEFT, y, RIGHT, y), fill=(40, 40, 40))
    # Settled floor in rows 0 and 1, plus one floating block and one garbage cell.
    for column in range(10):
        _block(draw, column, 0, "L" if column % 2 else "J")
        _block(draw, column, 1, "S")
    _block(draw, 4, 2, "T")
    x0, y0, x1, y1 = _cell_box(8, 5)
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(32, 32, 32))
    # Active T above the board and its ghost at the landing cells (rows 3-4).
    for cell in ((4, 20), (5, 20), (6, 20), (5, 21)):
        _block(draw, *cell, "T")
    for cell in ((4, 3), (5, 3), (6, 3), (5, 4)):
        _ghost(draw, *cell)
    # Hold Z on the left and a vertical queue (T, I) on the right.
    _piece(draw, 100, 180, "Z", ((0, 1), (1, 1), (1, 0), (2, 0)))
    _piece(draw, 500, 150, "T", ((0, 0), (1, 0), (2, 0), (1, 1)))
    _piece(draw, 520, 260, "I", ((0, 0), (1, 0), (2, 0), (3, 0)))
    return image


def empty_board_scene():
    image = Image.new("RGB", (640, 640), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((LEFT, TOP, RIGHT, BOTTOM), outline=(240, 240, 240), width=2)
    for column in range(1, 10):
        x = LEFT + column * CELL
        draw.line((x, TOP, x, BOTTOM), fill=(40, 40, 40))
    for row in range(1, 20):
        y = BOTTOM - row * CELL
        draw.line((LEFT, y, RIGHT, y), fill=(40, 40, 40))
    return image, draw


def _features(**values):
    base = {"colored": 0.0, "neutral": 0.0, "grayish": 0.0, "fill": 0.0, "strong": 0.0,
            "center": 0.0, "center_std": 0.0, "edge_bright": 0.0, "top_fill": 1.0,
            "color": np.zeros(3, dtype=np.float32), "visible": True}
    base.update(values)
    return base


class CleanReadTests(unittest.TestCase):
    def test_pieces_match_their_footprints(self):
        self.assertEqual(piece_from_cells({(0, 0), (1, 0), (2, 0), (1, 1)}), "T")
        self.assertIsNone(piece_from_cells({(0, 0), (1, 0), (2, 0), (3, 1)}))

    def test_the_cell_classifier_handles_overlays_texture_and_outlines(self):
        self.assertEqual(_classify(_features(center=98, fill=1.0, strong=1.0, center_std=16)),
                         "garbage")
        self.assertEqual(_classify(_features(center=55, fill=0.66, strong=0.60,
                                            center_std=80, edge_bright=0.13)), "garbage")
        self.assertEqual(_classify(_features(center=59.6, fill=0.43, strong=0.39,
                                            center_std=79.7, edge_bright=0.17, top_fill=0.38)),
                         "garbage")
        self.assertEqual(_classify(_features(colored=0.62, fill=0.67, strong=0.55, center=110,
                                            center_std=30, edge_bright=0.28)), "empty")
        self.assertEqual(_classify(_features(fill=0.53, strong=0.50, center=71, center_std=92,
                                            edge_bright=0.57)), "empty")
        self.assertEqual(_classify(_features(center=13, fill=0.63, center_std=0.7,
                                            edge_bright=0.08)), "ghost")
        self.assertEqual(_classify(_features(colored=0.17, fill=0.24, strong=0.11,
                                            center=8.67)), "ghost")
        self.assertEqual(_classify(_features(colored=0.48, fill=1.0, strong=0.48, center=63.6,
                                            center_std=39.3)), "colored")
        self.assertEqual(_classify(_features(colored=0.33, fill=0.99, strong=0.50, center=171,
                                            center_std=86, edge_bright=0.14)), "colored")
        self.assertEqual(_classify(_features(colored=0.72, fill=0.84, strong=0.50, center=70,
                                            center_std=66, edge_bright=0.24)), "empty")
        self.assertEqual(_classify(_features(fill=0.85, strong=0.46, center=191,
                                            center_std=82, edge_bright=0.20)), "empty")
        # A large translucent timer glyph leaves a dark grey stroke that is almost, but not
        # fully, a cell (fill 0.88-0.91, no strong pixels).  A full dark garbage cell fills it.
        self.assertEqual(_classify(_features(fill=0.90, center=51, center_std=1)), "empty")
        # A UI banner crossing the top of a cell leaves the top quarter dark.
        self.assertEqual(_classify(_features(center=70, fill=0.61, strong=0.51, center_std=48,
                                            edge_bright=0.06, top_fill=0.0)), "empty")
        # Faint coloured text crossing an empty cell is not the dim coloured ghost outline.
        self.assertEqual(_classify(_features(colored=0.12, fill=0.14, strong=0.08, center=0.0)),
                         "empty")
        self.assertEqual(_classify(_features(colored=0.17, fill=0.19, strong=0.10, center=1.7,
                                            center_std=8.7, color=np.array([90.0, 75.0, 15.0]))),
                         "empty")
        self.assertEqual(_classify(_features(colored=0.15, fill=0.17, strong=0.09, center=8.7,
                                            color=np.array([5.0, 8.0, 13.0]))), "ghost")
        # An attack glow core is saturated red but does not fill the whole cell; a solid mino
        # fills at least 96 percent with its colour.
        self.assertEqual(_classify(_features(colored=0.96, fill=0.95, strong=0.81, center=93.8,
                                            center_std=9.3, edge_bright=0.70)), "empty")
        self.assertEqual(_classify(_features(colored=0.97, fill=0.97, strong=0.97, center=107.9,
                                            center_std=6.6, edge_bright=0.32)), "colored")
        # A coloured digit painted over grey garbage leaves the cell mostly neutral grey.
        self.assertEqual(_classify(_features(colored=0.55, neutral=0.38, fill=1.0, strong=0.72,
                                            center=89.6, center_std=27.5, edge_bright=0.08)),
                         "garbage")
        self.assertEqual(_classify(_features(colored=0.28, neutral=0.70, fill=1.0, strong=0.90,
                                            center=66.7, center_std=8.5, edge_bright=0.08)),
                         "garbage")
        # A real coloured mino under a white score glyph keeps a saturated background.
        self.assertEqual(_classify(_features(colored=0.33, neutral=0.28, fill=0.99, strong=0.50,
                                            center=171, center_std=86, edge_bright=0.14)), "colored")
        # A bright unsaturated cream panel background is not garbage or a pale mino.
        self.assertEqual(_classify(_features(center=230, fill=1.0, strong=1.0, neutral=0.0,
                                            colored=0.0, top_fill=1.0)), "empty")
        self.assertEqual(_classify(_features(center=216.7, fill=1.0, strong=0.89, colored=0.308,
                                            edge_bright=0.805, center_std=58.2,
                                            color=np.array([229.0, 220.0, 200.0]))), "empty")
        # A bright translucent ghost on a bright panel is a ghost and counts as ghost evidence
        # before the dark-centre gate.
        bright = _features(center=185, fill=0.98, strong=0.95, neutral=0.05, colored=0.18,
                           edge_bright=0.60, center_std=3.0)
        self.assertEqual(_classify(bright), "ghost")
        self.assertEqual(_ghost_evidence({(0, 0): bright}, {(0, 0): bright}), 1)
        # A pale ghost cell whose outline pushes the tinted fraction just past the solid-mino
        # threshold stays a ghost instead of becoming a locked block.
        pale = _features(center=213.3, fill=1.0, strong=1.0, neutral=0.0, colored=0.315,
                         edge_bright=1.0, center_std=0.0)
        self.assertEqual(_classify(pale), "ghost")
        self.assertEqual(_ghost_evidence({(0, 0): pale}, {(0, 0): pale}), 1)
        # A muted teal/grey shadow cell below a ghost outline has no bright edge and is not a
        # locked mino; a dark header-dimmed saturated mino still passes the dim-active gate.
        self.assertEqual(_classify(_features(colored=0.63, neutral=0.22, grayish=0.31,
                                            fill=1.0, strong=0.57, center=82.2,
                                            center_std=9.62, edge_bright=0.07,
                                            color=np.array([32.7, 93.2, 123.9]))), "empty")
        # A bright textured coloured mino with mostly neutral pixels is not a muted dark cell.
        self.assertEqual(_classify(_features(colored=0.33, neutral=0.28, grayish=0.46,
                                            fill=0.99, strong=0.50, center=171.3,
                                            center_std=85.6, edge_bright=0.14,
                                            color=np.array([81.8, 58.2, 62.4]))), "colored")
        # A dim garbage cell with a low top fill is garbage when its centre is bright enough,
        # while a low-centre partial streak with the same top fill is empty.
        self.assertEqual(_classify(_features(center=111.4, fill=0.59, strong=0.53,
                                            neutral=0.34, grayish=0.59, top_fill=0.12,
                                            edge_bright=0.14)), "garbage")
        self.assertEqual(_classify(_features(center=68.8, fill=0.61, strong=0.43,
                                            neutral=0.70, grayish=0.61, top_fill=0.25,
                                            edge_bright=0.10)), "empty")
        dim_active = _features(colored=0.0, neutral=0.10, grayish=0.10, fill=0.95,
                               center=40.0, center_std=4.0, edge_bright=0.05,
                               color=np.array([90.0, 30.0, 30.0]))
        self.assertTrue(_is_dim_colored(dim_active))
        self.assertFalse(_is_dim_colored(_features(colored=0.6, neutral=0.2, grayish=0.2,
                                                   fill=0.95, center=40.0, center_std=4.0,
                                                   color=np.array([40.0, 50.0, 55.0]))))
        # A near-full neutral grey garbage cell with a bright ornament near its border stays
        # garbage; a bluish-tinted translucent ghost stays a ghost over a dark panel.
        self.assertEqual(_classify(_features(center=120.0, fill=0.92, grayish=0.88,
                                            neutral=0.62, center_std=24.0, strong=0.5)), "garbage")
        # A flat near-full neutral background cell with no bright ornament is not garbage.
        self.assertEqual(_classify(_features(center=50.9, fill=0.91, grayish=0.91,
                                            neutral=0.91, center_std=0.6, strong=0.0)), "empty")
        tinted_ghost = _features(center=52.0, fill=0.96, center_std=5.0, colored=0.35,
                                 neutral=0.40, color=np.array([35.0, 42.0, 48.0]))
        self.assertTrue(_is_translucent_ghost(tinted_ghost, 36.7))
        self.assertFalse(_is_translucent_ghost(_features(center=52.0, fill=0.96,
                                                        center_std=5.0, colored=0.62,
                                                        neutral=0.10,
                                                        color=np.array([80.0, 40.0, 20.0])), 36.7))

    def test_overlay_cell_repair_promotes_supported_minos_and_drops_isolated_streaks(self):
        color = np.array([70.0, 90.0, 220.0])
        kinds = {(2, 3): "empty", (1, 3): "colored", (3, 3): "colored"}
        features = {
            (2, 3): _features(colored=0.50, neutral=0.18, grayish=0.31, fill=0.92,
                              strong=0.42, center=58.0, center_std=30.0, color=color),
            (1, 3): _features(colored=1.0, fill=1.0, strong=1.0, center=100.0,
                              center_std=4.0, color=color),
            (3, 3): _features(colored=1.0, fill=1.0, strong=1.0, center=100.0,
                              center_std=4.0, color=color),
        }
        kinds[(7, 8)] = "colored"
        features[(7, 8)] = _features(colored=0.63, fill=1.0, strong=0.57, center=82.0,
                                     center_std=19.0, edge_bright=0.05,
                                     color=np.array([160.0, 70.0, 190.0]))
        # Textured gray garbage with no clean same-colour neighbour is a real stack cell.
        kinds[(5, 5)] = "garbage"
        features[(5, 5)] = _features(colored=0.0, fill=1.0, strong=1.0, center=127.0,
                                     center_std=65.0)
        _repair_overlay_cells(kinds, features)
        self.assertEqual(kinds[(2, 3)], "colored")
        self.assertEqual(kinds[(7, 8)], "empty")
        self.assertEqual(kinds[(5, 5)], "garbage")
    def test_a_large_coloured_background_is_not_an_active_piece(self):
        kinds = {(c, r): "colored" for c in range(4) for r in (20, 21, 22)}
        features = {cell: _features(colored=1.0, color=np.array([200.0, 60.0, 60.0]))
                    for cell in kinds}
        self.assertIsNone(_find_active(kinds, features)[0])

    def test_dim_coloured_ghost_and_background_active_are_separated(self):
        active = _features(colored=1.0, fill=1.0, strong=1.0, center=150.0, center_std=0.5,
                           color=np.array([254.0, 192.0, 43.0]))
        ghost = _features(colored=1.0, fill=1.0, strong=1.0, center=80.0, center_std=0.2,
                          color=np.array([127.0, 94.0, 20.0]))
        self.assertTrue(_is_dim_colour_ghost(ghost))
        self.assertTrue(_is_dim_colour_ghost(ghost, active))
        scenery = _features(colored=1.0, fill=1.0, strong=0.0, center=54.0, center_std=0.4,
                            color=np.array([9.0, 73.0, 78.0]))
        self.assertFalse(_is_dim_colour_ghost(scenery, active))
        kinds = {(4, 7): "colored", (4, 8): "colored", (5, 8): "colored", (5, 9): "colored"}
        features = {cell: dict(ghost) for cell in kinds}
        piece, cells = _find_dim_ghost_pixels(kinds, features)
        self.assertEqual(piece, "Z")
        self.assertEqual(cells, set(kinds))
        dim_kinds = {(0, r): "colored" for r in range(21, 25)}
        dim_features = {cell: dict(scenery) for cell in dim_kinds}
        self.assertIsNone(_find_active(dim_kinds, dim_features)[0])
        kinds = {(4, 15): "colored", (4, 16): "colored", (5, 16): "colored", (5, 17): "colored",
                 (0, 0): "colored", (1, 0): "colored"}
        features = {cell: dict(active) for cell in kinds}
        for cell in ((0, 0), (1, 0)):
            features[cell] = _features(colored=1.0, fill=1.0, strong=1.0, center=220.0,
                                       center_std=1.0, color=np.array([200.0, 60.0, 60.0]))
        piece, full, visible = _find_active(kinds, features)
        self.assertEqual(piece, "Z")
        self.assertEqual(full, {(4, 15), (4, 16), (5, 16), (5, 17)})
        kinds = {(3, 19): "colored", (4, 19): "colored", (5, 19): "colored", (3, 20): "empty"}
        features = {cell: dict(active) for cell in kinds}
        features[(3, 20)] = _features()
        for cell in ((3, 19), (4, 19), (5, 19)):
            features[cell] = _features(colored=1.0, fill=1.0, strong=1.0, center=100.0,
                                       center_std=1.0, color=np.array([28.0, 68.0, 203.0]))
        piece, full, visible = _find_active(kinds, features, preferred_piece="J")
        self.assertEqual(piece, "J")
        self.assertEqual(full, {(3, 19), (4, 19), (5, 19), (3, 20)})
        kinds = {(3, 21): "colored", (4, 21): "colored", (5, 21): "colored", (3, 20): "empty"}
        features = {cell: _features(colored=1.0, fill=1.0, strong=0.0, center=50.0,
                                   center_std=2.0, color=np.array([83.0, 45.0, 22.0]))
                    for cell in ((3, 21), (4, 21), (5, 21))}
        features[(3, 20)] = _features()
        self.assertIsNone(_find_active(kinds, features)[0])
        piece, full, visible = _find_active(kinds, features, preferred_piece="L")
        self.assertEqual(piece, "L")
        self.assertEqual(full, {(3, 21), (4, 21), (5, 21), (5, 22)})
        self.assertEqual(visible, {(3, 21), (4, 21), (5, 21)})
        self.assertNotIn((3, 20), full)

    def test_a_short_bar_overlay_needs_many_offgrid_runs(self):
        from tetris_vision.clean import _overlay_present, _skew_search, _detect_work_lattice
        def present(draw_lines):
            image, draw = empty_board_scene()
            draw_lines(draw)
            array = _rgb(image)
            skew = _skew_search(array)["angle"]
            work, lattice, _, _, _ = _detect_work_lattice(array, skew)
            return _overlay_present(work, lattice)
        def short_bar(lines):
            def draw_lines(draw):
                xs = [int(round(LEFT + (col + offset) * CELL))
                      for col in range(10) for offset in (0.35, 0.65)]
                y0 = int(round(TOP + 2 * CELL))
                for x in xs[:lines]:
                    draw.line((x, y0, x, int(round(y0 + 2.8 * CELL))),
                              fill=(230, 80, 220), width=3)
            return present(draw_lines)
        def long_bar(lines):
            def draw_lines(draw):
                y0 = int(round(TOP + 2 * CELL))
                for col in range(lines):
                    x = int(round(LEFT + (col + 0.5) * CELL))
                    draw.line((x, y0, x, int(round(y0 + 8.0 * CELL))),
                              fill=(230, 80, 220), width=3)
            return present(draw_lines)
        self.assertFalse(short_bar(15))
        self.assertTrue(short_bar(20))
        self.assertFalse(long_bar(4))
        self.assertTrue(long_bar(5))

    def test_faint_dark_ghost_groups_are_not_a_ghost_piece(self):
        kinds = {(c, 18): "ghost" for c in range(6, 10)}
        faint = {cell: _features(fill=0.26, center=14.6, center_std=8.0, colored=0.24)
                 for cell in kinds}
        self.assertEqual(_find_ghost_pixels(kinds, faint), (None, set()))
        dark = {cell: _features(fill=0.55, center=15.1, strong=0.39, center_std=0.9,
                                colored=0.13, color=np.array([26.9, 18.3, 0.0]))
                for cell in kinds}
        piece, cells = _find_ghost_pixels(kinds, dark)
        self.assertEqual(piece, "I")
        self.assertEqual(cells, set(kinds))

    def test_a_thick_bottom_frame_anchors_on_its_inner_floor_edge(self):
        image = Image.new("RGB", (500, 300), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.line((100, 200, 400, 200), fill=(230, 120, 60), width=3)
        draw.line((100, 216, 400, 216), fill=(230, 120, 60), width=3)
        _, horizontal = _edge_support(_rgb(image))
        floor = _inner_floor(horizontal, 100, 400, 216, 30.0, 300)
        self.assertLessEqual(abs(floor - 200), 1.5, "the inner frame edge is the cell floor")
        single = Image.new("RGB", (500, 300), (0, 0, 0))
        ImageDraw.Draw(single).line((100, 200, 400, 200), fill=(230, 120, 60), width=3)
        _, single_horizontal = _edge_support(_rgb(single))
        self.assertEqual(_inner_floor(single_horizontal, 100, 400, 200, 30.0, 300), 200)
        self.assertEqual(_inner_floor(single_horizontal, 100, 400, 299, 30.0, 300), 299)

    def test_tall_cells_measure_the_row_pitch_from_the_vertical_frame(self):
        image = Image.new("RGB", (500, 650), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.line((100, 80, 100, 600), fill=(230, 120, 60), width=3)
        draw.line((350, 80, 350, 600), fill=(230, 120, 60), width=3)
        draw.line((100, 80, 350, 80), fill=(230, 120, 60), width=3)
        draw.line((100, 600, 350, 600), fill=(230, 120, 60), width=3)
        pitch = _row_pitch(_rgb(image), 100, 350, 600, 25.0)
        self.assertLessEqual(abs(pitch - 26.0), 0.7)
        self.assertGreater(pitch, 25.0, "the row pitch is measured, not copied from the column pitch")
        cropped = image.crop((0, 80, 500, 650))
        self.assertEqual(_row_pitch(_rgb(cropped), 100, 350, 520, 25.0), 25.0,
                         "a frame cut by the image top falls back to the square pitch")

    def test_the_queue_keeps_all_previews_and_ignores_icons_and_badges(self):
        image = clean_scene()
        draw = ImageDraw.Draw(image)
        for top in (330, 390, 450, 510, 570):
            _piece(draw, 520, top, "O", ((0, 0), (1, 0), (0, 1), (1, 1)))
        # Tiny left icon (recognised as T but far smaller than the real hold piece).
        for c, r in ((0, 0), (1, 0), (2, 0), (1, 1)):
            draw.rectangle((60 + c * 8, 50 + r * 8, 60 + c * 8 + 7, 50 + r * 8 + 7),
                           fill=COLORS["T"])
        # Large square UI badge: too big for a 2x2 panel piece at the board pitch.
        draw.rectangle((20, 320, 99, 399), fill=COLORS["O"])
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", "Z"))
        self.assertEqual([(item.status, item.piece) for item in state.queue.items],
                         [("observed", "T"), ("observed", "I")]
                         + [("observed", "O")] * 5)

    def test_an_interior_active_piece_at_rest_reports_its_overlapping_ghost(self):
        image, draw = empty_board_scene()
        for column in range(4):
            x0, y0, x1, y1 = _cell_box(column, 0)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(32, 32, 32))
        cells = ((0, 2), (0, 3), (1, 1), (1, 2))
        for cell in cells:
            _block(draw, *cell, "S")
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.active.status, state.active.piece), ("observed", "S"))
        self.assertEqual(set(state.active.cells), set(cells))
        self.assertEqual((state.ghost.status, state.ghost.piece), ("observed", "S"))
        self.assertEqual(set(state.ghost.cells), set(cells))
        occupied = [[cell.occupied for cell in row] for row in state.board.rows]
        self.assertTrue(occupied[0][1], "garbage below the resting piece stays locked")
        self.assertFalse(occupied[2][0], "the active cells are not part of the locked board")

    def test_a_fault_cross_cell_does_not_break_the_active_piece(self):
        image, draw = empty_board_scene()
        for column in range(4):
            x0, y0, x1, y1 = _cell_box(column, 0)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(36, 28, 68))
        cells = ((3, 20), (4, 20), (4, 21), (5, 21))
        for column, row in cells:
            x0, y0, x1, y1 = _cell_box(column, row)
            color = (249, 75, 63) if (column, row) == (4, 21) else (165, 234, 49)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=color)
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.active.status, state.active.piece), ("observed", "S"))
        self.assertEqual(set(state.active.cells), set(cells))

    def test_a_popup_covered_active_cell_is_completed_from_its_visible_colour(self):
        kinds = {(c, r): "empty" for c in range(10) for r in range(25)}
        features = {(c, r): _features() for c in range(10) for r in range(25)}
        cells = ((4, 17), (4, 18), (5, 18), (6, 18))
        for c, r in ((0, 0), (0, 1), (1, 0), (1, 1), (8, 0), (8, 1)):
            kinds[(c, r)] = "colored"
            features[(c, r)] = _features(colored=1.0, color=np.array([180.0, 80.0, 60.0]))
        for cell in cells:
            kinds[cell] = "colored"
            features[cell] = _features(colored=1.0, color=np.array([230.0, 116.0, 46.0]))
        kinds[(6, 18)] = "empty"
        features[(6, 18)] = _features(colored=0.50, fill=0.66, strong=0.64, center=106.6,
                                      center_std=84.0, edge_bright=0.73,
                                      color=np.array([234.0, 127.0, 62.0]))
        piece, full, visible = _find_active(kinds, features)
        self.assertEqual(piece, "L")
        self.assertEqual(set(full), set(cells))
        self.assertEqual(set(visible), set(cells))

    def test_a_bright_piece_resting_on_a_coloured_stack_is_active(self):
        image, draw = empty_board_scene()
        for column in range(4):
            x0, y0, x1, y1 = _cell_box(column, 0)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(36, 28, 68))
        cells = ((0, 2), (0, 3), (1, 1), (1, 2))
        for column, row in cells:
            x0, y0, x1, y1 = _cell_box(column, row)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(212, 107, 45))
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.active.status, state.active.piece), ("observed", "S"))
        self.assertEqual(set(state.active.cells), set(cells))
        self.assertEqual((state.ghost.status, state.ghost.piece), ("observed", "S"))
        self.assertEqual(set(state.ghost.cells), set(cells))
        occupied = [[cell.occupied for cell in row] for row in state.board.rows]
        self.assertTrue(occupied[0][0], "the dim stack stays locked")
        self.assertFalse(occupied[2][0], "the resting active cells are not locked")

    def test_a_dark_ghost_is_separated_from_same_shaped_garbage_by_fill_and_contact(self):
        active = "J"
        active_cells = {(3, 19), (3, 18), (4, 18), (5, 18)}
        candidate = {(3, 7), (3, 6), (4, 6), (5, 6)}
        locked = {(5, 5)}
        kinds = {cell: "garbage" for cell in candidate | locked}
        solid = set(kinds)
        ghost_features = {cell: _features(center=37, fill=1.0, neutral=1.0,
                                          color=np.array([38.0, 37.0, 36.0], dtype=np.float32))
                          for cell in kinds}
        for cell in locked:
            ghost_features[cell] = _features(center=85, fill=1.0, neutral=1.0, strong=1.0,
                                              color=np.array([85.0, 85.0, 84.0], dtype=np.float32))
        self.assertEqual(_find_embedded_ghost(active, active_cells, solid, kinds, ghost_features),
                         candidate, "tinted textured ghost at the landing is a ghost")
        # Pure equal-channel flat gray is opaque garbage even at the same landing shape.
        flat_features = {cell: _features(center=32, fill=1.0, neutral=1.0,
                                         color=np.array([32.0, 32.0, 32.0], dtype=np.float32))
                         for cell in kinds}
        for cell in locked:
            flat_features[cell] = _features(center=85, fill=1.0, neutral=1.0, strong=1.0,
                                             color=np.array([85.0, 85.0, 85.0], dtype=np.float32))
        self.assertEqual(_find_embedded_ghost(active, active_cells, solid, kinds, flat_features),
                         set(), "flat pure-gray garbage is not reinterpreted as a ghost")
        # A ghost floats; a candidate with extra side/bottom stack contacts is embedded garbage.
        touching = set(solid) | {(2, 6)}
        kinds[(2, 6)] = "garbage"
        ghost_features[(2, 6)] = _features(center=85, fill=1.0, neutral=1.0,
                                            color=np.array([85.0, 85.0, 84.0], dtype=np.float32))
        self.assertEqual(_find_embedded_ghost(active, active_cells, touching, kinds, ghost_features),
                         set())

    def test_small_cells_on_a_bright_panel_assemble_into_queue_and_hold(self):
        image = Image.new("RGB", (640, 640), (250, 246, 228))
        draw = ImageDraw.Draw(image)
        # Bright cream panel (unsaturated, so it does not enter the component mask).
        # Small outlined-style cells laid out as a vertical queue on the right.
        for x, y in ((540, 80), (549, 80), (540, 89), (549, 89)):
            draw.rectangle((x, y, x + 6, y + 6), fill=(90, 210, 70))  # O
        for x, y in ((540, 140), (549, 140), (558, 140), (567, 140)):
            draw.rectangle((x, y, x + 6, y + 6), fill=(60, 200, 220))  # I
        # Hold T on the left in the same small-cell style.
        for x, y in ((60, 100), (69, 100), (78, 100), (69, 91)):
            draw.rectangle((x, y, x + 6, y + 6), fill=(160, 60, 220))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0), (0, -CELL))
        queue, hold = _panel_read(_rgb(image), lattice)
        self.assertEqual(queue, ["O", "I"])
        self.assertEqual(hold, "T")

    def test_the_topmost_left_piece_is_the_hold_not_a_larger_badge_below(self):
        image = clean_scene()
        draw = ImageDraw.Draw(image)
        # A combo/attack starburst badge below the hold panel draws a larger O-shaped
        # component on the left; the topmost left piece is still the hold Z.
        _piece(draw, 90, 330, "O", ((0, 0), (1, 0), (0, 1), (1, 1)))
        draw.rectangle((60, 300, 220, 390), fill=COLORS["O"])
        # A small UI glyph above the hold panel is dropped by area.
        for c, r in ((0, 0), (1, 0), (2, 0), (1, 1)):
            draw.rectangle((80 + c * 7, 120 + r * 7, 80 + c * 7 + 6, 120 + r * 7 + 6),
                           fill=COLORS["T"])
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", "Z"))

    def test_a_clean_frame_reads_every_field(self):
        state, info = read_clean(clean_scene())
        self.assertIsNotNone(state)
        lattice = state.board.lattice
        self.assertAlmostEqual(lattice.origin[0], LEFT, delta=2.0)
        self.assertAlmostEqual(lattice.origin[1], BOTTOM, delta=2.0)
        self.assertAlmostEqual(lattice.u[0], CELL, delta=0.3)
        self.assertAlmostEqual(lattice.v[1], -CELL, delta=0.3)
        occupied = [[cell.occupied for cell in row] for row in state.board.rows]
        for column in range(10):
            self.assertTrue(occupied[0][column])
            self.assertTrue(occupied[1][column])
        self.assertTrue(occupied[2][4])
        self.assertTrue(occupied[5][8], "the garbage cell is a locked board cell")
        self.assertFalse(occupied[5][7])
        self.assertEqual((state.active.status, state.active.piece), ("observed", "T"))
        self.assertEqual(set(state.active.cells), {(4, 20), (5, 20), (6, 20), (5, 21)})
        self.assertEqual((state.ghost.status, state.ghost.piece), ("observed", "T"))
        self.assertEqual(set(state.ghost.cells), {(4, 3), (5, 3), (6, 3), (5, 4)})
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", "Z"))
        self.assertEqual([(item.status, item.piece) for item in state.queue.items],
                         [("observed", "T"), ("observed", "I")])

    def test_dark_background_and_bright_gray_garbage_are_separated(self):
        # A flat dark background/rock fill is empty, not garbage or a ghost outline.
        self.assertEqual(_classify(_features(center=18.7, fill=1.0, strong=0.0, neutral=1.0,
                                            grayish=1.0, center_std=0.0)), "empty")
        # A tinted textured rock cell with bright pixels below half fill is empty, not garbage.
        self.assertEqual(_classify(_features(center=33.4, fill=0.977, strong=0.338,
                                            neutral=0.562, colored=0.368, grayish=0.30,
                                            center_std=21.3, edge_bright=0.0, top_fill=0.927)),
                         "empty")
        # A dark ghost outline remains a ghost; dark flat garbage remains garbage.
        self.assertEqual(_classify(_features(center=15.1, fill=0.545, strong=0.391,
                                            neutral=0.0, colored=0.133, center_std=0.88,
                                            top_fill=0.74,
                                            color=np.array([26.9, 18.3, 0.0], dtype=np.float32))),
                         "ghost")
        self.assertEqual(_classify(_features(center=32.0, fill=1.0, strong=0.0, neutral=1.0,
                                            grayish=1.0, center_std=0.0)), "garbage")
        # A bright neutral-gray flat-client garbage fill has no neutral pixels under 170.
        self.assertEqual(_classify(_features(center=192.0, fill=1.0, strong=1.0, neutral=0.0,
                                            colored=0.0, grayish=1.0, center_std=0.0)),
                         "garbage")
        # A warm bright cream background is still empty, not garbage.
        self.assertEqual(_classify(_features(center=230.0, fill=1.0, strong=1.0, neutral=0.0,
                                            colored=0.0, grayish=0.0, center_std=0.0,
                                            color=np.array([255.0, 246.0, 222.0], dtype=np.float32))),
                         "empty")

    def test_a_translucent_banner_tint_does_not_split_an_active_piece(self):
        kinds = {(c, r): "empty" for c in range(10) for r in range(25)}
        features = {(c, r): _features() for c in range(10) for r in range(25)}
        cells = ((7, 20), (8, 20), (8, 19), (9, 19))
        for cell in cells:
            kinds[cell] = "colored"
            color = np.array([234.0, 49.0, 59.0]) if cell[1] == 20 else np.array([236.0, 89.0, 97.0])
            features[cell] = _features(colored=1.0, fill=1.0, strong=1.0, color=color)
        for cell in ((0, 0), (1, 0)):
            kinds[cell] = "colored"
            features[cell] = _features(colored=1.0, color=np.array([180.0, 80.0, 60.0]))
        piece, full, visible = _find_active(kinds, features)
        self.assertEqual(piece, "Z")
        self.assertEqual(set(full), set(cells))
        self.assertEqual(set(visible), set(cells))

    def test_a_playfield_ending_above_the_lower_third_is_still_found(self):
        image = Image.new("RGB", (640, 1000), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        left, right, bottom, cell = 160, 480, 680, 32
        top = bottom - 20 * cell
        draw.rectangle((left, top, right, bottom), outline=(240, 240, 240), width=2)
        for column in range(1, 10):
            x = left + column * cell
            draw.line((x, top, x, bottom), fill=(40, 40, 40))
        for row in range(1, 20):
            y = bottom - row * cell
            draw.line((left, y, right, y), fill=(40, 40, 40))
        draw.line((left, 960, right, 960), fill=(230, 230, 230), width=3)
        lattice, confidence = detect_lattice(image)
        self.assertIsNotNone(lattice)
        self.assertGreater(float(confidence), 0.5)
        self.assertLessEqual(abs(lattice.origin[0] - left), 2.0)
        self.assertLessEqual(abs(lattice.origin[1] - bottom), 2.0)
        self.assertLessEqual(abs(lattice.u[0] - cell), 0.6)
        self.assertLessEqual(abs(lattice.v[1] + cell), 0.6)

    def test_larger_small_cells_and_edge_clipped_ui_pieces_are_filtered_from_panel(self):
        image = Image.new("RGB", (640, 700), (250, 246, 228))
        draw = ImageDraw.Draw(image)
        # Outlined preview cells are larger relative to the board pitch on compact screens.
        for x, y in ((540, 80), (553, 80), (540, 93), (553, 93)):
            draw.rectangle((x, y, x + 9, y + 9), fill=(230, 190, 40))  # O
        for x, y in ((540, 150), (553, 150), (566, 150), (579, 150)):
            draw.rectangle((x, y, x + 9, y + 9), fill=(60, 200, 220))  # I
        # Hold T on the left in the same larger small-cell style.
        for x, y in ((60, 95), (73, 95), (86, 95), (73, 108)):
            draw.rectangle((x, y, x + 9, y + 9), fill=(160, 60, 220))
        # Edge-clipped top-right banner piece and a piece below the playfield band.
        for x, y in ((540, 0), (553, 0), (566, 0), (579, 0)):
            draw.rectangle((x, y, x + 9, y + 9), fill=(60, 200, 220))
        for x, y in ((550, 630), (563, 630), (550, 643), (563, 643)):
            draw.rectangle((x, y, x + 9, y + 9), fill=(230, 190, 40))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0), (0, -CELL))
        queue, hold = _panel_read(_rgb(image), lattice)
        self.assertEqual(queue, ["O", "I"])
        self.assertEqual(hold, "T")

    def test_a_board_only_crop_uses_the_structural_read_and_reports_absent_queue(self):
        # A tightly cropped mobile frame shows only the playfield: the board fills the
        # image width, so there is no room for a queue panel beside it.
        left, bottom, cell = 25, 690, 34
        image = Image.new("RGB", (390, 730), (250, 220, 100))
        draw = ImageDraw.Draw(image)
        right, top = left + 10 * cell, bottom - 20 * cell
        draw.rectangle((left, top, right, bottom), outline=(240, 240, 240), width=2)
        for column in range(1, 10):
            x = left + column * cell
            draw.line((x, top, x, bottom), fill=(40, 40, 40))
        for row in range(1, 20):
            y = bottom - row * cell
            draw.line((left, y, right, y), fill=(40, 40, 40))
        for column in range(4):
            x0, y0 = left + column * cell, bottom - cell
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=(120, 110, 135))
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertTrue(info["board_only"])
        self.assertEqual(state.queue.visibility, "absent")
        self.assertEqual(state.queue.items, ())
        self.assertTrue(state.board.rows[0][0].occupied)
        parser = ImageParser.from_checkpoint(example.example_checkpoint())
        shipped = parser.parse_image(image)
        self.assertEqual(shipped.producer, "clean-structure")

    def test_downscaled_ghosts_bright_panel_overlays_and_dim_overlaid_cells_classify(self):
        # A downscaled/compressed pale ghost cell has a wider centre spread than a crisp panel.
        pale = _features(center=206.0, fill=1.0, strong=0.93, neutral=0.0, colored=0.371,
                         edge_bright=1.0, center_std=14.0)
        self.assertEqual(_classify(pale), "ghost")
        # A cream/yellow background cell with anti-aliased grid pixels stays empty.
        self.assertEqual(_classify(_features(center=241.0, fill=1.0, strong=0.933,
                                            neutral=0.20, colored=0.0, grayish=0.0,
                                            edge_bright=1.0, center_std=1.38)), "empty")
        # A bright neutral-gray garbage cell under a score overlay stays occupied.
        self.assertEqual(_classify(_features(center=233.4, fill=1.0, strong=1.0,
                                            neutral=0.381, colored=0.0, grayish=1.0,
                                            edge_bright=0.204, center_std=46.3)), "garbage")
        # A dim cell fully covered by a saturated overlay keeps its mixed fill as occupied.
        self.assertEqual(_classify(_features(center=42.0, fill=1.0, strong=0.322,
                                            neutral=0.321, colored=0.679, grayish=0.0,
                                            edge_bright=0.035, center_std=14.1)), "garbage")

    def test_a_weak_frame_tail_uses_the_visible_top_frame_for_row_pitch(self):
        image = Image.new("RGB", (400, 380), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        # Strong vertical frame lines plus a faint compression-like 3 px tail past the floor.
        draw.rectangle((100, 2, 102, 362), fill=(255, 255, 255))
        draw.rectangle((280, 2, 282, 362), fill=(255, 255, 255))
        draw.rectangle((100, 363, 102, 365), fill=(20, 20, 20))
        draw.rectangle((280, 363, 282, 365), fill=(20, 20, 20))
        draw.rectangle((100, 2, 282, 4), fill=(255, 255, 255))  # visible top frame
        pitch = _row_pitch(_rgb(image), 100, 280, 362, 18.0)
        self.assertLessEqual(abs(pitch - 18.0), 0.1,
                             "the weak tail does not overstate the row pitch")

    def test_highlighted_slot_cells_do_not_merge_with_the_slot_background(self):
        image = Image.new("RGB", (640, 640), (250, 246, 228))
        draw = ImageDraw.Draw(image)
        # Yellow highlighted NEXT slot.  Dark anti-aliased outline pixels are saturated but dark;
        # they must not join the cyan cells to each other or to the slot background.
        draw.rectangle((505, 145, 630, 190), fill=(252, 215, 80))
        draw.rectangle((516, 158, 558, 171), fill=(72, 41, 54))
        for x in (519, 528, 537, 546):
            draw.rectangle((x, 161, x + 6, 167), fill=(48, 171, 186))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0), (0, -CELL))
        queue, hold = _panel_read(_rgb(image), lattice)
        self.assertEqual(queue, ["I"])

    def test_a_slightly_rotated_clean_frame_is_deskewed_and_mapped_back(self):
        plain = clean_scene()
        draw = ImageDraw.Draw(plain)
        # Cell borders keep every block visibly inset from its cell edge, as in real skins.
        for column in range(11):
            x = LEFT + column * CELL
            draw.line((x, TOP - 2 * CELL, x, BOTTOM), fill=(20, 20, 20), width=2)
        for row in range(23):
            y = BOTTOM - row * CELL
            draw.line((LEFT, y, RIGHT, y), fill=(20, 20, 20), width=2)
        plain_state, _ = read_clean(plain)
        rotated = plain.rotate(2.0, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))
        state, info = read_clean(rotated)
        self.assertIsNotNone(state)
        lattice = state.board.lattice
        self.assertGreater(abs(lattice.u[1]), 0.2, "horizontal axis carries the rotation")
        self.assertLess(abs(lattice.u[0] * lattice.v[0] + lattice.u[1] * lattice.v[1]), 2.0,
                        "axes stay orthogonal")
        self.assertAlmostEqual((lattice.u[0] ** 2 + lattice.u[1] ** 2) ** 0.5,
                               (lattice.v[0] ** 2 + lattice.v[1] ** 2) ** 0.5, delta=0.8)
        plain_rows = [[cell.occupied for cell in row] for row in plain_state.board.rows]
        rows = [[cell.occupied for cell in row] for row in state.board.rows]
        self.assertEqual(rows, plain_rows)
        self.assertEqual([item.piece for item in state.queue.items],
                         [item.piece for item in plain_state.queue.items])
        self.assertEqual((state.hold.status, state.hold.piece),
                         (plain_state.hold.status, plain_state.hold.piece))
        self.assertEqual((state.active.piece, set(state.active.cells)),
                         (plain_state.active.piece, set(plain_state.active.cells)))
        self.assertEqual((state.ghost.piece, set(state.ghost.cells)),
                         (plain_state.ghost.piece, set(plain_state.ghost.cells)))

    def test_a_rotation_beyond_five_degrees_is_deskewed_and_read_like_the_plain_frame(self):
        plain = clean_scene()
        draw = ImageDraw.Draw(plain)
        for column in range(11):
            x = LEFT + column * CELL
            draw.line((x, TOP - 2 * CELL, x, BOTTOM), fill=(20, 20, 20), width=2)
        for row in range(23):
            y = BOTTOM - row * CELL
            draw.line((LEFT, y, RIGHT, y), fill=(20, 20, 20), width=2)
        plain_state, _ = read_clean(plain)
        rotated = plain.rotate(-6.5, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))
        state, info = read_clean(rotated)
        self.assertIsNotNone(state)
        self.assertEqual([[cell.occupied for cell in row] for row in state.board.rows],
                         [[cell.occupied for cell in row] for row in plain_state.board.rows])
        self.assertEqual([item.piece for item in state.queue.items],
                         [item.piece for item in plain_state.queue.items])
        self.assertEqual((state.hold.status, state.hold.piece),
                         (plain_state.hold.status, plain_state.hold.piece))
        self.assertEqual((state.active.piece, set(state.active.cells)),
                         (plain_state.active.piece, set(plain_state.active.cells)))
        self.assertEqual((state.ghost.piece, set(state.ghost.cells)),
                         (plain_state.ghost.piece, set(plain_state.ghost.cells)))

    def test_a_board_only_frame_padded_with_a_uniform_border_has_no_queue_panel(self):
        image = clean_scene().crop((185, 0, 455, 640))
        padded = Image.new("RGB", (image.size[0] + 240, image.size[1] + 20), (0, 0, 0))
        padded.paste(image, (120, 10))
        state, info = read_clean(padded)
        self.assertIsNotNone(state)
        self.assertTrue(info["board_only"])
        self.assertEqual(state.queue.visibility, "absent")
        self.assertEqual(state.hold.status, "empty")

    def test_degraded_envelope_conditions_read_the_same_state(self):
        from PIL import ImageFilter
        base = clean_scene()
        base_state, _ = read_clean(base)
        variants = {
            "rotate": base.rotate(8.5, resample=Image.BICUBIC, expand=False,
                                  fillcolor=(0, 0, 0)),
            "downscale": base.resize((int(base.width * 0.4), int(base.height * 0.4)),
                                     Image.LANCZOS),
            "blur": base.filter(ImageFilter.GaussianBlur(1.5)),
        }
        for name, image in variants.items():
            with self.subTest(condition=name):
                state, info = read_clean(image)
                self.assertIsNotNone(state)
                self.assertEqual([[cell.occupied for cell in row] for row in state.board.rows],
                                 [[cell.occupied for cell in row] for row in base_state.board.rows])
                self.assertEqual([item.piece for item in state.queue.items],
                                 [item.piece for item in base_state.queue.items])
                self.assertEqual((state.hold.status, state.hold.piece),
                                 (base_state.hold.status, base_state.hold.piece))
                self.assertEqual((state.active.piece, set(state.active.cells)),
                                 (base_state.active.piece, set(base_state.active.cells)))
                self.assertEqual((state.ghost.piece, set(state.ghost.cells)),
                                 (base_state.ghost.piece, set(base_state.ghost.cells)))

    def test_the_confidence_verdict_is_calibrated_and_refuses_an_unvalidated_fallback(self):
        from tetris_vision.clean_confidence import FEATURES, evaluate
        clean_features = {
            "pitch_px": 41.9, "rotation_abs_deg": 0.0, "rotation_peak_ratio": 0.0,
            "rotation_clamped": 0.0, "lattice_confidence": 1.0, "grid_support": 0.8591,
            "frame_support_min": 1.0, "opposing_edge_ratio": 1.0,
            "perspective_residual_median": 0.0, "perspective_residual_p90": 0.0,
            "rectilinearity": 0.9643, "blockiness": 0.7378, "board_sharpness": 3.028,
            "cell_margin_p10": 0.04, "mean_cell_margin": 0.0473,
            "occupied_texture_p10": 0.0, "color_separation": 0.0,
            "fill_separation": 1.0, "partial_fraction": 0.0,
            "offgrid_edge_fraction": 0.0001, "offgrid_edge_density": 0.0,
            "offgrid_run_max_cells": 0.0239, "offgrid_long_runs": 0.0,
            "crop_margin_cells": 0.7876, "right_room_cells": 3.6277, "queue_len": 5.0,
            "hold_present": 0.0, "board_only": 0.0, "active_present": 1.0,
            "ghost_present": 1.0, "ghost_without_active": 0.0, "queue_missing": 0.0,
            "left_panel_ink_fraction": 0.117, "right_panel_ink_fraction": 0.239,
            "right_panel_contrast": 135.0, "left_panel_contrast": 85.6667,
            "right_side_std": 80.0, "uniform_patch_fraction": 0.045,
        }
        self.assertEqual(set(clean_features), set(FEATURES))
        inside = evaluate(clean_features)
        self.assertTrue(inside["in_envelope"])
        self.assertEqual(inside["verdict"], "in_envelope")
        self.assertTrue(0.0 <= inside["confidence"] <= 1.0)
        low = dict(clean_features)
        low.update({"ghost_without_active": 1.0, "partial_fraction": 0.4,
                    "offgrid_edge_fraction": 0.5, "offgrid_edge_density": 0.05,
                    "offgrid_run_max_cells": 2.0, "offgrid_long_runs": 14.0,
                    "perspective_residual_p90": 0.3, "occupied_texture_p10": 5.0,
                    "mean_cell_margin": 0.0, "cell_margin_p10": 0.0,
                    "fill_separation": 0.0, "color_separation": 2.0,
                    "right_panel_contrast": 20.0, "left_panel_contrast": 20.0,
                    "left_panel_ink_fraction": 0.5, "right_panel_ink_fraction": 0.5,
                    "hold_present": 1.0, "uniform_patch_fraction": 1.0,
                    "pitch_px": 15.0, "right_room_cells": 0.0,
                    "crop_margin_cells": 0.0, "opposing_edge_ratio": 0.0,
                    "frame_support_min": 0.0})
        uncertain = evaluate(low)
        self.assertFalse(uncertain["in_envelope"])
        self.assertEqual(uncertain["verdict"], "uncertain")
        self.assertEqual(uncertain["reasons"], ["failure-probability-at-or-above-threshold"])
        gate_cases = {
            "rotation_peak_ratio": 50.0, "perspective_residual_median": 0.15,
            "active_present": 0.0, "queue_len": 3.0,
        }
        for name, value in gate_cases.items():
            gated = dict(clean_features)
            gated[name] = value
            result = evaluate(gated)
            self.assertEqual(result["verdict"], "refused", name)
            self.assertTrue(result["reasons"][0].startswith("envelope-gate:"), name)
        ghost_gated = dict(clean_features)
        ghost_gated.update({"ghost_present": 0.0, "uniform_patch_fraction": 0.2})
        self.assertIn("envelope-gate:ghost-missing", evaluate(ghost_gated)["reasons"])
        ghost_absent = dict(clean_features)
        ghost_absent.update({"ghost_present": 0.0, "uniform_patch_fraction": 0.05})
        self.assertNotIn("envelope-gate:ghost-missing", evaluate(ghost_absent)["reasons"])
        occlusion = dict(clean_features)
        occlusion.update({"offgrid_run_max_cells": 3.0, "offgrid_long_runs": 4.0})
        self.assertIn("envelope-gate:occlusion-boundary", evaluate(occlusion)["reasons"])
        clipped = dict(clean_features)
        clipped.update({"lattice_confidence": 0.8, "right_side_std": 30.0})
        self.assertIn("envelope-gate:clipped-edge", evaluate(clipped)["reasons"])
        downscale = dict(clean_features)
        downscale.update({"grid_support": 0.16, "frame_support_min": 1.0})
        self.assertIn("envelope-gate:downscale-grid-aliasing", evaluate(downscale)["reasons"])
        blurred = dict(clean_features)
        blurred.update({"grid_support": 0.05, "board_sharpness": 1.2})
        self.assertEqual(evaluate(blurred)["reasons"], ["envelope-gate:blur-support"])
        refused = evaluate(None, "no-clean-lattice")
        self.assertFalse(refused["in_envelope"])
        self.assertEqual(refused["verdict"], "refused")
        self.assertEqual(refused["reasons"], ["no-clean-lattice"])

    def test_small_frames_keep_row_alignment_and_fall_back_to_original_panel_scale(self):
        from pathlib import Path
        root = Path("data/real-clean-benchmark/robustness-r1")
        aligned = read_clean(Image.open(root / "r3_20260909_002245_s075.png"))[0]
        self.assertEqual(aligned.active.cells, ((3, 18), (4, 18), (5, 18), (5, 19)))
        self.assertEqual(aligned.ghost.cells, ((3, 3), (4, 3), (5, 3), (5, 4)))
        panel = read_clean(Image.open(root / "r3_20260919_000637_s050.png"))[0]
        self.assertEqual([icon.piece for icon in panel.queue.items], ["I", "Z", "O"])
        import json
        fixture = json.loads(Path("data/real-clean-benchmark/calibration-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "cal2_6_93ee52_jpeg")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/calibration-r2"))
                           / frame["image"])
        self.assertEqual([icon.piece for icon in read_clean(image)[0].queue.items],
                         ["I", "L", "Z", "T", "T"])

    def test_rotated_panel_stripes_do_not_shift_the_lattice_phase(self):
        page = (247, 213, 84)
        image = Image.new("RGB", (900, 760), page)
        draw = ImageDraw.Draw(image)
        left, bottom, cell = 250, 680, 24
        top = bottom - 20 * cell
        right = left + 10 * cell
        draw.rectangle((left, top, right, bottom), outline=(245, 245, 245), width=2)
        for column in range(1, 10):
            x = left + column * cell
            draw.line((x, top, x, bottom), fill=(50, 50, 50))
        for row in range(1, 20):
            y = bottom - row * cell
            draw.line((left, y, right, y), fill=(50, 50, 50))
        for column in range(10, 26):
            x = left + column * cell
            draw.line((x, top, x, bottom), fill=(50, 50, 50))
        for column in range(10):
            x0 = left + column * cell
            draw.rectangle((x0, bottom - cell, x0 + cell - 1, bottom - 1),
                           fill=COLORS["L" if column % 2 else "J"])
            x0 = left + column * cell
            draw.rectangle((x0, bottom - 2 * cell, x0 + cell - 1, bottom - cell - 1),
                           fill=COLORS["S"])
        rotated = image.rotate(7.0, resample=Image.BILINEAR, expand=False, fillcolor=page)
        state, info = read_clean(rotated)
        self.assertIsNotNone(state)
        occupied = [[cell_state.occupied for cell_state in row] for row in state.board.rows]
        self.assertEqual(occupied[0], [True] * 10, "the floor must align with the real board, not panel stripes")
        self.assertEqual(occupied[1], [True] * 10)
        self.assertFalse(any(occupied[row][column] for row in range(2, 20) for column in range(10)))

    def test_the_learned_read_stays_the_fallback_without_a_queue(self):
        image = Image.new("RGB", (160, 192), (10, 20, 30))
        parser = ImageParser.from_checkpoint(example.example_checkpoint())
        state = parser.parse_image(image)
        self.assertEqual(state.decision, "needs_review")
        self.assertEqual(state.model_id, parser.record["weights_sha256"])
        self.assertNotEqual(state.producer, "clean-structure")
        _, confidence = parser.parse_image_with_confidence(image)
        self.assertEqual(confidence["verdict"], "refused")
        self.assertEqual(confidence["reasons"], ["no-clean-lattice"])
        from tetris_vision.tool import read_image
        document = read_image(parser, image, threads=1)
        self.assertEqual(document["confidence"]["verdict"], "refused")
        self.assertFalse(document["confidence"]["in_envelope"])
        wide = clean_scene().crop((185, 0, 455, 640))
        padded = Image.new("RGB", (wide.size[0] + 700, wide.size[1]), (0, 0, 0))
        padded.paste(wide, (100, 0))
        state, confidence = parser.parse_image_with_confidence(padded)
        self.assertNotEqual(state.producer, "clean-structure")
        self.assertEqual(confidence["verdict"], "refused")
        self.assertEqual(confidence["reasons"], ["learned-read-uncalibrated"])



    def test_valid_mask_sampling_ignores_rotated_clipped_corner_fill(self):
        from tetris_vision.clean import _features
        array = np.zeros((120, 120, 3), dtype=np.float32)
        # A red/blue cell whose left half is outside the valid image (red border fill).
        array[40:60, 40:50] = (255, 0, 0)
        array[40:60, 50:60] = (0, 0, 255)
        valid = np.zeros((120, 120), dtype=bool)
        valid[40:60, 50:60] = True
        feature = _features(array, Lattice((50, 60), (20, 0), (0, -20)), 0, 0, valid_mask=valid)
        self.assertIsNotNone(feature)
        self.assertLess(feature["color"][0], 60.0)
        self.assertGreater(feature["color"][2], 200.0)

    def test_row_pitch_comb_recovers_pitch_when_side_frames_are_short(self):
        from tetris_vision.clean import _row_pitch
        image = Image.new("RGB", (420, 420), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        for k in range(0, 16):
            y = 380 - int(round(24.0 * k))
            draw.line((100, y, 340, y), fill=(200, 200, 200), width=2)
        draw.line((100, 220, 100, 380), fill=(240, 240, 240), width=2)
        draw.line((340, 220, 340, 380), fill=(240, 240, 240), width=2)
        pitch = _row_pitch(_rgb(image), 100, 340, 380, 22.0)
        self.assertLessEqual(abs(pitch - 24.0), 0.3)

    def test_row_pitch_comb_overrides_a_frame_run_that_disagrees_strongly(self):
        image = Image.new("RGB", (420, 580), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        # Interior horizontal grid lines sit at 22 px pitch, while the vertical side frames run
        # 420 px (21 px/row) and overstate their 20-row span slightly.
        for k in range(0, 20):
            y = 500 - 22 * k
            draw.line((100, y, 340, y), fill=(200, 200, 200), width=2)
        draw.line((100, 80, 100, 500), fill=(240, 240, 240), width=2)
        draw.line((340, 80, 340, 500), fill=(240, 240, 240), width=2)
        pitch = _row_pitch(_rgb(image), 100, 340, 500, 20.5)
        self.assertAlmostEqual(pitch, 22.0, delta=0.35)

    def test_row_pitch_keeps_two_agreeing_square_side_frames(self):
        image = Image.new("RGB", (420, 580), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        # Both side frames measure 22 px per row, matching the square column pitch; the
        # interior lines sit at 23 px, so a comb-only override would stretch the pitch.
        for k in range(0, 21):
            y = 500 - 23 * k
            draw.line((100, y, 340, y), fill=(200, 200, 200), width=2)
        draw.line((100, 60, 100, 500), fill=(240, 240, 240), width=2)
        draw.line((340, 60, 340, 500), fill=(240, 240, 240), width=2)
        pitch = _row_pitch(_rgb(image), 100, 340, 500, 22.0)
        self.assertAlmostEqual(pitch, 22.0, delta=0.1)

    def test_overlay_projection_recovers_a_missing_ghost(self):
        from tetris_vision.clean import _overlay_present, _skew_search, _detect_work_lattice
        image, draw = empty_board_scene()
        for cell in ((4, 20), (5, 20), (6, 20), (5, 21)):
            _block(draw, *cell, "T")
        for index in range(10):
            x = int(round(LEFT + (0.35 + index * 0.78) * CELL))
            draw.line((x, TOP + 2 * CELL, x, BOTTOM - 2 * CELL), fill=(230, 80, 220), width=3)
        array = _rgb(image)
        skew = _skew_search(array)["angle"]
        work, lattice, _, _, _ = _detect_work_lattice(array, skew)
        self.assertTrue(_overlay_present(work, lattice))
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual((state.active.status, state.active.piece), ("observed", "T"))
        self.assertEqual((state.ghost.status, state.ghost.piece), ("observed", "T"))
        self.assertEqual(set(state.ghost.cells), {(4, 0), (5, 0), (6, 0), (5, 1)})

    def test_a_wide_highlighted_queue_bar_yields_its_icon(self):
        image = Image.new("RGB", (640, 640), (250, 246, 228))
        draw = ImageDraw.Draw(image)
        draw.rectangle((495, 145, 635, 190), fill=(252, 215, 80))
        for x in (520, 531, 542, 553):
            draw.rectangle((x, 160, x + 6, 168), fill=(48, 171, 186))
        lattice = Lattice((LEFT, BOTTOM), (CELL, 0), (0, -CELL))
        queue, hold = _panel_read(_rgb(image), lattice)
        self.assertEqual(queue, ["I"])


    def test_blur_normalization_reads_the_blurred_queue_and_board(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/calibration-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "cal2_2_b11850_blur")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/calibration-r2"))
                           / frame["image"])
        state, info = read_clean(image)
        self.assertTrue(info.get("blur_normalized"))
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])

    def test_overlay_mask_removes_a_flat_occlusion_from_locked_cells(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/calibration-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "cal2_1_b5460e_occ")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/calibration-r2"))
                           / frame["image"])
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        occupied = [[cell_state.occupied for cell_state in row] for row in state.board.rows]
        for column, row in frame["occluded_cells"]:
            self.assertFalse(occupied[row][column])
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])

    def test_perspective_quad_rectification_keeps_active_and_ghost_cells(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/calibration-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "cal2_c_1_89671f_per")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/calibration-r2"))
                           / frame["image"])
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        self.assertEqual(state.active.piece, frame["active"]["piece"])
        self.assertEqual(set(state.active.cells), {tuple(cell) for cell in frame["active"]["cells"]})
        self.assertEqual(state.ghost.piece, frame["ghost"]["piece"])
        self.assertEqual(set(state.ghost.cells), {tuple(cell) for cell in frame["ghost"]["cells"]})

    def test_panel_mixed_solid_and_outlined_icons_with_header_text(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/calibration-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "cal2_0_935b03_occ")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/calibration-r2"))
                           / frame["image"])
        state, info = read_clean(image)
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])

    def test_regressions_from_existing_corpus_keep_panel_and_row_pitch_general(self):
        from unittest.mock import patch
        from PIL import ImageDraw
        import tetris_vision.clean as clean_module
        from tetris_vision.clean import _panel_read, _rgb, _detect_lattice_array
        from tetris_vision.state import Lattice
        # A real neutral-dark L preview is a full-size piece, not small header text.
        image = Image.new("RGB", (760, 640), (250, 246, 228))
        draw = ImageDraw.Draw(image)
        for cx, cy in ((520, 200), (520, 224), (520, 248), (544, 248)):
            draw.rectangle((cx, cy, cx + 23, cy + 23), fill=(43, 41, 41))
        draw.rectangle((520, 150, 527, 158), fill=(43, 41, 41))
        # A full-size preview in an aligned adjacent queue column is kept.
        for cx, cy in ((620, 200), (620, 224), (644, 200), (644, 224)):
            draw.rectangle((cx, cy, cx + 23, cy + 23), fill=(70, 90, 220))
        lattice = Lattice((200, 600), (24, 0), (0, -24))
        queue, hold = _panel_read(_rgb(image), lattice)
        self.assertEqual(hold, "empty")
        self.assertEqual(sorted(queue), ["L", "O"])
        # A contained highlight icon must not duplicate an already read preview.
        with patch.object(clean_module, "_highlight_icon",
                          return_value=[("O", (1.0, 544.0, 224.0))]):
            bar = Image.new("RGB", (760, 640), (250, 246, 228))
            bar_draw = ImageDraw.Draw(bar)
            for cx, cy in ((520, 200), (520, 224), (520, 248), (544, 248)):
                bar_draw.rectangle((cx, cy, cx + 23, cy + 23), fill=(43, 41, 41))
            bar_draw.rectangle((470, 180, 680, 196), fill=(252, 215, 80))
            self.assertEqual(_panel_read(_rgb(bar), lattice)[0], ["L"])
        # Blockiness below 1.40 does not enable the row-pitch comb on an intact frame;
        # at 1.40+ the comb remains available for compressed frames.
        seen = []
        original = clean_module._row_pitch
        def spy(*args, **kwargs):
            seen.append(kwargs.get("use_comb", False))
            return original(*args, **kwargs)
        with patch.object(clean_module, "_row_pitch", side_effect=spy):
            with patch.object(clean_module, "_compression_blockiness", return_value=1.32):
                _detect_lattice_array(_rgb(clean_scene()))
            with patch.object(clean_module, "_compression_blockiness", return_value=1.41):
                _detect_lattice_array(_rgb(clean_scene()))
        self.assertEqual(seen, [False, True])

    def test_perspective_rectification_does_not_warp_an_already_aligned_frame(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/independent-r2-expected.json").read_text())
        frame = next(item for item in fixture["frames"]
                     if item["sample_id"] == "20260910_165427")
        image = Image.open(Path(fixture.get("image_root", "data/real-clean-benchmark/independent-r2"))
                           / frame["image"])
        state, info = read_clean(image)
        self.assertIsNotNone(state)
        rows = ["".join("#" if cell.occupied else "." for cell in row)
                for row in state.board.rows]
        self.assertEqual(rows, frame["board_rows_bottom_first"])
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])
        self.assertEqual((state.hold.status, state.active.piece),
                         (frame["hold"], frame["active"]["piece"]))
        self.assertEqual(state.ghost.piece, frame["ghost"]["piece"])

    def test_small_adjacent_icons_and_dark_footer_bars_do_not_enter_the_queue(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/holdout-r1-expected.json").read_text())
        root = Path(fixture.get("image_root", "data/real-clean-benchmark/holdout-r1"))
        for sample_id in ("hold_s025_050722", "hold_blur30_202229"):
            frame = next(item for item in fixture["frames"] if item["sample_id"] == sample_id)
            state, info = read_clean(Image.open(root / frame["image"]))
            self.assertIsNotNone(state)
            self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"], sample_id)

    def test_ghost_hint_uses_in_board_ghost_pixels_and_visible_colored_active_evidence(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/holdout-r2-expected.json").read_text())
        root = Path(fixture.get("image_root", "data/real-clean-benchmark/holdout-r2"))
        for sample_id in ("h2_jpeg_1_04232601", "h2_rotate_1_81c2014f"):
            frame = next(item for item in fixture["frames"] if item["sample_id"] == sample_id)
            state, info = read_clean(Image.open(root / frame["image"]))
            self.assertIsNotNone(state)
            self.assertEqual(state.active.piece, frame["active"]["piece"], sample_id)
            self.assertEqual(sorted(list(cell) for cell in state.active.cells),
                             sorted(frame["active"]["cells"]), sample_id)
            self.assertEqual(state.ghost.piece, frame["ghost"]["piece"], sample_id)
            self.assertEqual([list(cell) for cell in state.ghost.cells], frame["ghost"]["cells"], sample_id)
        frame = next(item for item in fixture["frames"] if item["sample_id"] == "h2_jpeg_1_04232601")
        state, info = read_clean(Image.open(root / frame["image"]))
        self.assertEqual([list(cell) for cell in state.active.cells], frame["active"]["cells"])
        robust_fixture = json.loads(Path("data/real-clean-benchmark/robustness-r1-expected.json").read_text())
        robust_root = Path(robust_fixture.get("image_root", "data/real-clean-benchmark/robustness-r1"))
        frame = next(item for item in robust_fixture["frames"] if item["sample_id"] == "20260910_175003_rot1p5")
        state, info = read_clean(Image.open(robust_root / frame["image"]))
        self.assertEqual(state.active.piece, frame["active"]["piece"])
        self.assertEqual(sorted(list(cell) for cell in state.active.cells), sorted(frame["active"]["cells"]))
        self.assertEqual(state.ghost.piece, frame["ghost"]["piece"])
        self.assertEqual(sorted(list(cell) for cell in state.ghost.cells), sorted(frame["ghost"]["cells"]))

    def test_locked_piece_types_read_from_panel_palette_and_prior(self):
        # Panel shows Z (hold) and T, I, O, S (queue).  Locked J and L are absent from the
        # panel, so their types must come from the fitted palette prior, while S and T match
        # the panel colours directly.  Garbage stays G and occupied active cells stay untyped.
        image, draw = empty_board_scene()
        for column in range(10):
            _block(draw, column, 0, "L" if column % 2 else "J")
            _block(draw, column, 1, "S")
        _block(draw, 4, 2, "T")
        x0, y0, x1, y1 = _cell_box(8, 5)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(32, 32, 32))
        _piece(draw, 100, 180, "Z", ((0, 1), (1, 1), (1, 0), (2, 0)))
        shapes = {"T": ((0, 0), (1, 0), (2, 0), (1, 1)),
                  "I": ((0, 0), (1, 0), (2, 0), (3, 0)),
                  "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
                  "S": ((0, 0), (1, 0), (1, 1), (2, 1))}
        for index, piece in enumerate(("T", "I", "O", "S")):
            _piece(draw, 500, 130 + index * 100, piece, shapes[piece])
        state, info = read_clean(image)
        self.assertEqual(info["hold"], "Z")
        self.assertEqual(info["queue"], ["T", "I", "O", "S"])
        self.assertEqual("".join(cell.semantic or "?" for cell in state.board.rows[0]),
                         "JLJLJLJLJL")
        self.assertEqual("".join(cell.semantic or "?" for cell in state.board.rows[1]),
                         "SSSSSSSSSS")
        self.assertEqual(state.board.rows[2][4].semantic, "T")
        self.assertEqual(state.board.rows[5][8].semantic, "G")

    def test_a_colliding_piece_palette_is_not_guessed(self):
        # T and I previews share one colour.  Their board cells also share that colour, so
        # neither can be named safely; S keeps its unique colour and garbage stays G.
        image, draw = empty_board_scene()
        draw.rectangle((LEFT, BOTTOM - CELL, LEFT + 10 * CELL - 1, BOTTOM - 1),
                       fill=(210, 60, 60))
        _block(draw, 4, 2, "S")
        x0, y0, x1, y1 = _cell_box(8, 5)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(32, 32, 32))
        shapes = {"T": ((0, 0), (1, 0), (2, 0), (1, 1)),
                  "I": ((0, 0), (1, 0), (2, 0), (3, 0)),
                  "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
                  "S": ((0, 0), (1, 0), (1, 1), (2, 1))}
        colors = {"T": (210, 60, 60), "I": (210, 60, 60),
                  "O": (230, 190, 40), "S": (90, 210, 70)}
        for index, piece in enumerate(("T", "I", "O", "S")):
            for c, r in shapes[piece]:
                x = 500 + c * CELL
                y = 130 + index * 100 + (max(rr for _, rr in shapes[piece]) - r) * CELL
                draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=colors[piece])
        state, info = read_clean(image)
        self.assertEqual(info["queue"], ["T", "I", "O", "S"])
        for cell in state.board.rows[0]:
            self.assertTrue(cell.occupied)
            self.assertIsNone(cell.semantic)
        self.assertEqual(state.board.rows[2][4].semantic, "S")
        self.assertEqual(state.board.rows[5][8].semantic, "G")

    def test_real_agent_labelled_piece_type_frames(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("data/real-clean-benchmark/piece-types-r1-expected.json").read_text())
        root = Path(fixture.get("image_root", "data/real-clean-benchmark/piece-types-r1"))
        for sample_id in ("t015_L", "t025_R", "t300_L", "20260910_203154"):
            frame = next(item for item in fixture["frames"] if item["sample_id"] == sample_id)
            state, info = read_clean(Image.open(root / frame["image"]))
            rows = ["".join(cell.semantic or "." for cell in row)
                    for row in state.board.rows]
            self.assertEqual(rows, frame["typed_rows_bottom_first"], sample_id)

    def test_video_match_side_crops_read_full_state(self):
        self._check_video_match_fixture("video-match-r1")

    def test_video_match_r2_side_crops_read_full_state(self):
        self._check_video_match_fixture("video-match-r2")

    def test_video_match_r3_side_crops_read_full_state(self):
        self._check_video_match_fixture("video-match-r3")

    def _check_video_match_fixture(self, name):
        import json
        from pathlib import Path
        fixture = json.loads(Path(f"data/real-clean-benchmark/{name}-expected.json").read_text())
        root = Path(fixture.get("image_root", f"data/real-clean-benchmark/{name}"))
        for frame in fixture["frames"]:
            sample_id = frame["sample_id"]
            state, info = read_clean(Image.open(root / frame["image"]))
            self.assertIsNotNone(state, sample_id)
            rows = ["".join("#" if cell.occupied else "." for cell in row)
                    for row in state.board.rows]
            expected_rows = [row.replace("G", "#")
                             for row in frame["board_rows_bottom_first"]]
            self.assertEqual(rows, expected_rows, sample_id)
            self.assertEqual([icon.piece for icon in state.queue.items],
                             frame["queue"], sample_id)
            hold = "empty" if state.hold.status == "empty" else state.hold.piece
            self.assertEqual(hold, frame["hold"], sample_id)
            self.assertEqual(state.active.piece, frame["active"]["piece"], sample_id)
            self.assertEqual(sorted(list(cell) for cell in state.active.cells),
                             sorted(frame["active"]["cells"]), sample_id)
            self.assertEqual(state.ghost.piece, frame["ghost"]["piece"], sample_id)
            self.assertEqual(sorted(list(cell) for cell in state.ghost.cells),
                             sorted(frame["ghost"]["cells"]), sample_id)

    def test_bottom_frame_ringing_chain_climbs_to_the_inner_floor(self):
        image = Image.new("RGB", (500, 320), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        for y in (180, 204, 220):
            draw.line((100, y, 400, y), fill=(230, 120, 60), width=3)
        _, horizontal = _edge_support(_rgb(image))
        floor = _inner_floor(horizontal, 100, 400, 220, 48.0, 320)
        self.assertLessEqual(abs(floor - 180), 1.5,
                             "compression ring lines above the frame stay out of the floor")

    def test_pale_bright_ghost_is_accepted_but_flat_empty_cream_is_not(self):
        pale = _features(center=217.7, fill=1.0, strong=1.0, neutral=0.0,
                         colored=0.021, edge_bright=0.9, center_std=0.0)
        self.assertTrue(_is_bright_ghost(pale))
        self.assertFalse(_is_bright_ghost(_features(center=230.0, fill=1.0, strong=1.0,
                                                    neutral=0.0, colored=0.0,
                                                    edge_bright=0.9, center_std=0.0)))
        self.assertFalse(_is_bright_ghost(_features(center=241.0, fill=1.0, strong=1.0,
                                                    neutral=0.0, colored=0.021,
                                                    edge_bright=0.9, center_std=0.0)))

    def test_hollow_gray_combo_glyph_is_not_garbage_but_textured_garbage_is(self):
        glyph = _features(center=64.87, fill=0.53, strong=0.39, neutral=0.50,
                          grayish=0.52, center_std=59.47, top_fill=0.57,
                          color=np.array([65.4, 63.1, 66.1], dtype=np.float32))
        self.assertEqual(_classify(glyph), "empty")
        textured = _features(center=80.6, fill=0.90, strong=0.77, neutral=0.89,
                             grayish=0.90, center_std=48.12, top_fill=0.83,
                             color=np.array([80.0, 80.0, 80.0], dtype=np.float32))
        self.assertEqual(_classify(textured), "garbage")
        noisy = _features(center=89.12, fill=0.54, strong=0.52, neutral=0.42,
                          grayish=0.54, center_std=92.07, edge_bright=0.11, top_fill=0.53,
                          color=np.array([80.0, 80.0, 80.0], dtype=np.float32))
        self.assertEqual(_classify(noisy), "garbage")

    def test_dim_gray_hold_piece_below_the_old_neutral_floor_is_read(self):
        image = Image.new("RGB", (640, 640), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        for x, y in ((60, 160), (60, 184), (60, 208), (84, 208)):
            draw.rectangle((x, y, x + 23, y + 23), fill=(38, 38, 38))
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (CELL, 0), (0, -CELL)))
        self.assertEqual(hold, "L")
        self.assertEqual(queue, [])

    def test_neutral_gray_horizontal_bar_stays_a_gray_held_i(self):
        # TETR.IO can render a cooldown-held I as the same neutral gray four-cell bar as
        # an empty-hold placeholder, so the clean read keeps reading the silhouette as I; the
        # fixture labels split on this ambiguity and no parser rule can separate the pixels.
        image = Image.new("RGB", (640, 640), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        for g in range(4):
            x = 60 + 24 * g
            draw.rectangle((x, 160, x + 23, 183), fill=(41, 41, 41))
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (CELL, 0), (0, -CELL)))
        self.assertEqual((queue, hold), ([], "I"))

    def test_left_ui_bar_below_the_hold_band_is_not_a_held_piece(self):
        image = Image.new("RGB", (640, 640), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        for g in range(4):
            x = 60 + 24 * g
            draw.rectangle((x, 540, x + 23, 563), fill=tuple(int(v) for v in COLORS["I"]))
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (CELL, 0), (0, -CELL)))
        self.assertEqual(hold, "empty")
        self.assertEqual(queue, [])

    def test_short_cell_i_split_from_a_header_word_is_not_an_i_preview(self):
        image = Image.new("RGB", (300, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        # A 1.84 x 0.63 pitch tinted header bar splits into four cells that are 0.73 as
        # wide as they are tall.  Dark glyph strokes (a "NEXT" word) cut holes into the
        # cell centres, so the bar is a header, not an I preview.
        draw.rectangle((40, 100, 83, 114), fill=(220, 140, 120))
        for g in range(4):
            x0 = 40 + g * 11
            draw.rectangle((x0 + 3, 102, x0 + 7, 112), fill=(20, 20, 20))
        self.assertIsNone(_panel_piece(_rgb(image), [40, 100, 84, 115], 24.0))
        # A blurred, dim I preview has non-square cells but solid cell centres.
        blurred = Image.new("RGB", (300, 240), (0, 0, 0))
        ImageDraw.Draw(blurred).rectangle((40, 100, 119, 127), fill=COLORS["I"])
        self.assertEqual(_panel_piece(_rgb(blurred), [40, 100, 120, 128], 58.3), "I")
        # Real I previews keep near-square cells.
        preview = Image.new("RGB", (300, 240), (0, 0, 0))
        ImageDraw.Draw(preview).rectangle((40, 100, 135, 124), fill=COLORS["I"])
        self.assertEqual(_panel_piece(_rgb(preview), [40, 100, 136, 125], 24.0), "I")

    def test_long_preview_limit_reads_i_preview_and_rejects_neutral_header_bar(self):
        image = Image.new("RGB", (300, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 100, 148, 124), fill=COLORS["I"])
        self.assertEqual(_panel_piece(_rgb(image), [40, 100, 149, 125], 24.0), "I")
        bar = Image.new("RGB", (300, 240), (0, 0, 0))
        ImageDraw.Draw(bar).rectangle((40, 100, 150, 124), fill=(130, 130, 130))
        self.assertIsNone(_panel_piece(_rgb(bar), [40, 100, 151, 125], 24.0),
                          "a neutral header bar as long as a preview is not an I piece")
        slanted = Image.new("RGB", (300, 240), (0, 0, 0))
        ImageDraw.Draw(slanted).rectangle((40, 104, 146, 135), fill=COLORS["I"])
        self.assertIsNone(_panel_piece(_rgb(slanted), [40, 100, 147, 140], 38.3),
                          "a trimmed strip with short cells is a UI glyph, not an I piece")

    def test_queue_on_the_left_and_single_hold_on_the_right_are_assigned_by_side(self):
        image = Image.new("RGB", (800, 640), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        _piece(draw, 40, 160, "T", ((0, 0), (1, 0), (2, 0), (1, 1)))
        _piece(draw, 48, 280, "I", ((0, 0), (1, 0), (2, 0), (3, 0)))
        _piece(draw, 700, 160, "Z", ((0, 1), (1, 1), (1, 0), (2, 0)))
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (24, 0), (0, -24)))
        self.assertEqual(hold, "Z")
        self.assertEqual(queue, ["T", "I"])

    def test_dark_panel_outlined_cells_assemble_into_hold_and_queue(self):
        image = Image.new("RGB", (800, 640), (18, 18, 22))
        draw = ImageDraw.Draw(image)

        def small_cell(x, y, piece):
            draw.rectangle((x, y, x + 7, y + 7), fill=COLORS[piece])

        for x, y in ((60, 170), (70, 170), (60, 180), (70, 180)):
            small_cell(x, y, "O")
        for x, y in ((520, 160), (530, 160), (540, 160), (530, 170)):
            small_cell(x, y, "T")
        for x in (520, 530, 540, 550):
            small_cell(x, 280, "I")
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (24, 0), (0, -24)))
        self.assertEqual(hold, "O")
        self.assertEqual(queue, ["T", "I"])

    def test_a_detached_queue_icon_is_trimmed_from_the_queue_column(self):
        image = Image.new("RGB", (800, 640), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        shapes = {"T": ((0, 0), (1, 0), (2, 0), (1, 1)),
                  "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
                  "I": ((0, 0), (1, 0), (2, 0), (3, 0)),
                  "S": ((0, 0), (1, 0), (1, 1), (2, 1))}
        _piece(draw, 520, 140, "O", shapes["O"])
        for top, piece in ((280, "T"), (340, "I"), (400, "O"), (460, "S")):
            _piece(draw, 520, top, piece, shapes[piece])
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (24, 0), (0, -24)))
        self.assertEqual(queue, ["T", "I", "O", "S"])
        self.assertEqual(hold, "empty")

    def test_tall_queue_strip_below_the_board_bottom_is_read_fully(self):
        image = Image.new("RGB", (800, 760), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        shapes = {"I": ((0, 0), (1, 0), (2, 0), (3, 0)),
                  "O": ((0, 0), (1, 0), (0, 1), (1, 1))}
        pieces = ["I", "O", "I", "O", "I", "O", "I", "O"]
        for index, piece in enumerate(pieces):
            _piece(draw, 520, 200 + index * 56, piece, shapes[piece])
        queue, hold = _panel_read(_rgb(image), Lattice((200, 500), (24, 0), (0, -24)))
        self.assertEqual(queue, pieces)
        self.assertEqual(hold, "empty")

    def test_neutral_outlined_preview_cells_on_a_dark_panel_assemble(self):
        image = Image.new("RGB", (800, 640), (18, 18, 22))
        draw = ImageDraw.Draw(image)
        gray = (159, 169, 184)
        for x, y in ((520, 160), (528, 160), (536, 160), (528, 168)):
            draw.rectangle((x, y, x + 5, y + 5), fill=gray)
        queue, hold = _panel_read(_rgb(image), Lattice((200, 600), (24, 0), (0, -24)))
        self.assertEqual(queue, ["T"])
        self.assertEqual(hold, "empty")

    def test_ringing_floor_pale_ghost_and_garbage_frames_stay_exact(self):
        import json
        from pathlib import Path
        holdout_r1 = json.loads(Path("data/real-clean-benchmark/holdout-r1-expected.json").read_text())
        root = Path(holdout_r1.get("image_root", "data/real-clean-benchmark/holdout-r1"))
        frame = next(item for item in holdout_r1["frames"] if item["sample_id"] == "hold_rot_173951")
        state, _ = read_clean(Image.open(root / frame["image"]))
        self.assertEqual(state.ghost.piece, "T")
        self.assertEqual(sorted(list(cell) for cell in state.ghost.cells),
                         sorted(frame["ghost"]["cells"]))
        frame = next(item for item in holdout_r1["frames"] if item["sample_id"] == "hold_per_050612")
        state, _ = read_clean(Image.open(root / frame["image"]))
        rows = ["".join("#" if cell.occupied else "." for cell in row)
                for row in state.board.rows]
        self.assertEqual(rows, [row.replace("G", "#") for row in frame["board_rows_bottom_first"]])
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", frame["hold"]))
        frame = next(item for item in holdout_r1["frames"] if item["sample_id"] == "hold_rot_050646")
        state, _ = read_clean(Image.open(root / frame["image"]))
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", frame["hold"]))
        frame = next(item for item in holdout_r1["frames"] if item["sample_id"] == "hold_blur40_050612")
        state, info = read_clean(Image.open(root / frame["image"]))
        # A short queue-panel rectangle must not win the lattice over the full-height board.
        self.assertGreater(abs(info["lattice"].u[0]), 30.0)
        self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"])
        self.assertEqual((state.hold.status, state.hold.piece), ("observed", frame["hold"]))
        holdout_r2 = json.loads(Path("data/real-clean-benchmark/holdout-r2-expected.json").read_text())
        root2 = Path(holdout_r2.get("image_root", "data/real-clean-benchmark/holdout-r2"))
        for sample_id in ("h2_jpeg_2_09215858", "h2_jpeg_3_10172708", "h2_downscale_1_4d8bb385",
                          "h2_perspective_2_26223710"):
            frame = next(item for item in holdout_r2["frames"] if item["sample_id"] == sample_id)
            state, _ = read_clean(Image.open(root2 / frame["image"]))
            self.assertIsNotNone(state, sample_id)
            self.assertEqual([icon.piece for icon in state.queue.items],
                             frame["queue"], sample_id)
            hold_expected = "empty" if frame["hold"] == "empty" else frame["hold"]
            hold_read = "empty" if state.hold.status == "empty" else state.hold.piece
            self.assertEqual(hold_read, hold_expected, sample_id)


class EventR2CleanReadTests(unittest.TestCase):
    def test_dark_flat_garbage_and_dark_scenery_are_separated(self):
        from tetris_vision.clean import _classify, _is_colored
        garbage = _features(center=30.0, fill=0.95, center_std=6.0, strong=0.04,
                            colored=0.10, neutral=0.10, top_fill=0.90)
        self.assertEqual(_classify(garbage), "garbage")
        scenery = _features(center=35.0, fill=0.90, center_std=5.0, strong=0.10,
                            colored=0.90, color=np.array([160.0, 70.0, 190.0]))
        self.assertFalse(_is_colored(scenery))

    def test_frosted_mino_colour_still_matches_panel_type(self):
        from tetris_vision.clean import _frost_distance, _piece_type_from_color
        base = np.array([160.0, 60.0, 220.0])
        frosted = base * 0.75 + 255.0 * 0.25
        prototypes = [("T", base), ("Z", np.array([210.0, 60.0, 60.0]))]
        self.assertGreater(_frost_distance(base, frosted), 0.0)
        self.assertEqual(_piece_type_from_color(frosted, prototypes, limit=36, margin=8), "T")

    def _check_event_fixture(self, name):
        import json
        from pathlib import Path
        fixture = json.loads(Path(f"data/real-clean-benchmark/{name}-expected.json").read_text())
        for frame in fixture["frames"]:
            state, info = read_clean(Image.open(frame["image"]))
            occupied = ["".join("." if ch == "." else "#" for ch in row)
                        for row in frame["board_rows_bottom_first"]]
            board = ["".join("?" if cell.occupied is None else ("." if not cell.occupied else "#")
                             for cell in row) for row in state.board.rows]
            self.assertEqual(board, occupied, frame["sample_id"])
            if name == "diagram-r1":
                # A solver card has no panel palette: occupied coloured cells stay unknown
                # (never empty or guessed) and gray garbage is still named G.
                for r, row in enumerate(state.board.rows):
                    for c, cell in enumerate(row):
                        truth = frame["typed_rows_bottom_first"][r][c]
                        if truth == "G":
                            self.assertEqual(cell.semantic, "G", (r, c))
                        elif truth != ".":
                            self.assertTrue(cell.occupied, (r, c))
                            self.assertIsNone(cell.semantic, (r, c))
            else:
                rows = ["".join("?" if cell.occupied is None else
                                ("." if not cell.occupied else (cell.semantic or "U"))
                                for cell in row) for row in state.board.rows]
                self.assertEqual(rows, frame["typed_rows_bottom_first"], frame["sample_id"])
            self.assertEqual([icon.piece for icon in state.queue.items], frame["queue"],
                             frame["sample_id"])
            hold_expected = frame["hold"]
            if hold_expected == "empty":
                self.assertEqual(state.hold.status, "empty", frame["sample_id"])
            else:
                self.assertEqual((state.hold.status, state.hold.piece),
                                 ("observed", hold_expected), frame["sample_id"])
            for key in ("active", "ghost"):
                expected = frame[key]
                actual = getattr(state, key)
                if expected["piece"] is None:
                    self.assertIsNone(actual.piece, (frame["sample_id"], key))
                else:
                    self.assertEqual(actual.piece, expected["piece"], (frame["sample_id"], key))
                    self.assertEqual(sorted(tuple(cell) for cell in actual.cells),
                                     sorted(tuple(cell) for cell in expected["cells"]),
                                     (frame["sample_id"], key))

    def test_event_r2_agent_read_screenshots_match_all_fields(self):
        self._check_event_fixture("event-r2")

    def test_solver_card_frameless_diagram_reads_board_without_panels(self):
        self._check_event_fixture("diagram-r1")


class Exp239CleanReadTests(unittest.TestCase):
    def test_flat_dark_ui_bar_is_rejected_but_flat_bright_previews_are_kept(self):
        from tetris_vision.clean import _panel_piece
        pitch = 24.0

        def canvas(width, height, color):
            array = np.full((height + 8, width + 8, 3), (10, 10, 10), dtype=np.float32)
            array[4:4 + height, 4:4 + width] = color
            return array

        dark_bar = canvas(96, 24, (50, 100, 131))
        self.assertIsNone(_panel_piece(dark_bar, [4, 4, 100, 28], pitch))
        bright_i = canvas(96, 24, (15, 155, 215))
        self.assertEqual(_panel_piece(bright_i, [4, 4, 100, 28], pitch), "I")
        bright_o = canvas(48, 48, (255, 224, 32))
        self.assertEqual(_panel_piece(bright_o, [4, 4, 52, 52], pitch), "O")

    def test_dim_colour_ghost_has_a_lower_brightness_bound(self):
        reference = {"center": 100.0, "color": np.array([120.0, 60.0, 20.0])}
        base = dict(fill=1.0, strong=1.0, colored=0.95, neutral=0.0, grayish=0.0,
                    center_std=1.0, edge_bright=0.20, color=np.array([60.0, 30.0, 10.0]))
        too_dark = _features(center=35.0, **base)
        ghost = _features(center=60.0, **base)
        too_bright = _features(center=90.0, **base)
        self.assertFalse(_is_dim_colour_ghost(too_dark, reference))
        self.assertTrue(_is_dim_colour_ghost(ghost, reference))
        self.assertFalse(_is_dim_colour_ghost(too_bright, reference))

    def test_pale_solid_mino_needs_a_soft_edge(self):
        from tetris_vision.clean import _is_colored
        pale = _features(fill=0.92, colored=0.50, strong=0.80, center=140.0,
                         neutral=0.0, grayish=0.0, edge_bright=0.30)
        self.assertTrue(_is_colored(pale))
        self.assertFalse(_is_colored(dict(pale, edge_bright=0.50)))

    def test_textured_cell_needs_a_clean_neighbour_to_be_repaired(self):
        textured = _features(fill=0.90, colored=0.74, strong=0.67, center=106.0,
                             center_std=37.0, color=np.array([18.0, 132.0, 189.0]))
        neighbour = _features(fill=1.0, colored=0.77, strong=0.73, center=108.0,
                              center_std=20.0, color=np.array([30.0, 122.0, 174.0]))
        kinds = {(2, 2): "empty", (3, 2): "colored"}
        features = {(2, 2): textured, (3, 2): neighbour}
        _repair_overlay_cells(kinds, features)
        self.assertEqual(kinds[(2, 2)], "empty")
        soft = _features(fill=0.95, colored=0.80, strong=0.75, center=130.0,
                         center_std=20.5, color=np.array([245.0, 68.0, 76.0]))
        soft_neighbour = _features(fill=0.95, colored=0.82, strong=0.75, center=130.0,
                                   center_std=20.8, color=np.array([245.0, 69.0, 76.0]))
        kinds = {(5, 19): "colored", (6, 19): "colored"}
        features = {(5, 19): soft, (6, 19): soft_neighbour}
        _repair_overlay_cells(kinds, features)
        self.assertEqual(kinds[(5, 19)], "colored")


if __name__ == "__main__":
    unittest.main()
