"""The structural clean read: lattice, cells, garbage, active, ghost, queue and hold."""
import unittest

from PIL import Image, ImageDraw

from tetris_vision.clean import read_clean, piece_from_cells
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


class CleanReadTests(unittest.TestCase):
    def test_pieces_match_their_footprints(self):
        self.assertEqual(piece_from_cells({(0, 0), (1, 0), (2, 0), (1, 1)}), "T")
        self.assertIsNone(piece_from_cells({(0, 0), (1, 0), (2, 0), (3, 1)}))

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

    def test_the_learned_read_stays_the_fallback_without_a_queue(self):
        image = Image.new("RGB", (160, 192), (10, 20, 30))
        parser = ImageParser.from_checkpoint(example.example_checkpoint())
        state = parser.parse_image(image)
        self.assertEqual(state.decision, "needs_review")
        self.assertEqual(state.model_id, parser.record["weights_sha256"])
        self.assertNotEqual(state.producer, "clean-structure")


if __name__ == "__main__":
    unittest.main()
