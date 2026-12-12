"""A state becomes a picture: the reverse of a read, for a person, and nothing more."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from tetris_vision import api
from tetris_vision.cli import main
from tetris_vision.draw import draw, state_of
from tetris_vision.state import Board, Cell, FallingPiece, Icon, Queue, VisionState


def board_state():
    rows = [[Cell(False) for _ in range(10)] for _ in range(20)]
    rows[0][0] = Cell(True, "T")
    rows[0][1] = Cell(True, None)          # occupied, type unnamed
    rows[0][2] = Cell(None)                # occupancy unknown
    rows[0][3] = Cell(None, visibility="hidden")
    layers = (FallingPiece("unknown"), FallingPiece("unknown"))
    return VisionState(Board(tuple(tuple(row) for row in rows), None), *layers,
                       Queue((Icon("observed", "S"),), "visible", True, True),
                       Icon("empty"), "needs_review")


def document(state=None):
    state = state or board_state()
    return {"tool": "tetris-state-vision", "schema_version": "1.4",
            "decision": state.decision, "state": state.to_dict()}


class DrawContractTests(unittest.TestCase):
    def test_a_document_and_its_state_draw_the_same_picture(self):
        state = board_state()
        from_document = draw(document(state), cell=20)
        from_state = draw(state.to_dict(), cell=20)
        self.assertEqual(from_document.tobytes(), from_state.tobytes())
        self.assertEqual(from_document.mode, "RGB")
        self.assertGreater(from_document.width, 10*20)
        self.assertGreater(from_document.height, 20*20)

    def test_the_picture_is_deterministic(self):
        self.assertEqual(draw(document()).tobytes(), draw(document()).tobytes())

    def test_a_refused_slot_does_not_look_like_an_empty_one(self):
        cell = 20
        image = draw(board_state(), cell=cell)
        board_bottom = 16 + 26 + 20*cell          # PAD + HEADER + 20 rows

        def pixel(column, dx, dy):
            return image.getpixel((16 + column*cell + dx, board_bottom - cell + dy))

        empty = pixel(7, 10, 10)
        untyped = pixel(1, 15, 15)
        unknown = pixel(2, 10, 10)
        hidden = pixel(3, 4, 4)
        self.assertEqual(len({empty, untyped, unknown, hidden}), 4)

    def test_a_path_writes_a_png_and_the_api_returns_the_same_image(self):
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)/"nested"/"board.png"
            written = api.draw(document(), cell=16, path=target)
            with Image.open(target) as opened:
                self.assertEqual(opened.format, "PNG")
                self.assertEqual(opened.size, written.size)

    def test_a_batch_document_is_refused_and_not_guessed(self):
        with self.assertRaises(ValueError):
            state_of({"mode": "batch", "records": []})

    def test_the_command_line_draws_one_document(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch)/"read.json"
            source.write_text(json.dumps(document()), encoding="utf-8")
            target = Path(scratch)/"board.png"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(["draw", "--input", str(source), "--out", str(target), "--cell", "16"])
            self.assertEqual(code, 0)
            self.assertTrue(target.is_file())
            self.assertEqual(json.loads(output.getvalue())["cell"], 16)

    def test_an_unusable_input_is_the_documented_bad_request(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch)/"read.json"
            source.write_text(json.dumps(document()), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(main(["draw", "--input", str(Path(scratch)/"absent.json"),
                                       "--out", str(Path(scratch)/"x.png")]), 2)
                self.assertEqual(main(["draw", "--input", str(source),
                                       "--out", str(Path(scratch)/"x.png"), "--cell", "3"]), 2)
            self.assertIn("input-invalid", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
