"""The wheel check picks the picture it reviews and compares the demo board with the drawn one."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_artifact


def record(name, *abstentions):
    return {"input": f"{name}/image.png",
            "review": {"unresolved": [{"abstention": item} for item in abstentions]}}


class ReviewPictureTests(unittest.TestCase):
    def test_a_read_that_leaves_nothing_open_is_passed_over(self):
        records = [record("whole"), {"input": "broken/image.png", "exit": 5},
                   record("active", "active_unknown", "untyped_occupied_cells"),
                   record("types", "untyped_occupied_cells"), record("hold", "hold_status")]
        self.assertEqual(verify_artifact.picture_with_work(records), Path("types/image.png"))

    def test_no_picture_is_returned_when_every_read_is_whole(self):
        self.assertIsNone(verify_artifact.picture_with_work([record("whole")]))


class BoardErrorTests(unittest.TestCase):
    def test_an_unsettled_cell_counts_as_an_error(self):
        def state(*cells):
            return {"board": {"rows": [[{"occupied": cell} for cell in cells]]}}
        self.assertEqual(verify_artifact.board_errors(state(True, False), state(True, False)), 0)
        self.assertEqual(verify_artifact.board_errors(state(True, None), state(True, False)), 1)
        self.assertEqual(verify_artifact.board_errors(state(False, True), state(True, False)), 2)


if __name__ == "__main__":
    unittest.main()
