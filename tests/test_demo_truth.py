"""The generated demo pictures against their own truth: a guard for layouts no screenshot shows (V-518)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

from tetris_vision.dataset import generate
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import read_image

CHECKPOINT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
# Exact of 15, as measured when EXP-257 registered them.  Occluded and cropped pictures hide fields.
LEAST = {"board": 9, "queue": 10, "hold": 8, "active": 9}


def facts(state):
    """The fields compared, in one form for the truth and the read."""
    return {"board": [[cell["occupied"] for cell in line] for line in state["board"]["rows"]]
            if state["board"] else None,
            "queue": [item["piece"] for item in state["queue"]["items"]],
            "hold": state["hold"]["piece"],
            "active": (state["active"]["piece"], sorted(map(tuple, state["active"]["cells"])))}


class DemoTruthTests(unittest.TestCase):
    def test_the_demo_pictures_read_as_well_as_registered(self):
        parser, exact, queues = ImageParser.from_checkpoint(CHECKPOINT), dict.fromkeys(LEAST, 0), {}
        with tempfile.TemporaryDirectory() as scratch:
            generate(Path(scratch) / "demo", count=3, seed=20261202, profile="diverse")
            folders = sorted(path.parent for path in (Path(scratch) / "demo").glob("*/image.png"))
            self.assertEqual(len(folders), 15)
            for folder in folders:
                truth = json.loads((folder / "state.json").read_text(encoding="utf-8"))
                truth = facts(truth.get("state", truth))
                with Image.open(folder / "image.png") as image:
                    read = facts(read_image(parser, image.convert("RGB"))["state"])
                queues[folder.name] = "".join(piece or "?" for piece in read["queue"])
                for name in LEAST:
                    if name == "board":  # a cell the picture hides is not compared
                        same = read[name] is not None and all(
                            seen == cell for line, other in zip(truth[name], read[name])
                            for cell, seen in zip(line, other) if cell is not None)
                    else:
                        same = truth[name] == read[name]
                    exact[name] += same
        for name, least in LEAST.items():
            self.assertGreaterEqual(exact[name], least, (name, exact, queues))
        # A queue on two lines, and one in a single long line.
        self.assertEqual(queues["state-20261204-dense-diverse-clean"], "TSLJ")
        self.assertEqual(queues["state-20261202-empty-diverse-no_grid"], "ZILTJOO")


if __name__ == "__main__":
    unittest.main()
