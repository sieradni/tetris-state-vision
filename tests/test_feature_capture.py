"""V-366: the captured per-cell features must be the cells the head scored.

EXP-139 sliced the head's input as `(ROWS, -1)[:, :COLUMNS]`, which takes a `13`-wide stride across a
`10`-wide board and shuffles every cell. Every feature-based arm of EXP-139, EXP-140 and EXP-141 was
fitted on that scrambled view until the capture was checked against the shipped head's own logits. These
tests hold the identity the check demands: `features @ w + b` is the head's logit, cell for cell.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from exp135_head_at_frame import ARCHETYPE_ORDER
from exp139_surface_distillation import COLUMNS, ROWS, Features


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.read = ImageParser.from_checkpoint(ROOT / "src/tetris_vision/example-checkpoint")
        cls.capture = Features(cls.read.model)

    @classmethod
    def tearDownClass(cls):
        cls.capture.close()

    def board(self, client_index, seed):
        client = REAL_MATCH_CLIENTS_V4[client_index]
        world = simulate(seed, ARCHETYPE_ORDER[client_index % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        return render_case_v4(world, client, seed ^ 0x5EED)

    def test_the_capture_reproduces_the_heads_own_logits(self):
        weight = self.read.model.occupancy.weight.detach().numpy()[0]
        bias = float(self.read.model.occupancy.bias.detach().numpy()[0])
        for client_index, seed in ((3, 700000), (4, 701001)):
            drawn = self.board(client_index, seed)
            cells, features = self.capture.read(self.read, drawn.image, None)
            self.assertEqual(features.shape, (ROWS, COLUMNS, weight.shape[0]))
            offline = features @ weight+bias
            self.assertLess(float(np.max(np.abs(offline-cells["logits"].numpy()))), 1e-4)

    def test_the_scrambled_slice_would_not_reproduce_them(self):
        weight = self.read.model.occupancy.weight.detach().numpy()[0]
        bias = float(self.read.model.occupancy.bias.detach().numpy()[0])
        drawn = self.board(3, 700000)
        self.capture.captured.clear()
        cells, features = self.capture.read(self.read, drawn.image, None)
        flat = self.capture.captured[-1].numpy()[0]
        scrambled = flat.reshape(ROWS, -1, weight.shape[0])[:, :COLUMNS, :]
        self.assertGreater(float(np.max(np.abs(scrambled @ weight+bias-cells["logits"].numpy()))), 1.0)
        self.assertLess(float(np.max(np.abs(features @ weight+bias-cells["logits"].numpy()))), 1e-4)


if __name__ == "__main__":
    unittest.main()
