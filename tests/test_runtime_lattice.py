"""The read-side lattice input: a frame the caller measured is the frame the read samples.

EXP-132 showed the shipped read has no lattice hook, so every frame arm had to resample pixels and
its own instrument test refused that.  These tests pin the version that adds no resampling: the
granted lattice reaches the model as an input, is what the model reports it sampled, and round-trips
through the document's own scale factor.
"""
import importlib.util
import unittest

from PIL import Image

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from tetris_vision.model import ModelConfig, TetrisStateNet
    from tetris_vision.preprocess import prepare_image
    from tetris_vision.runtime import cell_read, decode_partial, granted_tensor
    from tetris_vision.state import Lattice


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class GrantedLatticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(20261205)
        cls.model = TetrisStateNet(ModelConfig.pilot()).eval()
        cls.image = Image.new("RGB", (320, 384), (12, 18, 26))
        cls.prepared = prepare_image(cls.image, max_side=960)
        cls.lattice = Lattice((48.0, 348.0), (22.4, 0.0), (0.0, -16.8))

    def test_the_granted_lattice_is_the_one_the_model_reports_sampling(self):
        granted = granted_tensor(self.lattice, self.prepared)
        with torch.no_grad():
            granted_output = self.model.forward_at_frame(self.prepared.pixels[None],
                                                        self.prepared.valid[None], granted)["final"]
            own_output = self.model(self.prepared.pixels[None],
                                    self.prepared.valid[None])["final"]
        self.assertTrue(torch.allclose(granted_output["lattice"][0], granted[0], atol=1e-6))
        self.assertFalse(torch.allclose(own_output["lattice"][0], granted[0], atol=1e-3))

    def test_the_same_frame_reads_the_same_cells_twice(self):
        granted = granted_tensor(self.lattice, self.prepared)
        with torch.no_grad():
            first = self.model.forward_at_frame(self.prepared.pixels[None],
                                                self.prepared.valid[None], granted)["final"]
            second = self.model.forward_at_frame(self.prepared.pixels[None],
                                                 self.prepared.valid[None], granted)["final"]
        self.assertTrue(torch.equal(first["occupancy"], second["occupancy"]))

    def test_the_ordinary_forward_stays_pixel_only(self):
        """A frame is a separately named entry, so the shipped read stays pixels and validity."""
        import inspect
        self.assertEqual(list(inspect.signature(self.model.forward).parameters),
                         ["pixels", "valid"])
        self.assertEqual(list(inspect.signature(self.model.forward_at_frame).parameters),
                         ["pixels", "valid", "lattice"])

    def test_a_granted_frame_round_trips_through_the_documents_scale_factor(self):
        granted = granted_tensor(self.lattice, self.prepared)
        factors = torch.tensor([self.prepared.padded_size[0]/self.prepared.scale_x,
                                self.prepared.padded_size[1]/self.prepared.scale_y])
        recovered = granted[0]*factors
        for index, expected in enumerate((self.lattice.origin, self.lattice.u, self.lattice.v)):
            self.assertTrue(torch.allclose(recovered[index],
                                           torch.tensor(expected, dtype=torch.float32),
                                           atol=1e-3))

    def test_only_a_lattice_in_source_pixels_is_accepted(self):
        with self.assertRaises(ValueError):
            granted_tensor({"origin": (1.0, 2.0)}, self.prepared)
        with self.assertRaises(Exception):
            self.model.forward_at_frame(self.prepared.pixels[None], self.prepared.valid[None],
                                        torch.zeros(1, 2, 2))


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class CellReadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.prepared = prepare_image(Image.new("RGB", (160, 160), (10, 20, 30)))
        self.output = {
            "lattice": torch.tensor([[[.1, .9], [.08, 0.], [0., -.04]]]),
            "registration": torch.tensor([20.]), "occupancy": torch.full((1, 26, 10), -20.),
            "observability": torch.full((1, 26, 10), 20.), "semantic": torch.zeros((1, 26, 10, 8)),
            "layer_known": torch.zeros((1, 2)), "layer_type": torch.zeros((1, 2, 8)),
            "pose_rotation": torch.zeros((1, 2, 4)), "pose_column": torch.zeros((1, 2, 10)),
            "pose_row": torch.zeros((1, 2, 26))}
        self.output["occupancy"][0, 0, 1] = 20.

    def test_the_cell_read_is_exactly_the_documents_decision(self):
        state = decode_partial(self.output, self.prepared, model_id="fixture")
        cells = cell_read(self.output, self.prepared)
        for r in range(20):
            for c in range(10):
                if not bool(cells["visible"][r, c]):
                    self.assertIsNone(state.board.rows[r][c].occupied)
                    continue
                self.assertEqual(bool(cells["logits"][r, c] > 0),
                                 state.board.rows[r][c].occupied)

    def test_the_cell_entry_agrees_with_the_document_at_either_frame(self):
        from tetris_vision.runtime import ImageParser, occupancy_at_frame, read_cells
        import torch as _torch
        _torch.manual_seed(20261205)
        model = __import__("tetris_vision.model", fromlist=["TetrisStateNet"])
        parser = ImageParser(model.TetrisStateNet(model.ModelConfig.pilot()).eval(),
                             {"metadata": {"arguments": {"max_side": 960}},
                              "weights_sha256": "fixture"})
        image = Image.new("RGB", (320, 384), (12, 18, 26))
        frame = Lattice((48.0, 348.0), (22.4, 0.0), (0.0, -16.8))
        for granted in (None, frame):
            state, cells = read_cells(parser, image, granted)
            entry = occupancy_at_frame(parser, image, granted)
            self.assertTrue(_torch.allclose(cells["logits"], entry["logits"]))
            self.assertTrue(_torch.equal(cells["visible"], entry["visible"]))
            self.assertEqual(state.board.lattice is None, entry["lattice"] is None)
            if state.board.lattice is not None:
                self.assertEqual(tuple(map(tuple, (entry["lattice"].origin,
                                                   entry["lattice"].u,
                                                   entry["lattice"].v))),
                                 tuple(map(tuple, (state.board.lattice.origin,
                                                   state.board.lattice.u,
                                                   state.board.lattice.v))))

    def test_an_unregistered_read_claims_no_cell(self):
        self.output["registration"].fill_(-20)
        cells = cell_read(self.output, self.prepared)
        self.assertFalse(cells["registered"])
        self.assertFalse(bool(cells["visible"].any()))

    def test_the_cell_read_reports_the_board_rows_in_bottom_first_order(self):
        cells = cell_read(self.output, self.prepared)
        self.assertEqual(tuple(cells["logits"].shape), (20, 10))
        self.assertTrue(bool(cells["logits"][0, 1] > 0))


if __name__ == "__main__":
    unittest.main()
