"""The learned panel read: crops, the six states, and no fabricated empty slot."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from tetris_vision.draw import draw                                  # noqa: E402
from tetris_vision.layout import Layout                              # noqa: E402
from tetris_vision.panelread import (BACKGROUND, PANEL_EOS, PANEL_PIECES,  # noqa: E402
                                     STRIDE, PanelConfig, PanelReaderNet, panel_boxes,
                                     panel_crops, panel_targets, read_panels)
from tetris_vision.preprocess import prepare_image                    # noqa: E402
from tetris_vision.render import Appearance, Scene, render            # noqa: E402
from tetris_vision.runtime import COMPONENT_CONFIDENCE, decode_components, decode_partial  # noqa: E402


def logits(size, index, value=8.):
    """One-hot-ish logits: `index` wins with a large margin over the others."""
    tensor = torch.zeros(size)
    tensor[index] = value
    return tensor


def panel_payload(*, pieces=(), slots=None, hold=("observed", None), capacity=4):
    """A panel read the document can decode, built by hand at declared confidences."""
    tokens = torch.zeros(capacity+1, 8)
    for index in range(capacity+1):
        tokens[index] = logits(8, PANEL_EOS if index >= len(pieces) else PANEL_PIECES.index(pieces[index]))
    status = torch.zeros(capacity, 3)
    for index in range(capacity):
        status[index] = logits(3, 0 if slots is None else slots[index])
    hold_state, hold_piece = hold
    return {"queue_tokens": tokens[None],
            "queue_slot_status": status[None],
            "queue_status": logits(4, 0)[None],
            "queue_anchors": torch.tensor([[8., 8.]]),
            "hold_status": logits(5, ("observed", "empty", "absent", "cropped", "unknown").index(hold_state))[None],
            "hold_piece": logits(7, PANEL_PIECES.index(hold_piece) if hold_piece else 0)[None],
            "capacity": capacity}


class PanelDecodeTests(unittest.TestCase):
    def test_a_named_queue_keeps_its_order_and_identity(self):
        queue, hold = decode_components(panel_payload(pieces=("T", "I", "Z")))
        self.assertEqual([(item.status, item.piece) for item in queue.items],
                         [("observed", "T"), ("observed", "I"), ("observed", "Z")])
        self.assertTrue(queue.end_observed)

    def test_a_slot_below_the_bar_is_untyped_never_observed_or_empty(self):
        payload = panel_payload(pieces=("T", "I"), capacity=2)
        # A near-tie keeps the identity below the document's bar.
        payload["queue_tokens"][0, 1] = torch.zeros(8)
        intact, _ = decode_components(panel_payload(pieces=("T", "I"), capacity=2))
        self.assertEqual(intact.items[1].status, "observed")
        priced = decode_components(payload)[0]
        self.assertEqual(priced.items[1].status, "untyped")
        self.assertIsNone(priced.items[1].piece)
        self.assertTrue(COMPONENT_CONFIDENCE > .5)

    def test_an_unresolved_slot_is_neither_empty_nor_named(self):
        queue, _ = decode_components(panel_payload(pieces=("T", "I"), slots=[0, 1], capacity=2))
        self.assertEqual([item.status for item in queue.items], ["observed", "unknown"])
        self.assertIsNone(queue.items[1].piece)

    def test_an_absent_panel_has_no_items_and_is_not_empty(self):
        payload = panel_payload(pieces=("T",))
        payload["queue_status"] = logits(4, 1)[None]
        queue, hold = decode_components(payload)
        self.assertEqual(queue.visibility, "absent")
        self.assertEqual(queue.items, ())
        self.assertFalse(queue.start_observed)

    def test_the_hold_keeps_empty_apart_from_absent_and_unknown(self):
        empty, absent, unknown = (decode_components(panel_payload(pieces=(), hold=(state, None)))[1]
                                  for state in ("empty", "absent", "unknown"))
        self.assertEqual((empty.status, absent.status, unknown.status), ("empty", "absent", "unknown"))
        self.assertIsNone(empty.piece)

    def test_a_slot_with_no_read_at_all_stays_unknown(self):
        # No panel and no admitted declaration: the document refuses, it never invents.
        state = decode_partial({"occupancy": torch.zeros(1, 26, 10), "observability": torch.ones(1, 26, 10),
                                "semantic": torch.zeros(1, 26, 10, 8), "lattice": torch.zeros(1, 3, 2),
                                "registration": torch.zeros(1), "layer_known": torch.zeros(1, 2),
                                "layer_type": torch.zeros(1, 2, 8), "pose_rotation": torch.zeros(1, 2, 4),
                                "pose_column": torch.zeros(1, 2, 10), "pose_row": torch.zeros(1, 2, 26)},
                               _prepared(), model_id="none")
        self.assertEqual(state.queue.visibility, "unknown")
        self.assertEqual(state.hold.status, "unknown")
        self.assertEqual(state.queue.items, ())


QUEUE_ROWS, QUEUE_COLUMNS = PanelConfig().queue_height//STRIDE, PanelConfig().crop_width//STRIDE


def _prepared():
    class Prepared:
        pixels = torch.zeros(3, 32, 32)
        valid = torch.ones(1, 32, 32, dtype=torch.bool)
        resized_size = (32, 32)
        padded_size = (32, 32)
        scale_x = 1.
        scale_y = 1.
    return Prepared()


class PanelCropTests(unittest.TestCase):
    def setUp(self):
        self.config = PanelConfig()
        self.pixels = torch.rand(3, 240, 320)
        # A board at x 40..140, y 20..220 in prepared pixels, normalized.
        self.geometry = torch.tensor([[40/320, 220/240], [10/320, 0.], [0., -10/240]])

    def test_the_crops_have_the_declared_shape_and_sit_beside_the_board(self):
        queue, hold = panel_crops(self.pixels, self.geometry, self.config)
        self.assertEqual(tuple(queue.shape), (1, 3, self.config.queue_height, self.config.crop_width))
        self.assertEqual(tuple(hold.shape), (1, 3, self.config.hold_height, self.config.crop_width))
        (queue_left, _, queue_right, _), (_, _, hold_right, _) = panel_boxes(self.geometry, (320, 240))
        self.assertGreater(queue_left, 140.)      # right of the board
        self.assertLess(hold_right, 41.)          # left of the board

    def test_a_side_the_frame_cuts_away_reads_as_a_blank_crop(self):
        geometry = torch.tensor([[0., 1.], [10/320, 0.], [0., -10/240]])
        queue, hold = panel_crops(self.pixels, geometry, self.config)
        self.assertEqual(float(hold.abs().sum()), 0.)
        self.assertGreater(float(queue.abs().sum()), 0.)

    def test_the_net_reads_its_declared_capacity_from_pixels_only(self):
        net = PanelReaderNet(self.config)
        with torch.no_grad():
            output = read_panels(net, _prepared(), torch.tensor([[0.1, 0.9], [0.03, 0.], [0., -0.03]]))
        self.assertEqual(tuple(output["queue_tokens"].shape), (1, self.config.capacity+1, 8))
        self.assertEqual(tuple(output["hold_status"].shape), (1, 5))
        self.assertEqual(tuple(output["hold_piece"].shape), (1, 7))


class PanelTargetTests(unittest.TestCase):
    def sample(self, **changes):
        layout = Layout()
        rows = [[None]*10 for _ in range(20)]
        fields = {"locked": tuple(tuple(row) for row in rows), "queue": ("T", "I"), "hold": "O"}
        fields.update(changes)
        scene = Scene(**fields)
        image = render(scene, Appearance(), layout).image
        prepared = prepare_image(image, max_side=960)
        width, height = layout.canvas
        geometry = torch.tensor([[(layout.board_left)/width, (layout.board_bottom)/height],
                                 [layout.cell_size/width, 0.],
                                 [0., -layout.cell_size/height]])
        return scene, layout, prepared, geometry

    def test_a_position_past_the_end_carries_no_label(self):
        scene, layout, prepared, geometry = self.sample()
        target = panel_targets(scene, layout, prepared, geometry)
        self.assertEqual(tuple(target["queue"].shape), (1, QUEUE_ROWS, QUEUE_COLUMNS))
        labelled = target["queue"][target["queue"] != BACKGROUND]
        self.assertGreaterEqual(int(labelled.numel()), 2)
        self.assertTrue(set(labelled.tolist()) <= {PANEL_PIECES.index(piece) for piece in scene.queue})

    def test_an_absent_panel_is_not_taught_as_an_empty_one(self):
        scene, layout, prepared, geometry = self.sample(queue=("T",), queue_present=False)
        target = panel_targets(scene, layout, prepared, geometry)
        self.assertEqual(target["queue_present"], 1)
        self.assertEqual(int((target["queue"] != BACKGROUND).sum()), 0)

    def test_an_empty_hold_is_a_target_and_an_absent_hold_is_another(self):
        for hold, present, expected in ((None, True, 1), (None, False, 2)):
            scene, layout, prepared, geometry = self.sample(hold=hold, hold_present=present)
            target = panel_targets(scene, layout, prepared, geometry)
            self.assertEqual(target["hold_present"], 0 if present else 1)
            self.assertEqual(int((target["hold"] != BACKGROUND).sum()), 0)


class PanelDrawTests(unittest.TestCase):
    def test_the_draw_shows_a_named_slot_and_an_untyped_one_apart(self):
        document = decode_partial({"occupancy": torch.zeros(1, 26, 10), "observability": torch.ones(1, 26, 10),
                                   "semantic": torch.zeros(1, 26, 10, 8), "lattice": torch.zeros(1, 3, 2),
                                   "registration": torch.zeros(1), "layer_known": torch.zeros(1, 2),
                                   "layer_type": torch.zeros(1, 2, 8), "pose_rotation": torch.zeros(1, 2, 4),
                                   "pose_column": torch.zeros(1, 2, 10), "pose_row": torch.zeros(1, 2, 26)},
                                  _prepared(), model_id="none", components_admitted=True,
                                  panel=panel_payload(pieces=("T", "I"), slots=[0, 1], capacity=2))
        self.assertEqual([(item.status, item.piece) for item in document.queue.items],
                         [("observed", "T"), ("unknown", None)])
        image = draw(document)
        self.assertEqual(image.size[0] > 0, True)


if __name__ == "__main__":
    unittest.main()
