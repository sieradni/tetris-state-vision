"""The learned panel read: measured layout, one decision per icon, and no fabricated slot."""
import json
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from tetris_vision.draw import draw                                  # noqa: E402
from tetris_vision.layout import Layout                              # noqa: E402
from tetris_vision.panelread import (NO_PIECE, PANEL_EOS, PANEL_PIECES,  # noqa: E402
                                     PanelConfig, PanelReaderNet, align_queue, panel_boxes,
                                     panel_targets, read_panels, side_crops, slot_box,
                                     slot_examples)
from tetris_vision.preprocess import prepare_image                    # noqa: E402
from tetris_vision.render import Appearance, Scene, render            # noqa: E402
from tetris_vision.example import resolve_checkpoint                      # noqa: E402
from tetris_vision.runtime import (COMPONENT_CONFIDENCE, ImageParser,      # noqa: E402
                                   decode_components, decode_partial)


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


def _prepared(pixels=None, scale=1.):
    class Prepared:
        pass
    prepared = Prepared()
    prepared.pixels = torch.zeros(3, 240, 640) if pixels is None else pixels
    prepared.valid = torch.ones(1, 240, 640, dtype=torch.bool)
    prepared.resized_size = (640, 240)
    prepared.padded_size = (640, 240)
    prepared.scale_x = scale
    prepared.scale_y = scale
    return prepared


class PanelDecodeTests(unittest.TestCase):
    def test_a_named_queue_keeps_its_order_and_identity(self):
        queue, hold = decode_components(panel_payload(pieces=("T", "I", "Z")))
        self.assertEqual([(item.status, item.piece) for item in queue.items],
                         [("observed", "T"), ("observed", "I"), ("observed", "Z")])
        self.assertTrue(queue.end_observed)

    def test_a_slot_below_the_bar_is_untyped_never_observed_or_empty(self):
        payload = panel_payload(pieces=("T", "I"), capacity=2)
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
        state = decode_partial({"occupancy": torch.zeros(1, 26, 10), "observability": torch.ones(1, 26, 10),
                                "semantic": torch.zeros(1, 26, 10, 8), "lattice": torch.zeros(1, 3, 2),
                                "registration": torch.zeros(1), "layer_known": torch.zeros(1, 2),
                                "layer_type": torch.zeros(1, 2, 8), "pose_rotation": torch.zeros(1, 2, 4),
                                "pose_column": torch.zeros(1, 2, 10), "pose_row": torch.zeros(1, 2, 26)},
                               _prepared(), model_id="none")
        self.assertEqual(state.queue.visibility, "unknown")
        self.assertEqual(state.hold.status, "unknown")
        self.assertEqual(state.queue.items, ())


class PanelCropTests(unittest.TestCase):
    def setUp(self):
        self.config = PanelConfig()
        self.pixels = torch.rand(3, 240, 320)
        # A board at x 40..140, y 20..220 in prepared pixels, normalized.
        self.geometry = torch.tensor([[40/320, 220/240], [10/320, 0.], [0., -10/240]])

    def test_the_crops_have_the_declared_shape_and_sit_beside_the_board(self):
        queue, hold = side_crops(self.pixels, self.geometry, self.config)
        self.assertEqual(tuple(queue.shape), (1, 3, self.config.queue_height, self.config.crop_width))
        self.assertEqual(tuple(hold.shape), (1, 3, self.config.hold_height, self.config.crop_width))
        (queue_left, _, _, _), (_, _, hold_right, _) = panel_boxes(self.geometry, (320, 240))
        self.assertGreater(queue_left, 140.)      # right of the board
        self.assertLess(hold_right, 41.)          # left of the board

    def test_a_side_the_frame_cuts_away_reads_as_a_blank_crop(self):
        geometry = torch.tensor([[0., 1.], [10/320, 0.], [0., -10/240]])
        queue, hold = side_crops(self.pixels, geometry, self.config)
        self.assertEqual(float(hold.abs().sum()), 0.)
        self.assertGreater(float(queue.abs().sum()), 0.)

    def test_the_net_reads_its_declared_capacity_from_pixels_only(self):
        net = PanelReaderNet(self.config)
        with torch.no_grad():
            output = read_panels(net, _prepared(), torch.tensor([[0.1, 0.9], [0.03, 0.], [0., -0.03]]))
        self.assertEqual(tuple(output["queue_tokens"].shape), (1, self.config.capacity+1, 8))
        self.assertEqual(tuple(output["hold_status"].shape), (1, 5))
        self.assertEqual(tuple(output["hold_piece"].shape), (1, 7))


class PanelLayoutTests(unittest.TestCase):
    def test_the_slot_formula_mirrors_the_generator(self):
        for icon, flow, length in ((6, "vertical", 5), (12, "horizontal", 4), (9, "wrapped", 7)):
            layout = Layout((900, 700), 100, 600, 20, (400, 40), (8, 80), icon, flow)
            for index in range(length):
                relative = slot_box(icon, flow, index)
                absolute = layout.slot_box(index)
                self.assertEqual(tuple(round(relative[i]+(400, 40)[i % 2], 6) for i in range(4)),
                                 tuple(float(value) for value in absolute))

    def test_no_layout_is_found_on_a_frame_with_no_icon(self):
        net = PanelReaderNet(PanelConfig())
        with torch.no_grad():
            self.assertIsNone(align_queue(net, _prepared(), torch.tensor(
                [[0.1, 0.9], [0.03, 0.], [0., -0.03]])))

    def test_a_panel_the_read_cannot_place_is_unknown_not_empty(self):
        net = PanelReaderNet(PanelConfig())
        with torch.no_grad():
            net.presence.weight.zero_()                 # a panel is there
            net.presence.bias.zero_()
            net.presence.bias[0] = 6.
            net.slot[-1].weight.zero_()                 # and no crop names a piece
            net.slot[-1].bias.zero_()
            net.slot[-1].bias[NO_PIECE] = 6.
            payload = read_panels(net, _prepared(), torch.tensor(
                [[0.1, 0.9], [0.03, 0.], [0., -0.03]]))
        self.assertIsNone(payload["align"])
        queue, hold = decode_components(payload)
        self.assertEqual(queue.visibility, "unknown")
        self.assertEqual(queue.items, ())


class PanelTargetTests(unittest.TestCase):
    def sample(self, **changes):
        layout = Layout()
        rows = [[None]*10 for _ in range(20)]
        fields = {"locked": tuple(tuple(row) for row in rows), "queue": ("T", "I"), "hold": "O"}
        fields.update(changes)
        scene = Scene(**fields)
        prepared = prepare_image(render(scene, Appearance(), layout).image, max_side=960)
        return scene, layout, prepared

    def test_one_crop_per_piece_and_one_for_each_background_sample(self):
        import random
        scene, layout, prepared = self.sample()
        crops, labels, elsewhere, hold_label = slot_examples(scene, layout, prepared,
                                                             random.Random(0), PanelConfig())
        # One crop per piece, then the hard negatives the layout search will cut: half-icon
        # shifts, the gap between neighbours, the panel's outline and the side region.
        self.assertGreaterEqual(len(crops), len(scene.queue)+8)
        self.assertGreater(sum(1 for label in labels.tolist() if label != NO_PIECE), 0)
        self.assertEqual(labels.tolist()[:len(scene.queue)],
                         [PANEL_PIECES.index(piece) for piece in scene.queue])
        self.assertTrue(all(label == NO_PIECE for label in labels.tolist()[len(scene.queue):]))
        self.assertEqual(hold_label, PANEL_PIECES.index("O"))
        for box in crops+elsewhere:
            self.assertEqual(len(box), 4)
            self.assertGreater(box[2], box[0])
            self.assertGreater(box[3], box[1])

    def test_an_absent_panel_is_not_taught_as_an_empty_one(self):
        scene, layout, prepared = self.sample(queue=("T",), queue_present=False)
        self.assertEqual(panel_targets(scene)["queue_present"], 1)

    def test_an_empty_hold_is_a_target_and_an_absent_hold_is_another(self):
        for hold, present, expected in ((None, True, 0), (None, False, 1)):
            scene, layout, prepared = self.sample(hold=hold, hold_present=present)
            self.assertEqual(panel_targets(scene)["hold_present"], expected)


def _fixture():
    """The verifier's constructed scene, so the fixture has one source and one owner."""
    import importlib.util
    path = ROOT/"scripts"/"verify_panels.py"
    spec = importlib.util.spec_from_file_location("verify_panels_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PanelExactnessTests(unittest.TestCase):
    """The constructed scene, read through the product's own path and drawn."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = _fixture()
        cls.parser = ImageParser.from_checkpoint(resolve_checkpoint("example"))

    def test_the_admitted_reader_is_what_the_checkpoint_ships(self):
        self.assertEqual(self.parser.component_read, "admitted")
        self.assertIsNotNone(self.parser.panel)

    def test_every_constructed_slot_decodes_to_its_own_piece(self):
        scene, layout, styles = self.fixture.constructed()
        for family in self.fixture.FAMILIES:
            with self.subTest(family=family):
                image = render(scene, styles[family], layout).image
                with torch.no_grad():
                    state = self.parser.parse_image(image)
                queue, hold = state.queue, state.hold
                self.assertEqual([(item.status, item.piece) for item in queue.items],
                                 [("observed", piece) for piece in self.fixture.QUEUE])
                self.assertEqual((hold.status, hold.piece), ("observed", self.fixture.HOLD))
                # The states the contract keeps apart must stay apart: nothing here is
                # `empty`, `unknown` or `untyped`, because the image shows every piece.
                self.assertNotIn("empty", [item.status for item in queue.items])
                self.assertNotIn("unknown", [item.status for item in queue.items])
                self.assertNotEqual(queue.visibility, "unknown")
                self.assertEqual(draw(state).size[0] > 0, True)

    def test_an_untyped_slot_is_never_reported_empty(self):
        # The regression this guards: a read that cannot name a slot must not claim the
        # slot is empty. One slot is untyped, one is unknown, and neither may be `empty`.
        document = decode_partial({"occupancy": torch.zeros(1, 26, 10), "observability": torch.ones(1, 26, 10),
                                   "semantic": torch.zeros(1, 26, 10, 8), "lattice": torch.zeros(1, 3, 2),
                                   "registration": torch.zeros(1), "layer_known": torch.zeros(1, 2),
                                   "layer_type": torch.zeros(1, 2, 8), "pose_rotation": torch.zeros(1, 2, 4),
                                   "pose_column": torch.zeros(1, 2, 10), "pose_row": torch.zeros(1, 2, 26)},
                                  _prepared(), model_id="none", components_admitted=True,
                                  panel=panel_payload(pieces=("T", "I", "Z"),
                                                      slots=[0, 1, 2], capacity=3))
        # Slot 2 is the one the read could not place; slot 1 is a piece it could not name.
        payload = panel_payload(pieces=("T", "I", "Z"), slots=[0, 0, 1], capacity=3)
        # Below the document's 0.9 bar, but clearly one piece: `untyped`, not `unknown`.
        import math
        payload["queue_tokens"][0, 1] = torch.tensor(
            [0.]+[math.log(.3/7)]*7)

        queue, _ = decode_components(payload)
        self.assertEqual([item.status for item in queue.items], ["observed", "untyped", "unknown"])
        self.assertTrue(all(item.status != "empty" for item in queue.items))
        self.assertEqual(document.queue.items[0].piece, "T")

    def test_the_committed_artifact_records_exactly_the_constructed_slots(self):
        # The measurement artifact is the evidence for this read, so it must carry one row per
        # constructed queue slot and one per hold - each with the expected piece and the piece
        # the product's own path decoded - and no row inside those lists that stands for
        # anything else. The strip's extent is a separate, labelled non-slot record, and every
        # number in it is measured by the same read.
        artifact = ROOT/"docs"/"panel-proof-r5.json"
        self.assertTrue(artifact.is_file(), f"the proof artifact is missing: {artifact}")
        report = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertEqual((report["check"], report["status"]), ("queue-hold-round-trip", "passed"))
        self.assertEqual(report["slots_per_row"], [len(self.fixture.QUEUE)])
        self.assertEqual(len(report["details"]), len(self.fixture.FAMILIES))
        for row in report["details"]:
            with self.subTest(family=row["family"]):
                self.assertEqual([slot["index"] for slot in row["slots"]],
                                 list(range(len(self.fixture.QUEUE))))
                self.assertEqual([slot["expected"] for slot in row["slots"]],
                                 list(self.fixture.QUEUE))
                for slot in row["slots"]:
                    self.assertEqual((slot["status"], slot["decoded"]), ("observed", slot["expected"]))
                    self.assertTrue(slot["match"])
                self.assertEqual([hold["expected"] for hold in row["hold_slots"]],
                                 [self.fixture.HOLD])
                for hold in row["hold_slots"]:
                    self.assertEqual((hold["status"], hold["decoded"]), ("observed", self.fixture.HOLD))
                    self.assertTrue(hold["match"])
                strip = row["strip"]
                self.assertEqual(strip["kind"], "non-slot")
                self.assertEqual((strip["slots_expected"], strip["slots_returned"]),
                                 (len(self.fixture.QUEUE), len(self.fixture.QUEUE)))
                self.assertEqual(strip["extra_slots_named"], 0)
                self.assertIs(strip["end_observed"], True)
                self.assertIs(strip["match"], True)
                self.assertEqual([item[0] for item in row["decoded"]["queue_slots"]],
                                 ["observed"]*len(self.fixture.QUEUE))

    def test_a_hold_that_is_untyped_or_unread_is_never_reported_empty(self):
        # `empty` says the hold is there and holds no piece. A piece the read could not
        # name is `untyped`; a hold it could not resolve is `cropped` or `unknown`. None
        # of those is an empty hold, and none may be reported as one.
        import math
        payload = panel_payload(pieces=("T",), capacity=1, hold=("observed", "T"))
        payload["hold_piece"][0] = torch.tensor([0.]+[math.log(.3/6)]*6)   # 0.7, unnamed
        hold = decode_components(payload)[1]
        self.assertEqual(hold.status, "untyped")
        self.assertIsNone(hold.piece)
        for state in ("cropped", "unknown", "absent"):
            with self.subTest(state=state):
                hold = decode_components(panel_payload(pieces=("T",), capacity=1,
                                                       hold=(state, None)))[1]
                self.assertEqual(hold.status, state)
                self.assertNotEqual(hold.status, "empty")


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
