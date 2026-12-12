"""The queue and the hold: every slot state stays apart, and a guess is never an observation.

The read must carry the next-piece queue and the hold with the same honesty as the
board: a named piece, an occupied slot with no name, an empty slot, an absent panel, a
cropped slot and a slot the read could not resolve are six different answers, and no
one of them may be reported as another.
"""
import json
from pathlib import Path
import unittest

import torch

from tetris_vision.runtime import COMPONENT_PIECES, COMPONENT_CONFIDENCE, decode_components
from tetris_vision.state import Board, Cell, FallingPiece, Icon, Queue, VisionState
from tetris_vision.tool import abstention_counts, review_contract


def empty_board():
    return Board(tuple(tuple(Cell(False) for _ in range(10)) for _ in range(20)), None)


def state_with(queue, hold):
    return VisionState(empty_board(), FallingPiece("absent"), FallingPiece("absent"),
                       queue, hold, "needs_review")


def logits(index, classes, certainty=1.0):
    """A row whose argmax is `index`; `certainty` is the softmax mass on it."""
    row = torch.full((classes,), (1.-certainty)/(classes-1))
    row[index] = certainty
    return row.log()


def components(queue_pieces, slot_statuses, hold_status, hold_piece, *, queue_status=0,
               start=True, end=True, queue_certainty=1.0, hold_certainty=1.0):
    """A hand-made component head output, shaped exactly as the model emits it."""
    capacity = max(len(queue_pieces), 1) + 1
    tokens = torch.stack([logits(piece, 8, queue_certainty) for piece in
                          list(queue_pieces)+[len(COMPONENT_PIECES)]*(capacity-len(queue_pieces))])
    slots = torch.stack([logits(status, 3) for status in
                         list(slot_statuses)+[1]*(capacity-1-len(slot_statuses))])[:capacity-1]
    return {"queue_tokens": tokens[None], "queue_slot_status": slots[None],
            "queue_status": logits(queue_status, 4)[None],
            "queue_anchors": torch.tensor([[1., 1.] if start and end else
                                           [1., 0.] if start else [0., 0.]])[0][None],
            "hold_status": logits(hold_status, 5)[None],
            "hold_piece": logits(hold_piece, 7, hold_certainty)[None]}


class QueueAndHoldContractTests(unittest.TestCase):
    def test_the_six_slot_states_are_six_different_values(self):
        statuses = {Icon("observed", "T").status, Icon("untyped").status, Icon("empty").status,
                    Icon("absent").status, Icon("cropped").status, Icon("unknown").status}
        self.assertEqual(len(statuses), 6)
        with self.assertRaises(ValueError):
            Icon("observed")                      # a name is required to be observed
        with self.assertRaises(ValueError):
            Icon("untyped", "T")                  # an unnamed slot cannot smuggle a piece

    def test_an_untyped_slot_is_refused_and_never_counted_as_empty(self):
        state = state_with(Queue((Icon("observed", "S"), Icon("untyped"), Icon("unknown"),
                                  Icon("cropped")), "visible", True, True), Icon("untyped"))
        counts = abstention_counts(state)
        self.assertEqual(counts["queue_reported_slots"], 4)
        self.assertEqual(counts["queue_untyped_slots"], 1)
        self.assertEqual(counts["queue_unknown_slots"], 3)
        self.assertEqual(counts["hold_status"], "untyped")
        document = {"decision": "needs_review", "abstentions": counts}
        rows = review_contract(document)["unresolved"]
        names = {row["abstention"] for row in rows}
        self.assertIn("queue_untyped_slots", names)
        self.assertIn("hold_status", names)
        for row in rows:
            if row["abstention"] in {"queue_untyped_slots", "hold_status"}:
                self.assertEqual(row["value"], 1 if row["abstention"] == "queue_untyped_slots"
                                 else "untyped")

    def test_a_slot_state_survives_the_json_round_trip(self):
        state = state_with(Queue((Icon("untyped"), Icon("unknown"), Icon("observed", "I")),
                                 "visible", True, True), Icon("untyped"))
        again = VisionState.from_json(state.to_json())
        self.assertEqual([(item.status, item.piece) for item in again.queue.items],
                         [("untyped", None), ("unknown", None), ("observed", "I")])
        self.assertEqual(again.hold.status, "untyped")

    def test_the_head_names_the_queue_and_the_hold_slot_by_slot(self):
        queue, hold = decode_components(components([0, 4, 3], [0, 0, 0], 0, 6))
        self.assertEqual(queue.visibility, "visible")
        self.assertEqual([(item.status, item.piece) for item in queue.items],
                         [("observed", "I"), ("observed", "Z"), ("observed", "S")])
        self.assertTrue(queue.end_observed)
        self.assertTrue(queue.start_observed)
        self.assertEqual((hold.status, hold.piece), ("observed", "L"))

    def test_a_low_confidence_piece_is_untyped_not_observed(self):
        queue, hold = decode_components(components([0, 1], [0, 0], 0, 3,
                                                   queue_certainty=COMPONENT_CONFIDENCE-.2,
                                                   hold_certainty=COMPONENT_CONFIDENCE-.2))
        self.assertEqual([item.status for item in queue.items], ["untyped", "untyped"])
        self.assertEqual(hold.status, "untyped")
        self.assertIsNone(hold.piece)

    def test_an_absent_or_unread_panel_is_not_an_empty_queue(self):
        queue, hold = decode_components(components([], [], 2, 0, queue_status=2))
        self.assertEqual((queue.visibility, len(queue.items), queue.end_observed),
                         ("cropped", 0, False))
        self.assertEqual(hold.status, "absent")       # a panel that is not there
        queue, hold = decode_components(components([], [], 1, 0, queue_status=3))
        self.assertEqual((queue.visibility, hold.status), ("unknown", "empty"))

    def test_an_accepted_state_cannot_carry_an_unnamed_slot(self):
        rows = tuple(tuple(Cell(False) for _ in range(10)) for _ in range(20))
        with self.assertRaises(ValueError):
            VisionState(Board(rows, None), FallingPiece("absent"), FallingPiece("absent"),
                        Queue((Icon("untyped"),), "visible", True, True), Icon("empty"), "accepted")
        with self.assertRaises(ValueError):
            Queue((Icon("empty"),), "visible", True, True)   # an empty queue slot is not a slot

    def test_the_packaged_artifact_declares_its_measured_panel_head(self):
        # The checkpoint ships a `panel-reader/` artifact whose manifest declares the read
        # measured, so the shipped path may name a slot. What it may not do is invent one:
        # a frame with no panel still reports no slot and never `empty`.
        from tetris_vision.example import resolve_checkpoint
        from tetris_vision.runtime import ImageParser
        from tetris_vision.draw import draw
        parser = ImageParser.from_checkpoint(resolve_checkpoint("example"))
        self.assertEqual(parser.component_read, "admitted")
        self.assertIsNotNone(parser.panel)
        self.assertIs(parser.panel.admitted, True)
        from PIL import Image
        blank = Image.new("RGB", (480, 480), (0, 0, 0))
        state = parser.parse_image(blank)
        self.assertEqual(len(state.queue.items), 0)
        self.assertEqual(state.queue.visibility, "absent")   # a panel that is not there
        self.assertEqual(state.hold.status, "absent")        # and never `empty`
        self.assertNotEqual(state.decision, "accepted")
        self.assertEqual(draw(state).mode, "RGB")

    def test_an_unread_panel_reports_no_slot_and_never_empty(self):
        state = state_with(Queue((), "unknown", False, False), Icon("unknown"))
        self.assertEqual(abstention_counts(state)["queue_reported_slots"], 0)
        self.assertEqual(abstention_counts(state)["hold_status"], "unknown")
        self.assertNotEqual(state.hold.status, "empty")


if __name__ == "__main__":
    unittest.main()
