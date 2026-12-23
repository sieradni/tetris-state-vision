"""The release read tool: one image, one document, and never an accepted state."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import tetris_vision
    from tetris_vision.checkpoint import save_checkpoint
    from tetris_vision.cli import main
    from tetris_vision.dataset import generate
    from tetris_vision.model import ModelConfig, TetrisStateNet
    from tetris_vision.runtime import ImageParser
    from tetris_vision import example
    from tetris_vision.tool import (DecodeError, InputError, REVIEW_DENOMINATORS, REVIEW_TARGETS,
                                    abstention_counts, exit_code, open_image, peak_rss_bytes,
                                    read_image, slot_refused, write_document)


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class ReadToolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name)
        self.record = save_checkpoint(self.root/"artifact", TetrisStateNet(ModelConfig.pilot()),
                                      {"arguments": {"max_side": 96}})
        self.parser = ImageParser.from_checkpoint(self.root/"artifact")
        self.image = Image.new("RGB", (160, 192), (10, 20, 30))

    def tearDown(self):
        self.scratch.cleanup()

    def document(self, **options):
        return read_image(self.parser, self.image, **options)

    def test_a_document_never_claims_an_accepted_state(self):
        document = self.document()
        self.assertIn(document["decision"], {"needs_review", "unsupported"})
        self.assertEqual(document["schema_version"], "1.4")
        self.assertIn(document["reason"], {"needs-review", "no-board-pixels"})
        self.assertEqual(document["reason"],
                         "no-board-pixels" if document["decision"] == "unsupported"
                         else "needs-review")
        self.assertEqual(document["model_id"], self.record["weights_sha256"])
        self.assertEqual(document["state"]["decision"], document["decision"])
        self.assertEqual(document["tool_version"], tetris_vision.__version__)

    def test_every_abstention_is_counted_and_no_unknown_becomes_empty(self):
        document = self.document()
        state = self.parser.parse_image(self.image)
        counts = document["abstentions"]
        cells = [] if state.board is None else [cell for row in state.board.rows for cell in row]
        self.assertEqual(counts["board_cells"], len(cells))
        self.assertEqual(counts["unknown_board_cells"], sum(cell.occupied is None for cell in cells))
        self.assertEqual(counts["hidden_board_cells"], sum(cell.visibility != "visible" for cell in cells))
        self.assertEqual(counts["untyped_occupied_cells"],
                         sum(cell.occupied is True and cell.semantic is None for cell in cells))
        self.assertEqual(counts["queue_reported_slots"], len(state.queue.items))
        self.assertEqual(counts["hold_status"], state.hold.status)
        self.assertLessEqual(counts["unknown_board_cells"], counts["board_cells"])

    def test_every_refused_slot_names_the_place_a_reviewer_writes_it(self):
        document = self.document()
        review = document["review"]
        self.assertEqual(review["status"], "required")
        self.assertIn("reviewer", review["rule"])
        self.assertEqual(set(document["abstentions"]),
                         set(REVIEW_TARGETS) | set(REVIEW_DENOMINATORS))
        listed = {row["abstention"] for row in review["unresolved"]}
        self.assertFalse(listed & set(REVIEW_DENOMINATORS))
        state = document["state"]
        cells = ([] if state["board"] is None
                 else [cell for row in state["board"]["rows"] for cell in row])
        # The state itself says which slots are refused, so this expectation is
        # derived from the read rather than from the review field it checks.
        refused = {
            "unknown_board_cells": sum(cell["occupied"] is None for cell in cells),
            "hidden_board_cells": sum(cell["visibility"] != "visible" for cell in cells),
            "untyped_occupied_cells": sum(cell["occupied"] is True and cell["semantic"] is None
                                        for cell in cells),
            "active_unknown": state["active"]["status"] not in {"observed", "absent"},
            "ghost_unknown": state["ghost"]["status"] not in {"observed", "absent"},
            "queue_visibility": state["queue"]["visibility"] in {"unknown", "cropped"},
            "queue_unknown_slots": sum(item["status"] != "observed"
                                       for item in state["queue"]["items"]),
            "queue_untyped_slots": sum(item["status"] == "untyped"
                                       for item in state["queue"]["items"]),
            "hold_status": state["hold"]["status"] in {"unknown", "cropped", "untyped"},
        }
        self.assertEqual(set(refused), set(REVIEW_TARGETS))
        self.assertEqual({name for name, value in refused.items() if value != 0}, listed)
        for row in review["unresolved"]:
            self.assertEqual(row["value"], document["abstentions"][row["abstention"]])
            self.assertIn(row["write"], document["state"])
            self.assertTrue(row["slot"])
            self.assertTrue(row["rule"])
            self.assertTrue(slot_refused(row["value"]))
            self.assertNotEqual(row["value"], 0)
            self.assertIsNot(row["value"], False)

    def test_an_absent_layer_is_a_definite_read_not_an_unknown(self):
        document = self.document()
        for layer in ("active", "ghost"):
            if document["state"][layer]["status"] == "absent":
                self.assertFalse(document["abstentions"][f"{layer}_unknown"])
                self.assertNotIn(f"{layer}_unknown",
                                 {row["abstention"] for row in document["review"]["unresolved"]})
        self.assertEqual(document["abstentions"]["active_unknown"],
                         document["state"]["active"]["status"] in {"unknown", "cropped"})

    def test_a_read_with_no_board_has_nothing_to_review(self):
        document = read_image(self.parser, Image.new("RGBA", (160, 192), (255, 0, 0, 0)))
        self.assertEqual(document["decision"], "unsupported")
        review = document["review"]
        self.assertEqual(review["status"], "unavailable")
        self.assertEqual(review["unresolved"], [])
        self.assertIn("nothing to review", review["rule"])
        self.assertIn("another image", review["rule"])

    def test_the_same_image_and_checkpoint_return_the_same_state(self):
        first = self.document()
        second = self.document()
        self.assertEqual(first["state"], second["state"])
        self.assertEqual(first["decision"], second["decision"])
        self.assertEqual(first["abstentions"], second["abstentions"])

    def test_the_runtime_is_reported_as_measured_with_its_threads(self):
        document = self.document(threads=1)
        runtime = document["runtime"]
        self.assertEqual(runtime["device"], "cpu")
        self.assertEqual(runtime["threads"], 1)
        self.assertGreater(runtime["latency_ms"], 0.)
        peak = runtime["peak_rss_bytes"]
        self.assertTrue(peak is None or peak > 0)
        if peak is not None and peak_rss_bytes() is not None:
            self.assertLessEqual(peak, peak_rss_bytes())
        self.assertEqual(runtime["image_size"], [160, 192])

    def test_solver_conversion_is_refused_with_every_reason(self):
        document = self.document(solver_hold="available")
        self.assertEqual(document["solver"]["status"], "refused")
        self.assertTrue(document["solver"]["reasons"])
        if document["decision"] == "unsupported":
            self.assertEqual(exit_code(document), 3)
        else:
            self.assertEqual(exit_code(document), 4)

    def test_the_solver_is_not_requested_unless_asked(self):
        document = self.document()
        self.assertEqual(document["solver"], {"status": "not_requested"})
        self.assertNotEqual(exit_code(document), 4)

    def test_an_invisible_image_is_unsupported_and_says_so(self):
        state = self.parser.parse_image(Image.new("RGBA", (160, 192), (255, 0, 0, 0)))
        counts = abstention_counts(state)
        self.assertEqual(state.decision, "unsupported")
        self.assertIsNone(state.board)
        self.assertEqual(counts["board_cells"], 0)
        self.assertEqual(counts["active_unknown"], True)

    def test_the_peak_memory_counter_reports_a_measured_number(self):
        peak = peak_rss_bytes()
        if sys.platform == "win32":
            self.assertIsNotNone(peak)
            self.assertGreater(peak, 0)

    def test_an_unreadable_request_is_refused_before_any_read(self):
        with self.assertRaises(InputError):
            open_image(self.root/"missing.png")
        (self.root/"text.png").write_text("not an image", encoding="utf-8")
        with self.assertRaises(DecodeError):
            open_image(self.root/"text.png")
        with self.assertRaises(ValueError):
            self.document(threads=0)

    def test_a_document_replaces_only_what_it_writes(self):
        path = self.root/"documents"/"read.json"
        document = self.document()
        write_document(path, document)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), document)
        self.assertEqual([item.name for item in path.parent.iterdir()], ["read.json"])

    def test_the_cli_returns_input_errors_without_a_document(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.root/"missing.png"),
                         "--checkpoint", str(self.root/"artifact"),
                         "--out", str(self.root/"documents"/"missing.json")])
        self.assertEqual(code, 2)
        self.assertIn("input-invalid", stderr.getvalue())
        self.assertIn("image not found", stderr.getvalue())
        self.assertFalse((self.root/"documents"/"missing.json").exists())

    def test_the_cli_refuses_an_incomplete_checkpoint(self):
        self.image.save(self.root/"board.png")
        (self.root/"artifact"/"weights.pt").unlink()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.root/"board.png"), "--checkpoint", str(self.root/"artifact"),
                         "--out", str(self.root/"documents"/"read.json")])
        self.assertEqual(code, 6)
        self.assertIn("checkpoint-missing", stderr.getvalue())
        self.assertIn("incomplete", stderr.getvalue())
        self.assertFalse((self.root/"documents"/"read.json").exists())

    def test_the_example_checkpoint_reads_the_documented_demo_substantively(self):
        demo = self.root/"demo"
        generate(demo, count=3, seed=20261202, profile="diverse")
        image_path = demo/"state-20261204-dense-diverse-clean"/"image.png"
        document = read_image(ImageParser.from_checkpoint(example.example_checkpoint()),
                               open_image(image_path))
        state = document["state"]
        self.assertEqual(document["decision"], "needs_review")
        self.assertEqual(document["reason"], "needs-review")
        self.assertIn(document["decision"], {"needs_review", "unsupported"})
        self.assertIsNotNone(state["board"], "the documented demo read has no board")
        self.assertIsNotNone(state["board"]["lattice"],
                             "the documented demo read has no image-supported lattice")
        cells = [cell for row in state["board"]["rows"] for cell in row]
        settled = [cell for cell in cells if cell["occupied"] is not None]
        self.assertTrue(settled, "the documented demo read settled no cell")
        self.assertTrue(any(cell["semantic"] is not None for cell in cells),
                        "the documented demo read named no occupied cell's type")
        # A refused slot stays unknown: a type, a semantic or a cell is never invented.
        self.assertFalse(any(cell["occupied"] is None and cell["semantic"] is not None
                             for cell in cells))
        # The read finds the drawn board itself.  Four gray blocks on this picture are still missed,
        # so the document must not present the read as one it is confident in.
        truth = json.loads((image_path.parent/"state.json").read_text(encoding="utf-8"))
        drawn = [cell["occupied"] for row in truth["board"]["rows"] for cell in row]
        wrong = sum(cell["occupied"] != real for cell, real in zip(cells, drawn, strict=True))
        self.assertLessEqual(wrong, 4)
        self.assertEqual((state["active"]["piece"], state["active"]["cells"]),
                         (truth["active"]["piece"], truth["active"]["cells"]))
        self.assertEqual(document["confidence"]["verdict"], "refused")
        listed = {row["abstention"] for row in document["review"]["unresolved"]}
        refused = {name for name, value in document["abstentions"].items()
                   if name in REVIEW_TARGETS and slot_refused(value)}
        self.assertEqual(listed, refused)

    def test_the_cli_reads_the_artifact_the_wheel_carries(self):
        self.image.save(self.root/"board.png")
        path = self.root/"documents"/"example.json"
        code = main(["read", str(self.root/"board.png"), "--checkpoint", "example",
                     "--out", str(path)])
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(code, exit_code(document))
        self.assertIn(document["decision"], {"needs_review", "unsupported"})
        self.assertEqual(document["schema_version"], "1.4")
        manifest = json.loads((example.EXAMPLE_DIRECTORY/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(document["model_id"], manifest["weights_sha256"])

    def test_the_cli_writes_one_document_and_reports_its_exit_code(self):
        self.image.save(self.root/"board.png")
        path = self.root/"documents"/"read.json"
        code = main(["read", str(self.root/"board.png"), "--checkpoint", str(self.root/"artifact"),
                     "--out", str(path)])
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn(code, {0, 3})
        self.assertIn(document["decision"], {"needs_review", "unsupported"})
        self.assertEqual(code, exit_code(document))
        self.assertEqual(document["runtime"]["image_size"], [160, 192])


if __name__ == "__main__":
    unittest.main()
