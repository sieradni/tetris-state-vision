"""The review console: registry-derived rows, a bound review record, and tamper refusals.

The console ships beside the tool, not inside it. These tests hold the three
contracts that keep it off the real-capture path: the worklist is the document's
`review.unresolved` cross-checked with the installed `REVIEW_TARGETS` /
`REVIEW_DENOMINATORS` registry (so changing the registry changes the rows and a
counted slot is never a row), a review record binds to the stored read and never
becomes a label, and a malformed or tampered record is refused rather than
repaired. The command-line validator refuses an exported pair the same way.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

import console  # noqa: E402  (the console's engine; stdlib at import time)
import review_record  # noqa: E402  (the console's schema; stdlib only)

HAS_TORCH = importlib.util.find_spec("torch") is not None
IMAGE = {"input": "board.png", "sha256": "a" * 64}
MODEL_ID = "0" * 64


def cell(occupied=None, semantic=None, visibility="hidden"):
    return {"occupied": occupied, "semantic": semantic, "visibility": visibility}


def fixture_document():
    """One synthetic read document: 198 unknown cells, two settled, six refused slots."""
    rows = [[cell() for _ in range(10)] for _ in range(20)]
    rows[0][0] = cell(True, "T", "visible")
    rows[0][1] = cell(False, None, "visible")
    document = {
        "tool": "tetris-state-vision", "tool_version": "0.5.11", "schema_version": "1.4",
        "model_id": MODEL_ID, "decision": "needs_review", "reason": "needs-review",
        "detail": None,
        "abstentions": {"board_cells": 200, "unknown_board_cells": 198,
                        "hidden_board_cells": 198, "untyped_occupied_cells": 0,
                        "active_unknown": True, "ghost_unknown": True,
                        "queue_visibility": "unknown", "queue_reported_slots": 0,
                        "queue_unknown_slots": 0, "hold_status": "unknown"},
        "solver": {"status": "not_requested"},
        "runtime": {"device": "cpu", "threads": 1, "latency_ms": 1.0,
                    "peak_rss_bytes": None, "image_size": [100, 200]},
        "state": {"board": {"rows": rows, "lattice": None},
                  "active": {"status": "unknown", "piece": None, "cells": []},
                  "ghost": {"status": "unknown", "piece": None, "cells": []},
                  "queue": {"items": [], "visibility": "unknown",
                            "end_observed": False, "start_observed": False},
                  "hold": {"status": "unknown", "piece": None},
                  "decision": "needs_review", "schema_version": "1.1",
                  "producer": "fixture", "model_id": MODEL_ID, "player": 0},
    }
    from tetris_vision import tool
    document["review"] = tool.review_contract(document)
    return document


def occupancy_entry(row=0, column=2, value=True):
    return {"abstention": "unknown_board_cells", "write": "board",
            "slot": "rows[*][*].occupied", "coordinates": {"row": row, "column": column},
            "value": value, "source": "reviewer"}


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class WorklistTests(unittest.TestCase):
    def test_the_rows_are_the_documents_review_contract(self):
        document = fixture_document()
        work = console.worklist(document, console.registry())
        self.assertEqual(work["mode"], "single")
        self.assertTrue(work["matches_contract"], work["contract_detail"])
        listed = [(row["abstention"], row["write"], row["slot"])
                  for row in document["review"]["unresolved"]]
        self.assertEqual([(row["abstention"], row["write"], row["slot"])
                          for row in work["rows"]], listed)
        self.assertEqual({row["abstention"] for row in work["rows"]},
                         {"unknown_board_cells", "hidden_board_cells", "active_unknown",
                          "ghost_unknown", "queue_visibility", "hold_status"})
        for row in work["rows"]:
            self.assertTrue(row["rule"] and row["write"] and row["slot"])
            self.assertEqual(row["recorded"], 0)

    def test_a_counted_slot_is_never_a_review_row(self):
        document = fixture_document()
        work = console.worklist(document, console.registry())
        rows = {row["abstention"] for row in work["rows"]}
        self.assertEqual(set(work["denominators"]), {"board_cells", "queue_reported_slots"})
        for name in work["denominators"]:
            self.assertNotIn(name, rows)
        self.assertNotIn("board_cells", [row["abstention"]
                                          for row in document["review"]["unresolved"]])

    def test_changing_the_registry_changes_the_rows(self):
        from tetris_vision import tool
        document = fixture_document()
        reduced = {name: spec for name, spec in tool.REVIEW_TARGETS.items()
                   if name != "hold_status"}
        with mock.patch.object(tool, "REVIEW_TARGETS", reduced):
            rows = console.worklist(document, console.registry())["rows"]
        self.assertNotIn("hold_status", {row["abstention"] for row in rows})
        self.assertEqual(len(rows), 5, "five of the seven targets are refused here")
        changed = {name: (dict(spec, rule="fixture rule")
                          if name == "unknown_board_cells" else spec)
                   for name, spec in tool.REVIEW_TARGETS.items()}
        with mock.patch.object(tool, "REVIEW_TARGETS", changed):
            rows = console.worklist(document, console.registry())["rows"]
        self.assertEqual(next(row for row in rows
                              if row["abstention"] == "unknown_board_cells")["rule"],
                         "fixture rule")
        with mock.patch.object(tool, "REVIEW_TARGETS", changed):
            self.assertFalse(console.worklist(document, console.registry())["matches_contract"])


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class ReviewRecordTests(unittest.TestCase):
    def setUp(self):
        self.document = fixture_document()
        self.read_bytes = json.dumps(self.document, indent=2).encode("utf-8")
        self.registry = console.registry()
        self.expected = review_record.expectations(
            self.read_bytes, self.document, self.registry, expected_images=[IMAGE])
        self.record = review_record.skeleton(
            tool_version="0.5.11", document_schema_version="1.4", model_id=MODEL_ID,
            document_sha256=review_record.digest(self.read_bytes),
            read_decision="needs_review", images=[IMAGE])
        self.valid = json.loads(json.dumps(self.record))
        self.valid["entries"] = [occupancy_entry()]

    def assertRefused(self, record):
        errors = review_record.validate(record, **self.expected)
        self.assertTrue(errors, "the record was accepted but must be refused")
        for error in errors:
            self.assertIsInstance(error, str)
        return errors

    def test_an_empty_record_is_valid_and_is_admissible(self):
        self.assertEqual(review_record.validate(self.record, **self.expected), [])
        self.assertIs(self.record["training_admissible"], True)
        self.assertEqual(self.record["status"], "needs-review")
        self.assertNotIn("score", self.record)
        self.assertEqual(set(self.record), review_record.RECORD_KEYS)

    def test_a_recorded_correction_is_valid_at_a_refused_cell(self):
        self.assertEqual(review_record.validate(self.valid, **self.expected), [])

    def test_a_status_valued_refusal_can_be_recorded(self):
        """The hold and the queue are status-valued; one entry each must be admitted."""
        work = console.worklist(self.document, self.registry)
        hold = next(row for row in work["rows"] if row["abstention"] == "hold_status")
        record = json.loads(json.dumps(self.record))
        record["entries"] = [{"abstention": "hold_status", "write": hold["write"],
                              "slot": hold["slot"], "coordinates": None,
                              "value": {"status": "empty", "piece": None},
                              "source": "reviewer"}]
        self.assertEqual(review_record.validate(record, **self.expected), [])

    def test_a_malformed_or_tampered_record_is_refused(self):
        mutations = {
            "training admissible": lambda record: record.update(training_admissible="yes"),
            "accepted status": lambda record: record.update(status="accepted"),
            "tampered binding": lambda record: record.update(document_sha256="b" * 64),
            "moved model": lambda record: record.update(model_id="c" * 64),
            "unknown field": lambda record: record.update(score=1.0),
            "foreign kind": lambda record: record.update(kind="label"),
            "missing field": lambda record: record.pop("images"),
            "foreign images": lambda record: record.update(
                images=[{"input": "board.png", "sha256": "d" * 64}]),
            "wrong decision": lambda record: record.update(read_decision="unsupported"),
            "counted slot": lambda record: record["entries"][0].update(
                abstention="board_cells", value=3),
            "non-reviewer source": lambda record: record["entries"][0].update(source="model"),
            "settled cell": lambda record: record["entries"][0].update(
                coordinates={"row": 0, "column": 0}),
            "wrong value type": lambda record: record["entries"][0].update(value=1),
            "unknown entry field": lambda record: record["entries"][0].update(confidence=0.9),
            "wrong write": lambda record: record["entries"][0].update(write="hold"),
            "duplicate entry": lambda record: record["entries"].append(
                dict(record["entries"][0])),
            "more than refused": lambda record: record["entries"].extend(
                [occupancy_entry(row=1, column=2 + index) for index in range(198)]),
        }
        for name, mutation in mutations.items():
            with self.subTest(mutation=name):
                record = json.loads(json.dumps(self.valid))
                mutation(record)
                self.assertRefused(record)

    def test_a_written_record_round_trips_and_a_malformed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "review.json"
            sha256 = review_record.write(path, self.valid, **self.expected)
            self.assertEqual(sha256, review_record.file_digest(path))
            self.assertEqual(review_record.load(path), self.valid)
            tampered = dict(self.valid, training_admissible="yes")
            before = path.read_bytes()
            with self.assertRaises(review_record.ReviewRecordInvalid):
                review_record.write(path, tampered, **self.expected)
            self.assertEqual(path.read_bytes(), before, "a refused write must not touch the file")
            corrupt = Path(scratch) / "corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            with self.assertRaises(review_record.ReviewRecordInvalid):
                review_record.load(corrupt)

    def test_the_command_line_validator_refuses_a_tampered_pair(self):
        with tempfile.TemporaryDirectory() as scratch:
            read = Path(scratch) / "read.json"
            read.write_bytes(self.read_bytes)
            review = Path(scratch) / "review.json"
            review.write_text(json.dumps(self.valid), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(review_record.main(["--read", str(read),
                                                     "--review", str(review)]), 0)
                review.write_text(json.dumps(dict(self.valid, training_admissible="yes")),
                                  encoding="utf-8")
                self.assertEqual(review_record.main(["--read", str(read),
                                                     "--review", str(review)]), 1)
                read.write_bytes(self.read_bytes + b"\n")
                review.write_text(json.dumps(self.valid), encoding="utf-8")
                self.assertEqual(review_record.main(["--read", str(read),
                                                     "--review", str(review)]), 1)


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class StoredReadTests(unittest.TestCase):
    def test_a_read_document_changed_on_disk_is_never_served_as_a_read(self):
        document = fixture_document()
        stored = json.dumps(document, indent=2).encode("utf-8")
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch) / "sessions" / ("0" * 16)
            directory.mkdir(parents=True)
            (directory / "read-1.json").write_bytes(stored + b"\n")
            meta = {"session_id": "0" * 16, "status": "ok", "images": [IMAGE],
                     "request": {"key": {}, "options": {"inputs": ["board.png"]}},
                     "checkpoint": {"model_id": MODEL_ID, "request": "example"},
                     "tool_version": "0.5.11", "schema_version": "1.4",
                     "current_run": 1,
                     "runs": [{"run": 1, "read": "read-1.json", "exit": 0,
                               "reason": "needs-review", "detail": None, "seconds": 1.0,
                               "receipt": None, "log": None,
                               "sha256": review_record.digest(stored)}]}
            (directory / "session.json").write_text(json.dumps(meta), encoding="utf-8")
            plan = {"session_id": "0" * 16, "directory": directory, "images": [IMAGE],
                    "checkpoint": meta["checkpoint"],
                    "options": meta["request"]["options"], "solver_hold": None,
                    "threads": 1, "extra": ""}
            payload = console.payload(plan, {"meta": meta, "cached": True},
                                      console.registry(), state_dir=Path(scratch))
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["outcome"]["reason"], "read-document-changed")


if __name__ == "__main__":
    unittest.main()
