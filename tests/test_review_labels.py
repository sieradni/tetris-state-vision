"""The reviewer-label channel binds only what its record names and only to its own read."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import review_labels


def read_document(model_id="a" * 64):
    return {"tool": "tetris-state-vision", "schema_version": "1.4",
            "model_id": model_id, "decision": "needs_review",
            "review": {"status": "required", "unresolved": []}}


def entry(row=0, column=3, value=True, abstention="unknown_board_cells",
          slot="rows[*][*].occupied", source="reviewer"):
    return {"abstention": abstention, "write": "board", "slot": slot,
            "coordinates": {"row": row, "column": column}, "value": value,
            "source": source}


def session(root, name, entries, admissible=True, model_id="a" * 64):
    directory = Path(root) / "sessions" / name
    directory.mkdir(parents=True)
    read = read_document(model_id)
    text = json.dumps(read, sort_keys=True)
    (directory / "read-1.json").write_text(text, encoding="utf-8")
    record = {"schema": "1.0", "kind": "review-record", "tool": "tetris-state-vision",
              "tool_version": "0.5.11", "document_schema_version": "1.4",
              "model_id": model_id, "image_sha256": ["b" * 64],
              "document_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "read_decision": "needs_review", "training_admissible": admissible,
              "status": "needs-review", "rule": "recorded by a person",
              "images": [{"input": "board.png", "sha256": "b" * 64}],
              "entries": list(entries)}
    (directory / "review.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


class ReviewLabelTests(unittest.TestCase):
    def test_an_admissible_record_emits_only_the_cells_it_names(self):
        with tempfile.TemporaryDirectory() as scratch:
            session(scratch, "one", [entry(0, 3, True), entry(2, 5, False)])
            report = review_labels.census(scratch)
            self.assertEqual(report["admissible"], 1)
            self.assertEqual(report["boards"], 1)
            self.assertEqual(report["cells"], 2)
            self.assertEqual([row["cell"] for row in report["rows"]],
                             [{"row": 0, "column": 3}, {"row": 2, "column": 5}])
            self.assertEqual([row["occupied"] for row in report["rows"]], [True, False])

    def test_a_row_is_bound_to_the_read_it_hash_matches(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = session(scratch, "one", [entry()])
            report = review_labels.census(scratch)
            record = json.loads((directory / "review.json").read_text(encoding="utf-8"))
            row = report["rows"][0]
            self.assertEqual(row["document_sha256"], record["document_sha256"])
            self.assertEqual(row["model_id"], record["model_id"])
            self.assertEqual(Path(row["read"]).name, "read-1.json")

    def test_an_opted_out_record_is_counted_and_not_used(self):
        with tempfile.TemporaryDirectory() as scratch:
            session(scratch, "one", [entry()], admissible=False)
            report = review_labels.census(scratch)
            self.assertEqual(report["admissible"], 0)
            self.assertEqual(report["opted_out"], 1)
            self.assertEqual(report["cells"], 0)
            self.assertEqual(report["rows"], [])

    def test_a_record_that_does_not_bind_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = session(scratch, "one", [entry()])
            record = json.loads((directory / "review.json").read_text(encoding="utf-8"))
            record["document_sha256"] = "c" * 64
            (directory / "review.json").write_text(json.dumps(record), encoding="utf-8")
            report = review_labels.census(scratch)
            self.assertEqual(report["cells"], 0)
            self.assertEqual([refusal["session"] for refusal in report["refused"]], ["one"])

    def test_only_the_occupancy_slot_becomes_supervision(self):
        with tempfile.TemporaryDirectory() as scratch:
            session(scratch, "one", [entry(),
                                     entry(abstention="hidden_board_cells",
                                           slot="rows[*][*].visibility", value="hidden")])
            report = review_labels.census(scratch)
            self.assertEqual(report["cells"], 1)
            self.assertEqual(report["rows"][0]["cell"], {"row": 0, "column": 3})

    def test_a_record_without_the_kind_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = session(scratch, "one", [entry()])
            record = json.loads((directory / "review.json").read_text(encoding="utf-8"))
            record["kind"] = "label"
            (directory / "review.json").write_text(json.dumps(record), encoding="utf-8")
            report = review_labels.census(scratch)
            self.assertEqual(report["records"], 0)
            self.assertEqual(report["cells"], 0)


if __name__ == "__main__":
    unittest.main()
