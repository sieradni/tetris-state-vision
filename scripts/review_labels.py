#!/usr/bin/env python
"""The reviewer-label channel: admissible review records, bound to their read, as rows.

A record marked `training_admissible: true` is supervision for exactly the cells it
names (AGENTS.md rule 1). This tool binds every such record to the read whose stored
bytes hash to the record's `document_sha256`, re-hashing the file itself, and emits one
row per recorded occupancy cell. It never writes into a read document, never fills a
cell its record does not name, and refuses a record that does not bind.

Usage:
  review_labels.py --state-dir runs/viewer --out runs/review-labels.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "viewer"))

import review_record  # noqa: E402

OCCUPANCY_SLOT = "rows[*][*].occupied"
OCCUPANCY_ABSTENTION = "unknown_board_cells"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_documents(session_dir):
    return sorted(Path(session_dir).glob("read-*.json"))


def bind(record, session_dir):
    """The stored read whose bytes hash to the record's binding, or `None`."""
    wanted = record.get("document_sha256")
    for path in read_documents(session_dir):
        if digest(path) == wanted:
            return path
    return None


def rows_from_record(record, session_dir, session_id):
    """The supervision rows a record stands for, or `None` when it does not bind."""
    path = bind(record, session_dir)
    if path is None:
        return None
    read = json.loads(path.read_text(encoding="utf-8"))
    if read.get("model_id") != record.get("model_id"):
        return None
    rows = []
    for entry in record.get("entries") or []:
        if entry.get("source") != "reviewer":
            continue
        if entry.get("abstention") != OCCUPANCY_ABSTENTION:
            continue
        if entry.get("slot") != OCCUPANCY_SLOT:
            continue
        coordinates = entry.get("coordinates") or {}
        row, column = coordinates.get("row"), coordinates.get("column")
        if not isinstance(row, int) or not isinstance(column, int):
            continue
        rows.append({"session": session_id, "read": str(path),
                     "document_sha256": record["document_sha256"],
                     "model_id": record.get("model_id"),
                     "cell": {"row": row, "column": column},
                     "occupied": entry.get("value"), "source": "reviewer"})
    return rows


def census(state_dir):
    """What the state directory offers the channel: admissible boards, cells and the demand."""
    report = {"sessions": 0, "records": 0, "admissible": 0, "opted_out": 0,
              "refused": [], "boards": 0, "cells": 0, "rows": [],
              "reads": 0, "review_blocks": 0, "board_cells": [], "unknown_cells": []}
    for session in sorted(Path(state_dir, "sessions").glob("*")):
        for path in read_documents(session):
            report["reads"] += 1
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if document.get("decision") != "needs_review":
                continue
            report["review_blocks"] += 1
            counts = document.get("abstentions") or {}
            for name, field in (("board_cells", "board_cells"),
                                ("unknown_cells", "unknown_board_cells")):
                if isinstance(counts.get(field), int):
                    report[name].append(counts[field])
        path = session / "review.json"
        if not path.is_file():
            continue
        report["sessions"] += 1
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            report["refused"].append({"session": session.name,
                                      "error": f"not JSON: {error}"})
            continue
        if not isinstance(record, dict) or record.get("kind") != review_record.KIND:
            report["refused"].append({"session": session.name,
                                      "error": "not a review record"})
            continue
        report["records"] += 1
        if record.get("training_admissible") is not True:
            report["opted_out"] += 1
            continue
        report["admissible"] += 1
        rows = rows_from_record(record, session, session.name)
        if rows is None:
            report["refused"].append({"session": session.name,
                                      "error": "the record does not bind to a stored read"})
            continue
        report["boards"] += 1
        report["cells"] += len(rows)
        report["rows"].extend(rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", default="runs/viewer",
                        help="the console's state directory")
    parser.add_argument("--out", help="write the supervision rows here, one JSON per line")
    parser.add_argument("--json", action="store_true", help="print the census as JSON")
    arguments = parser.parse_args(argv)
    report = census(arguments.state_dir)
    if arguments.out:
        destination = Path(arguments.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "w", encoding="utf-8") as handle:
            for row in report["rows"]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        report["out"] = str(destination)
    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"records {report['records']} · admissible {report['admissible']} ·"
              f" opted out {report['opted_out']}")
        print(f"boards {report['boards']} · cells {report['cells']}")
        print(f"reads {report['reads']} · review blocks {report['review_blocks']} ·"
              f" board cells {sorted(set(report['board_cells']))} ·"
              f" unknown cells {sorted(set(report['unknown_cells']))}")
        for refusal in report["refused"]:
            print(f"refused {refusal['session']}: {refusal['error']}")
        if report["cells"] == 0:
            print("exp126-insufficient-labels: no admissible reviewed cell to"
                  " supervise from, so no fit is admitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
