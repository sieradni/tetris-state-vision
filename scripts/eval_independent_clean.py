"""Score the clean read on the independent held-out flywheel frames.

The fixture `data/real-clean-benchmark/independent-expected.json` was read from nine
screenshots that are not in this repository's manifest and were never used to tune the clean
parser.  The parser was frozen before the first run.  This script runs the shipped read path
(`tetris_vision.tool.read_image`) and records, per frame, whether board, queue, hold, active
and ghost were correct, plus a deterministic failure taxonomy.

No threshold, weight or per-frame override is set here: the script only reads the pipeline's
own output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from tetris_vision.runtime import ImageParser
from tetris_vision.tool import read_image

DEFAULT_FIXTURE = ROOT / "data" / "real-clean-benchmark" / "independent-expected.json"
DEFAULT_CHECKPOINT = ROOT / "src" / "tetris_vision" / "example-checkpoint"


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truth_board(frame):
    rows = frame["board_rows_bottom_first"]
    return [[rows[r][c] in "#G" for c in range(10)] for r in range(20)]


def cell_pieces(cells):
    return {(int(c), int(r)) for c, r in cells}


def piece_of(entry):
    if not isinstance(entry, dict):
        return None
    if entry.get("status") != "observed":
        return None
    return entry.get("piece")


def queue_pieces(document):
    items = document["state"]["queue"].get("items", [])
    return [item.get("piece") if item.get("status") == "observed" else None for item in items]


def corner_error(document, board_rect):
    """Mean nearest-corner displacement between reported and metadata lattice, in cells."""
    reported = document["state"]["board"].get("lattice")
    if not reported or not board_rect:
        return None
    x, y, w, h = board_rect
    true_origin = (x, y + h)
    true_u = w / 10.0
    true_v = -h / 20.0
    pitch = abs(true_u)
    true_corners = [(true_origin[0] + c * true_u, true_origin[1] + r * true_v)
                    for c in (0, 10) for r in (0, 20)]
    o = reported["origin"]
    u = reported["u"][0]
    v = reported["v"][1]
    got = [(o[0] + c * u, o[1] + r * v) for c in (0, 10) for r in (0, 20)]
    distances = [min(((gx - tx) ** 2 + (gy - ty) ** 2) ** 0.5 for tx, ty in true_corners) / pitch
                 for gx, gy in got]
    return sum(distances) / len(distances)


def score_board(frame, document):
    truth = truth_board(frame)
    rows = document["state"]["board"]["rows"]
    occluded = {tuple(cell) for cell in frame.get("occluded_cells", [])}
    tp = fp = fn = tn = refused = 0
    visible_tp = visible_fp = visible_fn = visible_tn = 0
    false_positive_cells = []
    false_negative_cells = []
    refused_cells = []
    occluded_errors = []
    cell_rows = []
    for r in range(20):
        line = []
        for c in range(10):
            value = rows[r][c]["occupied"]
            if value is None:
                refused += 1
                refused_cells.append([c, r])
            predicted = bool(value) if value is not None else False
            expected = truth[r][c]
            if expected and predicted:
                tp += 1
            elif expected and not predicted:
                fn += 1
                false_negative_cells.append([c, r])
            elif not expected and predicted:
                fp += 1
                false_positive_cells.append([c, r])
            else:
                tn += 1
            if (c, r) not in occluded:
                if expected and predicted:
                    visible_tp += 1
                elif expected and not predicted:
                    visible_fn += 1
                elif not expected and predicted:
                    visible_fp += 1
                else:
                    visible_tn += 1
            if (expected != predicted or value is None) and (c, r) in occluded:
                occluded_errors.append([c, r])
            line.append("?" if value is None else ("#" if predicted else "."))
        cell_rows.append("".join(line))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total_truth = sum(sum(row) for row in truth)
    visible_total = 200 - len(occluded)
    visible_correct = visible_tp + visible_tn
    visible_truth = sum(sum(row) for row in truth) - sum(
        1 for c, r in occluded if truth[r][c])
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "refused_cells": refused,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": (tp + tn) / 200.0,
        "exact": tp == total_truth and fp == 0 and fn == 0 and refused == 0,
        "visible_cells": visible_total,
        "visible_correct": visible_correct,
        "visible_accuracy": visible_correct / visible_total if visible_total else 1.0,
        "visible_exact": visible_tp == visible_truth and visible_fp == 0 and visible_fn == 0
            and not any(tuple(cell) not in occluded for cell in refused_cells),
        "false_positive_cells": false_positive_cells,
        "false_negative_cells": false_negative_cells,
        "refused_cells_list": refused_cells,
        "occluded_cells": sorted([list(cell) for cell in occluded]),
        "occluded_errors": occluded_errors,
        "predicted_rows_bottom_first": cell_rows,
    }


def score_piece_field(expected, document, key):
    predicted = document["state"][key]
    piece = piece_of(predicted)
    expected_piece = expected.get("piece")
    expected_cells = cell_pieces(expected.get("cells", []))
    predicted_cells = cell_pieces(predicted.get("cells", [])) if piece else set()
    if expected_piece is None:
        return {"scored": True, "expected": None, "predicted": piece,
                "identity": piece is None, "cells": piece is None,
                "exact": piece is None, "expected_cells": [], "predicted_cells": sorted(predicted_cells)}
    identity = piece == expected_piece
    cells = predicted_cells == expected_cells
    return {"scored": True, "expected": expected_piece, "predicted": piece,
            "identity": identity, "cells": cells, "exact": bool(identity and cells),
            "expected_cells": sorted(expected_cells), "predicted_cells": sorted(predicted_cells)}


def score_frame(frame, document):
    board = score_board(frame, document)
    queue_expected = frame["queue"]
    queue_predicted = queue_pieces(document)
    slots = [bool(i < len(queue_predicted) and queue_predicted[i] == piece)
             for i, piece in enumerate(queue_expected)]
    queue_exact = bool(len(queue_predicted) == len(queue_expected) and all(slots))
    hold_expected = frame["hold"]
    hold_entry = document["state"]["hold"]
    hold_predicted = hold_entry.get("piece") if hold_entry.get("status") == "observed" else None
    if hold_expected == "empty":
        hold_exact = hold_entry.get("status") == "empty"
    else:
        hold_exact = hold_entry.get("status") == "observed" and hold_predicted == hold_expected
    record = {
        "sample_id": frame["sample_id"],
        "client_family": frame["client_family"],
        "confidence": document.get("confidence"),
        "frame_error_cells": corner_error(document, frame.get("board_rect")),
        "board": board,
        "queue": {"expected": queue_expected, "predicted": queue_predicted,
                  "slots": slots, "slot_accuracy": sum(slots) / len(slots) if slots else 0.0,
                  "exact": queue_exact,
                  "status": document["state"]["queue"].get("visibility")},
        "hold": {"expected": hold_expected, "predicted": hold_predicted,
                 "status": hold_entry.get("status"), "exact": bool(hold_exact)},
        "active": score_piece_field(frame["active"], document, "active"),
        "ghost": score_piece_field(frame["ghost"], document, "ghost"),
    }
    failures = []
    if board["fp"]:
        failures.append("board_false_positive")
    if board["fn"]:
        failures.append("board_false_negative")
    if board["refused_cells"]:
        failures.append("board_refused")
    if board["occluded_errors"]:
        failures.append("board_occluded_cell_error")
    if len(queue_predicted) != len(queue_expected):
        failures.append("queue_length")
    if any(not slot for slot in slots):
        failures.append("queue_piece")
    if not hold_exact:
        if hold_expected == "empty" or hold_entry.get("status") != "observed":
            failures.append("hold_status")
        else:
            failures.append("hold_piece")
    if not record["active"]["identity"]:
        failures.append("active_identity")
    if not record["active"]["cells"]:
        failures.append("active_cells")
    if not record["ghost"]["identity"]:
        failures.append("ghost_identity")
    if not record["ghost"]["cells"]:
        failures.append("ghost_cells")
    record["failures"] = failures
    record["exact"] = bool(board["exact"] and queue_exact and hold_exact
                           and record["active"]["exact"] and record["ghost"]["exact"])
    if not record["exact"]:
        record["failures"].append("frame_inexact")
    return record


def aggregate(records):
    tp = sum(r["board"]["tp"] for r in records)
    fp = sum(r["board"]["fp"] for r in records)
    fn = sum(r["board"]["fn"] for r in records)
    tn = sum(r["board"]["tn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    slots = [slot for r in records for slot in r["queue"]["slots"]]
    visible_cells = sum(r["board"]["visible_cells"] for r in records)
    visible_correct = sum(r["board"].get("visible_correct", 0) for r in records)
    summary = {
        "frames": len(records),
        "exact_frames": sum(1 for r in records if r["exact"]),
        "exact_rate": sum(1 for r in records if r["exact"]) / len(records),
        "board": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / (200.0 * len(records)),
            "exact_boards": sum(1 for r in records if r["board"]["exact"]),
            "exact_rate": sum(1 for r in records if r["board"]["exact"]) / len(records),
            "visible_accuracy": visible_correct / visible_cells if visible_cells else 1.0,
            "visible_exact_boards": sum(1 for r in records if r["board"]["visible_exact"]),
            "refused_cells": sum(r["board"]["refused_cells"] for r in records),
        },
        "queue": {
            "slot_accuracy": sum(slots) / len(slots) if slots else 0.0,
            "exact_boards": sum(1 for r in records if r["queue"]["exact"]),
            "exact_rate": sum(1 for r in records if r["queue"]["exact"]) / len(records),
        },
        "hold": {
            "exact_boards": sum(1 for r in records if r["hold"]["exact"]),
            "exact_rate": sum(1 for r in records if r["hold"]["exact"]) / len(records),
        },
        "active": {
            "scored_boards": len(records),
            "identity_rate": sum(1 for r in records if r["active"]["identity"]) / len(records),
            "cells_rate": sum(1 for r in records if r["active"]["cells"]) / len(records),
            "exact_rate": sum(1 for r in records if r["active"]["exact"]) / len(records),
        },
        "ghost": {
            "scored_boards": len(records),
            "identity_rate": sum(1 for r in records if r["ghost"]["identity"]) / len(records),
            "cells_rate": sum(1 for r in records if r["ghost"]["cells"]) / len(records),
            "exact_rate": sum(1 for r in records if r["ghost"]["exact"]) / len(records),
        },
        "frame": {
            "mean_error_cells": (sum(r["frame_error_cells"] for r in records
                                     if r["frame_error_cells"] is not None)
                                 / max(1, sum(1 for r in records if r["frame_error_cells"] is not None))),
            "registered": sum(1 for r in records if r["frame_error_cells"] is not None),
        },
    }
    taxonomy = {}
    for record in records:
        for failure in record["failures"]:
            entry = taxonomy.setdefault(failure, {"frames": 0, "sample_ids": []})
            entry["frames"] += 1
            entry["sample_ids"].append(record["sample_id"])
    conf_rows = [(record, record.get("confidence")) for record in records if record.get("confidence")]
    if conf_rows:
        verdicts = {}
        for record, confidence in conf_rows:
            verdict = confidence.get("verdict")
            entry = verdicts.setdefault(verdict, {"frames": 0, "exact": 0, "sample_ids": []})
            entry["frames"] += 1
            entry["exact"] += int(bool(record["exact"]))
            entry["sample_ids"].append(record["sample_id"])
        inside = [(record, confidence) for record, confidence in conf_rows
                  if confidence.get("in_envelope")]
        summary["confidence"] = {
            "frames": len(conf_rows),
            "verdicts": verdicts,
            "in_envelope": len(inside),
            "in_envelope_exact": sum(1 for record, _ in inside if record["exact"]),
            "false_confident": [record["sample_id"] for record, _ in inside if not record["exact"]],
            "uncertain": sum(1 for _, c in conf_rows if c.get("verdict") == "uncertain"),
            "refused": sum(1 for _, c in conf_rows if c.get("verdict") == "refused"),
            "mean_confidence_in_envelope": (sum(float(c.get("confidence", 0.0)) for _, c in inside)
                                            / max(1, len(inside))),
        }
    return summary, taxonomy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--label-corrections", action="store_true",
                        help="move the landing marks named by label-corrections-r1 to the ghost")
    arguments = parser.parse_args(argv)

    fixture = json.loads(arguments.fixture.read_text(encoding="utf-8"))
    image_root = arguments.image_root
    if image_root is None:
        image_root = Path(fixture["image_root"])
        if not image_root.is_absolute():
            image_root = ROOT / image_root
    read = ImageParser.from_checkpoint(arguments.checkpoint)
    started = time.perf_counter()
    records = []
    corrections = {}
    if arguments.label_corrections:
        import audit_ghost_labels
        corrections = audit_ghost_labels.load_corrections()
    name = arguments.fixture.name.removesuffix("-expected.json")
    for frame in fixture["frames"]:
        if corrections:
            frame = audit_ghost_labels.corrected(name, frame, corrections)
        image = Image.open(image_root / frame["image"]).convert("RGB")
        try:
            document = read_image(read, image, threads=1)
            record = score_frame(frame, document)
        except Exception as error:  # record a parser failure rather than hiding it
            record = {
                "sample_id": frame["sample_id"],
                "client_family": frame["client_family"],
                "frame_error_cells": None,
                "board": {"exact": False, "visible_exact": False, "visible_cells": 200,
                          "visible_accuracy": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                          "refused_cells": 0, "false_positive_cells": [],
                          "false_negative_cells": [], "refused_cells_list": [],
                          "occluded_cells": frame.get("occluded_cells", []),
                          "occluded_errors": [], "predicted_rows_bottom_first": []},
                "queue": {"expected": frame["queue"], "predicted": [], "slots": [],
                          "slot_accuracy": 0.0, "exact": False, "status": "error"},
                "hold": {"expected": frame["hold"], "predicted": None,
                         "status": "error", "exact": False},
                "active": {"scored": True, "expected": frame["active"].get("piece"),
                           "predicted": None, "identity": False, "cells": False,
                           "exact": False, "expected_cells": frame["active"].get("cells", []),
                           "predicted_cells": []},
                "ghost": {"scored": True, "expected": frame["ghost"].get("piece"),
                          "predicted": None, "identity": False, "cells": False,
                          "exact": False, "expected_cells": frame["ghost"].get("cells", []),
                          "predicted_cells": []},
                "failures": ["parser_error"],
                "exact": False,
                "parser_error": f"{type(error).__name__}: {error}",
            }
        records.append(record)
        if not arguments.quiet:
            print(f"{record['sample_id']} exact {record['exact']} "
                  f"board {record['board']['exact']} queue {record['queue']['exact']} "
                  f"hold {record['hold']['exact']} active {record['active']['exact']} "
                  f"ghost {record['ghost']['exact']} failures {record['failures']}")
    summary, taxonomy = aggregate(records)
    report = {
        "format": "real-clean-independent-report-1",
        "git": git_state(),
        "fixture": str(arguments.fixture.relative_to(ROOT)) if arguments.fixture.is_relative_to(ROOT) else str(arguments.fixture),
        "fixture_sha256": sha256(arguments.fixture),
        "label_corrections": bool(corrections),
        "frozen_parser": fixture.get("frozen_parser"),
        "current_parser": {
            "clean_py_sha256": sha256(ROOT / "src" / "tetris_vision" / "clean.py"),
            "checkpoint": str(arguments.checkpoint.relative_to(ROOT)) if arguments.checkpoint.is_relative_to(ROOT) else str(arguments.checkpoint),
        },
        "image_root": str(image_root),
        "seconds": round(time.perf_counter() - started, 3),
        "summary": summary,
        "failure_taxonomy": taxonomy,
        "frames": records,
    }
    print(json.dumps(summary, indent=1))
    print(json.dumps(taxonomy, indent=1))
    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
