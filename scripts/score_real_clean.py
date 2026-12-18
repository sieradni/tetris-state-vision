"""Score the read pipeline on clean, unrotated real screenshots against agent-read truth.

The expected output lives in `data/real-clean-benchmark/expected.json`; every value there was
read from the screenshot by the agent (see its `provenance` block).  This script is the
reproducible scorer.  It runs the shipped read document path (`tetris_vision.tool.read_image`)
for each frame and reports per-field accuracy, plus the diagnostic read at the owner's granted
lattice so frame localisation and cell reading can be told apart.

Fields scored: locked board cells (including floating cells and garbage), queue, hold, active
piece and ghost.  A cell refusal (`occupied: None`) counts as an error; an unobserved or untyped
piece never matches.  No threshold, weight or frame override is set here: the script only reads
the pipeline's own output.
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
from tetris_vision.state import Lattice
from tetris_vision.tool import read_image

DEFAULT_FIXTURE = ROOT / "data" / "real-clean-benchmark" / "expected.json"
DEFAULT_MANIFEST = ROOT / "data" / "real-pilot-drafts" / "manifest.jsonl"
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


def document_board(document):
    rows = document["state"]["board"]["rows"]
    return [[rows[r][c]["occupied"] for c in range(10)] for r in range(20)]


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


def corner_error(document, true_lattice):
    """Mean nearest-corner displacement between the reported and true lattice, in true cells."""
    reported = document["state"]["board"].get("lattice")
    if not reported:
        return None
    true_origin = true_lattice["origin"]
    true_u = true_lattice["u"][0]
    true_v = true_lattice["v"][1]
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
    tp = fp = fn = tn = refused = 0
    cell_rows = []
    for r in range(20):
        line = []
        for c in range(10):
            value = rows[r][c]["occupied"]
            if value is None:
                refused += 1
            predicted = bool(value) if value is not None else False
            expected = truth[r][c]
            if expected and predicted:
                tp += 1
            elif expected and not predicted:
                fn += 1
            elif not expected and predicted:
                fp += 1
            else:
                tn += 1
            line.append("?" if value is None else ("#" if predicted else "."))
        cell_rows.append("".join(line))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    floating = [tuple(cell) for cell in frame.get("floating_cells", [])]
    garbage = [tuple(cell) for cell in frame.get("garbage_cells", [])]
    floating_hits = sum(1 for c, r in floating if rows[r][c]["occupied"] is True)
    garbage_hits = sum(1 for c, r in garbage if rows[r][c]["occupied"] is True)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "refused_cells": refused,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": (tp + tn) / 200.0,
        "exact": tp == sum(sum(row) for row in truth) and fp == 0 and fn == 0,
        "floating_cells": len(floating), "floating_hits": floating_hits,
        "garbage_cells": len(garbage), "garbage_hits": garbage_hits,
        "predicted_rows_bottom_first": cell_rows,
    }


def score_piece_field(expected, document, key):
    """Score active or ghost: identity, cell set and joint exact, or absence when expected null."""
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
    if expected_piece is not None and expected.get("clipped") and len(expected_cells) < 4:
        # The fixture records only cells inside the screenshot; the read may report those
        # visible cells alone (a valid partial footprint) or complete them to four cells.
        cells = (expected_cells <= predicted_cells
                 and len(predicted_cells) in (len(expected_cells), 4))
    else:
        cells = predicted_cells == expected_cells
    return {"scored": True, "expected": expected_piece, "predicted": piece,
            "identity": identity, "cells": cells, "exact": bool(identity and cells),
            "expected_cells": sorted(expected_cells), "predicted_cells": sorted(predicted_cells)}


def score_frame(frame, document, annotation, granted_document=None):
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
        "frame_error_cells": (corner_error(document, annotation["board"]["lattice"])
                              if annotation["board"].get("lattice") else None),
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
    if granted_document is not None:
        granted_board = score_board(frame, granted_document)
        record["granted_frame"] = {
            "frame_error_cells": corner_error(granted_document, annotation["board"]["lattice"]),
            "board_f1": granted_board["f1"],
            "board_accuracy": granted_board["accuracy"],
            "board_exact": granted_board["exact"],
            "floating_hits": granted_board["floating_hits"],
            "garbage_hits": granted_board["garbage_hits"],
            "queue": queue_pieces(granted_document),
            "hold": granted_document["state"]["hold"].get("piece"),
            "active": piece_of(granted_document["state"]["active"]),
            "ghost": piece_of(granted_document["state"]["ghost"]),
            "predicted_rows_bottom_first": granted_board["predicted_rows_bottom_first"],
        }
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
    floating_total = sum(r["board"]["floating_cells"] for r in records)
    floating_hits = sum(r["board"]["floating_hits"] for r in records)
    garbage_total = sum(r["board"]["garbage_cells"] for r in records)
    garbage_hits = sum(r["board"]["garbage_hits"] for r in records)
    active_scored = [r for r in records if r["active"]["scored"]]
    ghost_scored = [r for r in records if r["ghost"]["scored"]]
    errors = [r["frame_error_cells"] for r in records if r["frame_error_cells"] is not None]
    summary = {
        "frames": len(records),
        "board": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / (200.0 * len(records)),
            "exact_boards": sum(1 for r in records if r["board"]["exact"]),
            "exact_rate": sum(1 for r in records if r["board"]["exact"]) / len(records),
            "refused_cells": sum(r["board"]["refused_cells"] for r in records),
            "floating_recall": floating_hits / floating_total if floating_total else None,
            "garbage_recall": garbage_hits / garbage_total if garbage_total else None,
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
            "scored_boards": len(active_scored),
            "identity_rate": sum(1 for r in active_scored if r["active"]["identity"]) / len(active_scored),
            "cells_rate": sum(1 for r in active_scored if r["active"]["cells"]) / len(active_scored),
            "exact_rate": sum(1 for r in active_scored if r["active"]["exact"]) / len(active_scored),
        },
        "ghost": {
            "scored_boards": len(ghost_scored),
            "identity_rate": sum(1 for r in ghost_scored if r["ghost"]["identity"]) / len(ghost_scored),
            "cells_rate": sum(1 for r in ghost_scored if r["ghost"]["cells"]) / len(ghost_scored),
            "exact_rate": sum(1 for r in ghost_scored if r["ghost"]["exact"]) / len(ghost_scored),
        },
        "frame": {
            "mean_error_cells": sum(errors) / len(errors) if errors else None,
            "registered": len(errors),
        },
    }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--no-granted", action="store_true",
                        help="skip the diagnostic read at the owner's granted lattice")
    parser.add_argument("--learned-only", action="store_true",
                        help="disable the structural clean read to reproduce the learned-read baseline")
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    fixture = json.loads(arguments.fixture.read_text(encoding="utf-8"))
    header, manifest = {}, {}
    if arguments.manifest.is_file():
        lines = arguments.manifest.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        for line in lines[1:]:
            row = json.loads(line)
            manifest[row["sample_id"]] = row
    image_root = (arguments.image_root or Path(header["image_root"])
                  if arguments.image_root or "image_root" in header
                  else Path(fixture["image_root"]))
    annotation_dirs = []
    if "annotation_root" in header:
        annotation_dirs.append(Path(header["annotation_root"]))
    if fixture.get("annotation_root"):
        fixture_annotations = Path(fixture["annotation_root"])
        if not fixture_annotations.is_absolute():
            fixture_annotations = ROOT / fixture_annotations
        annotation_dirs.append(fixture_annotations)
    annotation_dirs.append(arguments.fixture.parent / "annotations")

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    if arguments.learned_only:
        read.clean_read = False
    started = time.perf_counter()
    records = []
    for frame in fixture["frames"]:
        sample_id = frame["sample_id"]
        row = manifest.get(sample_id, {})
        image_name = row.get("image") or frame["image"]
        annotation_name = row.get("annotation") or (sample_id + ".json")
        annotation_path = None
        for directory in annotation_dirs:
            for candidate in (directory / annotation_name, directory / (sample_id + ".json")):
                if candidate.is_file():
                    annotation_path = candidate
                    break
            if annotation_path is not None:
                break
        annotation = (json.loads(annotation_path.read_text(encoding="utf-8"))
                      if annotation_path is not None else {"board": {"lattice": None}})
        image = Image.open(image_root / image_name).convert("RGB")
        document = read_image(read, image, threads=1)
        granted_document = None
        lattice = annotation["board"].get("lattice")
        if not arguments.no_granted and lattice:
            granted_state = read.parse_image(
                image, lattice=Lattice(tuple(lattice["origin"]), tuple(lattice["u"]), tuple(lattice["v"])))
            granted_document = {"state": json.loads(granted_state.to_json())}
        records.append(score_frame(frame, document, annotation, granted_document))
        if not arguments.quiet:
            record = records[-1]
            print(f"{sample_id} board F1 {record['board']['f1']:.3f} "
                  f"exact {record['board']['exact']} frame_err {record['frame_error_cells']:.2f} "
                  f"queue {record['queue']['slot_accuracy']:.2f} hold {record['hold']['exact']} "
                  f"active {record['active']['exact']} ghost {record['ghost']['exact']}")
    summary = aggregate(records)
    report = {
        "format": "real-clean-accuracy-1",
        "git": git_state(),
        "fixture": str(arguments.fixture.relative_to(ROOT)) if arguments.fixture.is_relative_to(ROOT) else str(arguments.fixture),
        "fixture_sha256": sha256(arguments.fixture),
        "checkpoint": str(arguments.checkpoint.relative_to(ROOT)) if arguments.checkpoint.is_relative_to(ROOT) else str(arguments.checkpoint),
        "image_root": str(image_root),
        "seconds": round(time.perf_counter() - started, 3),
        "summary": summary,
        "frames": records,
    }
    print(json.dumps(summary, indent=1))
    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
