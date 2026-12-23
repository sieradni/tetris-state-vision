"""Score the shipped six-field clean read on frozen agent-read real screenshots.

This is the deterministic scorecard for the repository-local real-screenshot
fixtures.  It runs the shipped read path (`tetris_vision.tool.read_image` with
`ImageParser.from_checkpoint`) and reports board occupancy (including floating
and garbage cells), queue, hold, active piece and ghost separately, with a
per-frame failure taxonomy and confidence-envelope summary.

No threshold, weight or per-frame override is set here.  EXP-227 is a
synthetic board-only pipeline with no saved weights and no queue/hold/active/
ghost heads; it is not the pipeline scored here.  The shipped full read path is
the leading six-field pipeline.

Fixtures whose images live outside the repository (expected, heldout, corpus,
cluster), derived/degraded fixtures (calibration, holdout, robustness) and the
typed piece-types fixture are outside this population.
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

import audit_ghost_labels

from tetris_vision.runtime import ImageParser
from tetris_vision.tool import read_image

DEFAULT_CHECKPOINT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
BENCHMARK_DIR = ROOT / "data" / "real-clean-benchmark"

# Fixed order.  Each fixture is repo-local and agent-read.
FIXTURES = (
    {"name": "independent", "file": "independent-expected.json", "tier": "clean-png"},
    {"name": "independent-r2", "file": "independent-r2-expected.json", "tier": "clean-png"},
    {"name": "independent-r3", "file": "independent-r3-expected.json", "tier": "clean-png"},
    {"name": "video-match-r1", "file": "video-match-r1-expected.json", "tier": "video-match"},
    {"name": "video-match-r2", "file": "video-match-r2-expected.json", "tier": "video-match"},
    {"name": "video-match-r3", "file": "video-match-r3-expected.json", "tier": "video-match"},
    {"name": "video-varied-r1", "file": "video-varied-r1-expected.json", "tier": "video-varied"},
    {"name": "event-r2", "file": "event-r2-expected.json", "tier": "event-diagram"},
    {"name": "diagram-r1", "file": "diagram-r1-expected.json", "tier": "event-diagram"},
)
VARIED_TIER_POOL = {"clear-video": "video-clear", "wild-video": "video-wild"}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def git_blob_sha256(relative_path: str, head: str | None) -> str | None:
    if not head:
        return None
    result = subprocess.run(["git", "show", f"{head}:{relative_path}"], cwd=ROOT, capture_output=True)
    return hashlib.sha256(result.stdout).hexdigest() if result.returncode == 0 else None


def checkpoint_identity(checkpoint: Path, read):
    checkpoint_path = checkpoint.resolve()
    manifest_path = checkpoint_path / "manifest.json"
    weights_path = checkpoint_path / "weights.pt"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest.get("config")
    config_sha = (hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                  if isinstance(config, dict) else None)
    weights_sha = sha256(weights_path)
    declared = manifest.get("weights_sha256")
    parser_model_id = (read.record.get("weights_sha256")
                       if isinstance(getattr(read, "record", None), dict) else None)
    return {
        "checkpoint": relative_repo_path(checkpoint_path),
        "manifest_sha256": sha256(manifest_path),
        "weights_sha256": weights_sha,
        "declared_weights_sha256": declared,
        "parser_model_id": parser_model_id,
        "identity_verified": bool(weights_sha == declared == parser_model_id),
        "architecture": manifest.get("architecture"),
        "kind": manifest.get("kind"),
        "parameters": manifest.get("parameters"),
        "config_sha256": config_sha,
    }


def compact_confidence(document):
    confidence = document.get("confidence")
    if not isinstance(confidence, dict):
        return confidence
    keys = ("model", "threshold", "in_envelope", "calibrated", "verdict",
            "failure_probability", "confidence", "reasons", "gate")
    return {key: confidence[key] for key in keys if key in confidence}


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
    floating = cell_pieces(frame.get("floating_cells", []))
    garbage = cell_pieces(frame.get("garbage_cells", []))
    tp = fp = fn = tn = refused = 0
    visible_tp = visible_fp = visible_fn = visible_tn = 0
    floating_hits = garbage_hits = 0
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
            if (c, r) in floating and predicted:
                floating_hits += 1
            if (c, r) in garbage and predicted:
                garbage_hits += 1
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
        "floating_cells": len(floating),
        "floating_hits": floating_hits,
        "garbage_cells": len(garbage),
        "garbage_hits": garbage_hits,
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
        return {"expected": None, "predicted": piece,
                "identity": piece is None, "cells": piece is None,
                "exact": piece is None, "expected_cells": [], "predicted_cells": sorted(predicted_cells)}
    identity = piece == expected_piece
    cells = predicted_cells == expected_cells
    return {"expected": expected_piece, "predicted": piece,
            "identity": identity, "cells": cells, "exact": bool(identity and cells),
            "expected_cells": sorted(expected_cells), "predicted_cells": sorted(predicted_cells)}


def failure_taxonomy(records):
    taxonomy = {}
    for record in records:
        for failure in record["failures"]:
            entry = taxonomy.setdefault(failure, {"frames": 0})
            entry["frames"] += 1
    return taxonomy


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
        "confidence": compact_confidence(document),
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


def error_record(frame):
    return {
        "sample_id": frame["sample_id"],
        "client_family": frame["client_family"],
        "confidence": None,
        "frame_error_cells": None,
        "board": {"exact": False, "visible_exact": False, "visible_cells": 200,
                  "visible_accuracy": 0.0, "visible_correct": 0, "tp": 0, "fp": 0, "fn": 0,
                  "tn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
                  "refused_cells": 0, "floating_cells": 0, "floating_hits": 0,
                  "garbage_cells": 0, "garbage_hits": 0, "false_positive_cells": [],
                  "false_negative_cells": [], "refused_cells_list": [],
                  "occluded_cells": frame.get("occluded_cells", []), "occluded_errors": [],
                  "predicted_rows_bottom_first": []},
        "queue": {"expected": frame["queue"], "predicted": [], "slots": [],
                  "slot_accuracy": 0.0, "exact": False, "status": "error"},
        "hold": {"expected": frame["hold"], "predicted": None, "status": "error",
                 "exact": False},
        "active": {"expected": frame["active"].get("piece"),
                   "predicted": None, "identity": False, "cells": False, "exact": False,
                   "expected_cells": frame["active"].get("cells", []), "predicted_cells": []},
        "ghost": {"expected": frame["ghost"].get("piece"),
                  "predicted": None, "identity": False, "cells": False, "exact": False,
                  "expected_cells": frame["ghost"].get("cells", []), "predicted_cells": []},
        "failures": ["parser_error"],
        "exact": False,
    }


def aggregate(records):
    n = len(records)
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
    floating_total = sum(r["board"].get("floating_cells", 0) for r in records)
    floating_hits = sum(r["board"].get("floating_hits", 0) for r in records)
    garbage_total = sum(r["board"].get("garbage_cells", 0) for r in records)
    garbage_hits = sum(r["board"].get("garbage_hits", 0) for r in records)
    errors = [r["frame_error_cells"] for r in records if r["frame_error_cells"] is not None]
    summary = {
        "frames": n,
        "exact_frames": sum(1 for r in records if r["exact"]),
        "exact_rate": (sum(1 for r in records if r["exact"]) / n) if n else 0.0,
        "board": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / (200.0 * n) if n else 0.0,
            "exact_boards": sum(1 for r in records if r["board"]["exact"]),
            "exact_rate": (sum(1 for r in records if r["board"]["exact"]) / n) if n else 0.0,
            "visible_accuracy": visible_correct / visible_cells if visible_cells else 1.0,
            "visible_exact_boards": sum(1 for r in records if r["board"]["visible_exact"]),
            "refused_cells": sum(r["board"]["refused_cells"] for r in records),
            "floating_cells": floating_total,
            "floating_hits": floating_hits,
            "floating_recall": (floating_hits / floating_total) if floating_total else None,
            "garbage_cells": garbage_total,
            "garbage_hits": garbage_hits,
            "garbage_recall": (garbage_hits / garbage_total) if garbage_total else None,
        },
        "queue": {
            "slot_accuracy": sum(slots) / len(slots) if slots else 0.0,
            "exact_boards": sum(1 for r in records if r["queue"]["exact"]),
            "exact_rate": (sum(1 for r in records if r["queue"]["exact"]) / n) if n else 0.0,
        },
        "hold": {
            "exact_boards": sum(1 for r in records if r["hold"]["exact"]),
            "exact_rate": (sum(1 for r in records if r["hold"]["exact"]) / n) if n else 0.0,
        },
        "active": {
            "scored_boards": n,
            "identity_rate": (sum(1 for r in records if r["active"]["identity"]) / n) if n else 0.0,
            "cells_rate": (sum(1 for r in records if r["active"]["cells"]) / n) if n else 0.0,
            "exact_rate": (sum(1 for r in records if r["active"]["exact"]) / n) if n else 0.0,
        },
        "ghost": {
            "scored_boards": n,
            "identity_rate": (sum(1 for r in records if r["ghost"]["identity"]) / n) if n else 0.0,
            "cells_rate": (sum(1 for r in records if r["ghost"]["cells"]) / n) if n else 0.0,
            "exact_rate": (sum(1 for r in records if r["ghost"]["exact"]) / n) if n else 0.0,
        },
        "frame": {
            "mean_error_cells": (sum(errors) / len(errors)) if errors else None,
            "registered": len(errors),
        },
    }
    conf_rows = [r for r in records if r.get("confidence")]
    if conf_rows:
        verdicts = {}
        for record in conf_rows:
            confidence = record["confidence"]
            verdict = confidence.get("verdict")
            entry = verdicts.setdefault(verdict, {"frames": 0, "exact": 0})
            entry["frames"] += 1
            entry["exact"] += int(bool(record["exact"]))
        inside = [r for r in conf_rows if r["confidence"].get("in_envelope")]
        summary["confidence"] = {
            "frames": len(conf_rows),
            "verdicts": verdicts,
            "in_envelope": len(inside),
            "in_envelope_exact": sum(1 for r in inside if r["exact"]),
            "false_confident": [r["sample_id"] for r in inside if not r["exact"]],
            "uncertain": sum(1 for r in conf_rows if r["confidence"].get("verdict") == "uncertain"),
            "refused": sum(1 for r in conf_rows if r["confidence"].get("verdict") == "refused"),
            "mean_confidence_in_envelope": (
                sum(float(r["confidence"].get("confidence", 0.0)) for r in inside)
                / max(1, len(inside))),
        }
    else:
        summary["confidence"] = {"frames": 0, "verdicts": {}, "in_envelope": 0,
                                 "in_envelope_exact": 0, "false_confident": [],
                                 "uncertain": 0, "refused": 0,
                                 "mean_confidence_in_envelope": 0.0}
    return summary


def frame_tier(spec, frame):
    if spec["name"] == "video-varied-r1":
        tier = frame.get("tier")
        if tier not in VARIED_TIER_POOL:
            raise ValueError(f"{frame.get('sample_id')}: unknown varied tier {tier!r}")
        return tier
    return spec["tier"]


def pooled_tier(spec, frame):
    if spec["name"] == "video-varied-r1":
        return VARIED_TIER_POOL[frame_tier(spec, frame)]
    return spec["tier"]


def fixture_summary_key(spec, frame):
    if spec["name"] == "video-varied-r1":
        return f"video-varied-r1:{frame_tier(spec, frame)}"
    return spec["name"]


def line_summary(label, summary):
    b = summary["board"]
    return (f"{label}: exact {summary['exact_frames']}/{summary['frames']} "
            f"board_f1 {b['f1']:.4f} exact_boards {b['exact_boards']}/{summary['frames']} "
            f"queue {summary['queue']['exact_boards']}/{summary['frames']} "
            f"hold {summary['hold']['exact_boards']}/{summary['frames']} "
            f"active {summary['active']['exact_rate']:.4f} "
            f"ghost {summary['ghost']['exact_rate']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--fixtures", default=None,
                        help="comma-separated fixture names subset; default all")
    parser.add_argument("--report", type=Path, default=ROOT / "runs" / "real-screenshot-scorecard.json")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--as-labelled", action="store_true",
                        help="score the fixtures as first labelled, without label-corrections-r1")
    arguments = parser.parse_args(argv)

    selected = None
    if arguments.fixtures:
        selected = [name.strip() for name in arguments.fixtures.split(",") if name.strip()]
        known = {spec["name"] for spec in FIXTURES}
        unknown = [name for name in selected if name not in known]
        if unknown:
            parser.error("unknown fixture(s): " + ", ".join(unknown))
    specs = [spec for spec in FIXTURES if selected is None or spec["name"] in selected]

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model_identity = checkpoint_identity(arguments.checkpoint, read)
    provenance_errors = []
    if not model_identity["identity_verified"]:
        provenance_errors.append(
            f"checkpoint identity mismatch: weights {model_identity['weights_sha256']}, "
            f"manifest {model_identity['declared_weights_sha256']}, parser {model_identity['parser_model_id']}")
    head = git_state()["head"]
    started = time.perf_counter()
    records = []
    fixture_meta = []
    fixture_sets = {}
    tier_sets = {tier: [] for tier in ("clean-png", "video-match", "video-clear", "video-wild", "event-diagram")}
    parser_errors = 0
    corrections = {} if arguments.as_labelled else audit_ghost_labels.load_corrections()
    for spec in specs:
        fixture_path = BENCHMARK_DIR / spec["file"]
        fixture_rel = fixture_path.relative_to(ROOT).as_posix()
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        fixture_sha = sha256(fixture_path)
        committed_sha = git_blob_sha256(fixture_rel, head)
        fixture_matches = committed_sha is not None and fixture_sha == committed_sha
        if not fixture_matches:
            provenance_errors.append(
                f"fixture {fixture_rel} sha256 {fixture_sha} != committed blob at {head}: {committed_sha}")
        if spec["name"] == "video-varied-r1":
            for frame in fixture["frames"]:
                frame_tier(spec, frame)
        image_root = Path(fixture["image_root"])
        if not image_root.is_absolute():
            image_root = ROOT / image_root
        try:
            image_root_rel = image_root.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            image_root_rel = image_root.as_posix()
            provenance_errors.append(f"image root outside repository: {image_root_rel}")
        meta_entry = {
            "name": spec["name"],
            "tier": spec["tier"],
            "fixture": fixture_rel,
            "fixture_sha256": fixture_sha,
            "committed_fixture_sha256": committed_sha,
            "fixture_sha256_matches_committed": fixture_matches,
            "image_root": image_root_rel,
            "frames": len(fixture["frames"]),
            "images_sha256_verified": 0,
        }
        fixture_meta.append(meta_entry)
        for frame in fixture["frames"]:
            frame = audit_ghost_labels.corrected(spec["name"], frame, corrections)
            image_path = image_root / frame["image"]
            image_rel = relative_repo_path(image_path)
            actual_sha = sha256(image_path) if image_path.is_file() else None
            expected_sha = frame.get("image_sha256")
            hash_field = "image_sha256"
            if expected_sha is None and frame.get("source_image_sha256") is not None:
                expected_sha = frame["source_image_sha256"]
                hash_field = "source_image_sha256"
            image_matches = actual_sha is not None and expected_sha is not None and actual_sha == expected_sha
            if not image_matches:
                provenance_errors.append(
                    f"image {image_rel} sha256 {actual_sha} != fixture {hash_field} {expected_sha}")
            else:
                meta_entry["images_sha256_verified"] += 1
            try:
                with Image.open(image_path) as handle:
                    image = handle.convert("RGB")
                document = read_image(read, image, threads=1)
                record = score_frame(frame, document)
            except Exception as error:  # record, never hide, a parser failure
                parser_errors += 1
                record = error_record(frame)
                record["parser_error"] = f"{type(error).__name__}: {error}"
            record["fixture"] = spec["name"]
            record["tier"] = frame_tier(spec, frame)
            record["pooled_tier"] = pooled_tier(spec, frame)
            record["image"] = image_rel
            record["image_sha256"] = actual_sha
            record["fixture_image_sha256_field"] = hash_field
            record["fixture_image_sha256"] = expected_sha
            record["image_sha256_matches_fixture"] = image_matches
            records.append(record)
            fixture_sets.setdefault(fixture_summary_key(spec, frame), []).append(record)
            tier_sets.setdefault(record["pooled_tier"], []).append(record)
            if not arguments.quiet:
                print(f"{spec['name']} {record['sample_id']} exact {record['exact']} "
                      f"board {record['board']['exact']} queue {record['queue']['exact']} "
                      f"hold {record['hold']['exact']} active {record['active']['exact']} "
                      f"ghost {record['ghost']['exact']} failures {record['failures']}",
                      flush=True)
    if any(spec["name"] == "video-varied-r1" for spec in specs):
        fixture_sets["video-varied-r1"] = [r for r in records if r["fixture"] == "video-varied-r1"]
    tier_sets["all"] = records
    fixture_summaries = {key: aggregate(rows) for key, rows in fixture_sets.items()}
    tier_summaries = {key: aggregate(rows) for key, rows in tier_sets.items()}
    fixture_taxonomy = {key: failure_taxonomy(rows) for key, rows in fixture_sets.items()}
    tier_taxonomy = {key: failure_taxonomy(rows) for key, rows in tier_sets.items()}
    elapsed = round(time.perf_counter() - started, 3)
    resolution = {
        "kind": "fixed-enumeration",
        "paired_effect_claimed": False,
        "power_check": ("not applicable: the population is a fixed enumeration of frozen frames, "
                        "not a sample of paired cases, and this scorecard makes no delta claim"),
        "smallest_nonzero_exact_rate_step": {},
    }
    for key, rows in fixture_sets.items():
        if rows:
            resolution["smallest_nonzero_exact_rate_step"][f"fixture:{key}"] = round(1 / len(rows), 6)
    for key, rows in tier_sets.items():
        if rows:
            resolution["smallest_nonzero_exact_rate_step"][f"tier:{key}"] = round(1 / len(rows), 6)
    report = {
        "format": "real-screenshot-scorecard-2",
        "git": git_state(),
        "parser": {
            "clean_py_sha256": sha256(ROOT / "src" / "tetris_vision" / "clean.py"),
            **model_identity,
        },
        "provenance_errors": provenance_errors,
        "resolution": resolution,
        "seconds": elapsed,
        "parser_errors": parser_errors,
        "population": {"fixtures": fixture_meta, "total_frames": len(records),
                       "label_corrections": {
                           "applied": not arguments.as_labelled,
                           "sha256": (sha256(audit_ghost_labels.OUTPUT)
                                      if audit_ghost_labels.OUTPUT.exists() else None)}},
        "summary": {"fixtures": fixture_summaries, "tiers": tier_summaries},
        "failure_taxonomy": {"fixtures": fixture_taxonomy, "tiers": tier_taxonomy},
        "frames": records,
    }
    print(f"total: {line_summary('all', tier_summaries['all'])} ({elapsed} s, "
          f"parser errors {parser_errors}, provenance errors {len(provenance_errors)})")
    for key in ("clean-png", "video-match", "video-clear", "video-wild", "event-diagram"):
        if tier_summaries.get(key) and tier_summaries[key]["frames"]:
            print(line_summary(f"tier {key}", tier_summaries[key]))
    for key in sorted(fixture_summaries):
        if key != "video-varied-r1":
            print(line_summary(f"fixture {key}", fixture_summaries[key]))
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8",
                                newline="\n")
    print(f"report: {arguments.report}")
    return 0 if parser_errors == 0 and not provenance_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
