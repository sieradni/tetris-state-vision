"""EXP-129: how wrong is the read's lattice on the owner's declared captures?

The owner's box fixes the playfield rectangle, so it fixes the lattice
(``pitch = w/10, h/20``, square cells) and nothing else
([docs/REAL_BOX_CONVENTION.md](../docs/REAL_BOX_CONVENTION.md)).  This harness reads each
declared capture once with the shipped checkpoint and compares the read's lattice with the
box's.  It fits nothing and knows no occupancy: a real board has no per-cell label, so this is
a frame measurement and it makes no accuracy claim.

The one metric, ``frame_error_cells``:

    B      = [u_label v_label]                      # 2x2, pixels
    for each of the 200 cell centres (c+.5, r+.5):
        p    = origin_read + (c+.5)*u_read + (r+.5)*v_read
        q    = B^-1 (p - origin_label)              # that point in label cell units
        d    = q - (c+.5, r+.5)
    frame_error_cells = sqrt(mean(|d|^2))           # RMS displacement, in cells

A box is an axis-aligned rectangle, so it measures the origin and the two pitches and cannot
measure rotation: the report states "rotation: not measured", never zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import open_image, read_image
import corpus_tools

COLUMNS, ROWS = 10, 20
CENTRES_C, CENTRES_R = np.meshgrid(np.arange(COLUMNS) + 0.5, np.arange(ROWS) + 0.5)
STACK = np.stack([CENTRES_C, CENTRES_R], axis=-1)


def vectors(lattice):
    return (np.asarray(lattice["origin"], dtype=np.float64),
            np.asarray(lattice["u"], dtype=np.float64),
            np.asarray(lattice["v"], dtype=np.float64))


def frame_terms(read_lattice, label_lattice):
    """Every frame term for one board, in label-cell units."""
    origin_r, u_r, v_r = vectors(read_lattice)
    origin_l, u_l, v_l = vectors(label_lattice)
    basis = np.array([[u_l[0], v_l[0]], [u_l[1], v_l[1]]], dtype=np.float64)
    inverse = np.linalg.inv(basis)
    points = origin_r + STACK[..., :1] * u_r + STACK[..., 1:] * v_r
    cells = np.einsum("ij,...j->...i", inverse, points - origin_l)
    error = cells - STACK
    displacement = np.sqrt((error ** 2).sum(-1))
    offset = inverse @ (origin_r - origin_l)
    return {
        "origin_offset_cells": [float(offset[0]), float(offset[1])],
        "pitch_error_x": float(np.linalg.norm(u_r) / np.linalg.norm(u_l) - 1.0),
        "pitch_error_y": float(np.linalg.norm(v_r) / np.linalg.norm(v_l) - 1.0),
        "frame_error_cells": float(np.sqrt((displacement ** 2).mean())),
        "median_error_cells": float(np.median(displacement)),
        "p95_error_cells": float(np.percentile(displacement, 95)),
        "max_error_cells": float(displacement.max()),
        "read": {"origin": list(map(float, origin_r)), "u": list(map(float, u_r)),
                 "v": list(map(float, v_r))},
        "label": {"origin": list(map(float, origin_l)), "u": list(map(float, u_l)),
                  "v": list(map(float, v_l))},
    }


def summarise(entries):
    if not entries:
        return None
    pitch_x = [entry["pitch_error_x"] for entry in entries]
    pitch_y = [entry["pitch_error_y"] for entry in entries]
    frame = [entry["frame_error_cells"] for entry in entries]
    dx = [abs(entry["origin_offset_cells"][0]) for entry in entries]
    dy = [abs(entry["origin_offset_cells"][1]) for entry in entries]
    return {
        "boards": len(entries),
        "pitch_error_x": {"median": statistics.median(pitch_x),
                          "p10": float(np.percentile(pitch_x, 10)),
                          "p90": float(np.percentile(pitch_x, 90)),
                          "positive": sum(value > 0 for value in pitch_x)},
        "pitch_error_y": {"median": statistics.median(pitch_y),
                          "p10": float(np.percentile(pitch_y, 10)),
                          "p90": float(np.percentile(pitch_y, 90)),
                          "positive": sum(value > 0 for value in pitch_y)},
        "frame_error_cells": {"median": statistics.median(frame),
                              "p10": float(np.percentile(frame, 10)),
                              "p90": float(np.percentile(frame, 90)),
                              "max": max(frame)},
        "origin_offset_cells": {"median_abs_x": statistics.median(dx),
                                "median_abs_y": statistics.median(dy),
                                "max_abs_x": max(dx), "max_abs_y": max(dy)},
        "decisions": {decision: sum(1 for entry in entries if entry["decision"] == decision)
                      for decision in sorted({entry["decision"] for entry in entries})},
        "refused_cells_median": statistics.median(entry["refused_cells"] for entry in entries),
    }


def identity(directory: Path):
    files = sorted(path for path in directory.rglob("*") if path.is_file()
                   and "__pycache__" not in path.parts)
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return {"checkpoint": str(directory.relative_to(ROOT) if directory.is_relative_to(ROOT)
                              else directory),
            "files": len(files), "sha256": digest.hexdigest()}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/real-pilot-drafts/manifest.jsonl")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp129-frame-audit.json")
    parser.add_argument("--boards", type=int, default=0, help="limit for a probe; 0 reads all")
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args(argv)

    header, rows = corpus_tools.load_manifest(arguments.manifest, corpus_tools.Limits())
    image_root = Path(header["image_root"])
    if arguments.boards:
        rows = rows[:arguments.boards]
    model = ImageParser.from_checkpoint(arguments.checkpoint)

    started = time.perf_counter()
    boards, no_lattice = [], []
    for index, row in enumerate(rows, 1):
        image = open_image(image_root / row["image"])
        document = read_image(model, image, threads=arguments.threads)
        state = document["state"]
        annotation = json.loads((Path(header["annotation_root"]) / row["annotation"]).read_text(
            encoding="utf-8"))
        lattice = state["board"]["lattice"] if state.get("board") else None
        if lattice is None:
            no_lattice.append(row["sample_id"])
            continue
        entry = {"sample_id": row["sample_id"], "group": row["groups"]["client_family"],
                 "decision": state["decision"],
                 "refused_cells": sum(1 for line in state["board"]["rows"] for cell in line
                                      if cell["occupied"] is None),
                 "active_status": state["active"]["status"]}
        entry.update(frame_terms(lattice, annotation["board"]["lattice"]))
        boards.append(entry)
        if index % 20 == 0:
            print(f"  {index}/{len(rows)} boards read", flush=True)
    seconds = time.perf_counter() - started

    groups = {}
    for entry in boards:
        groups.setdefault(entry["group"], []).append(entry)
    per_group = {name: summarise(items) for name, items in sorted(
        groups.items(), key=lambda pair: -len(pair[1]))}
    one_signed = [name for name, stats in per_group.items()
                  if stats["pitch_error_y"]["median"] < 0]
    overall = summarise(boards)
    report = {
        "experiment": "EXP-129",
        "question": "how wrong is the read's lattice on the declared captures, per axis and per group?",
        "checkpoint": identity(arguments.checkpoint),
        "git": git_state(),
        "metric": {"name": "frame_error_cells",
                   "definition": "RMS displacement of the 200 cell centres in label-cell units",
                   "label": "box: pitch = w/10, h/20, cells square",
                   "rotation": "not measured - an axis-aligned box cannot express it"},
        "population": {"boards": len(boards), "declared": len(rows),
                       "no_lattice": no_lattice,
                       "groups": {name: stats["boards"] for name, stats in per_group.items()}},
        "groups": per_group,
        "overall": overall,
        "kill": {"rule": "at least 4 of 6 groups must show a one-signed (negative) median y pitch error",
                 "one_signed_groups": one_signed,
                 "verdict": "single-correction-line-admitted" if len(one_signed) >= 4
                            else "population-heterogeneous"},
        "seconds": round(seconds, 3),
        "boards": boards,
        "scope": ("A frame measurement against the owner's boxes. No occupancy, layer, queue or "
                  "score is read, inferred or claimed, and no per-cell accuracy exists here."),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in ("population", "overall", "kill", "seconds")},
                     indent=1))
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
