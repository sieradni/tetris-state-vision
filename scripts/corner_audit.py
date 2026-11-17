"""Preflight EXP-001: are P1's four corner targets inside the capture?

Read-only. This script samples the committed corpus-v3 population that EXP-001 names
(development split plus the audit split's held-out cases) and measures, for every case:

- whether the committed state carries an affine lattice;
- the four target corners in capture pixels;
- whether each corner is inside the image, and by how many pixels/cells;
- the effective cell size and therefore the pixel size of a 0.25-cell error.

No model, label policy, threshold or training is involved. The output is the population
statement EXP-001 needs before it can spend a training budget: a corner head cannot be
scored on a case whose corner is outside the capture, and an audit-only review client is
not a model-claim population.

Usage:
    .venv/Scripts/python.exe scripts/corner_audit.py --groups 96
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients import sample_client  # noqa: E402
from m2_stream_v3 import sample_case_v3  # noqa: E402

P1_SEED = 20261026
P1_GROUPS = 96
CAPTURE_SIDE = 512
CORNER_TOLERANCE_CELLS = 0.25


def _corners(lattice):
    """The four board corners in image pixels: (0,0), (10,0), (0,20), (10,20)."""
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    return [
        (ox, oy),
        (ox + 10.0 * ux, oy + 10.0 * uy),
        (ox + 20.0 * vx, oy + 20.0 * vy),
        (ox + 10.0 * ux + 20.0 * vx, oy + 10.0 * uy + 20.0 * vy),
    ]


def _row(split, group_index, view, case):
    state = case.frame.state
    image = case.frame.image
    appearance = case.record["appearance"]
    width, height = image.size
    effective_cell = float(appearance["effective_cell"])
    lattice = state.board.lattice if state.board is not None else None
    corners = _corners(lattice) if lattice is not None else []
    inside = [bool(0.0 <= x < width and 0.0 <= y < height) for x, y in corners]
    margins = [min(x, y, width - 1.0 - x, height - 1.0 - y) for x, y in corners]
    min_margin = min(margins) if margins else None
    # The only occluder emitted by a P1 development client is the mobile cursor. Its
    # rectangle is fixed by the renderer (mid-left, 10x14 px); check it against the corners.
    # Any other occluder family is left unmeasured rather than guessed.
    occluders = tuple(appearance["occluders"])
    corner_occluder_overlap = False if not occluders else None
    if occluders == ("cursor",) and corners:
        layout = appearance["layout"]
        cell = float(layout["cell_size"])
        left = float(layout["board_left"])
        top = float(layout["board_bottom"] - layout["board_height"])
        rect = (left + 6.4 * cell, top + 13.2 * cell,
                left + 6.4 * cell + 10.0, top + 13.2 * cell + 14.0)
        corner_occluder_overlap = any(
            rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3] for x, y in corners)
    return {
        "split": split,
        "sample_id": case.record["sample_id"],
        "group_index": group_index,
        "view": view,
        "client": case.record["client"],
        "held_out": bool(appearance["held_out"]),
        "admitted": bool(appearance["admitted"]),
        "affine": lattice is not None,
        "corners_px": [[round(x, 6), round(y, 6)] for x, y in corners],
        "inside": inside,
        "inside_count": sum(inside),
        "all_in_frame": bool(corners) and all(inside),
        "min_margin_px": None if min_margin is None else round(min_margin, 6),
        "min_margin_cells": (None if min_margin is None or effective_cell <= 0
                             else round(min_margin / effective_cell, 6)),
        "effective_cell_px": round(effective_cell, 6),
        "pixel_size_of_025_cell": round(CORNER_TOLERANCE_CELLS * effective_cell, 6),
        "crop": appearance["crop"],
        "occluders": list(occluders),
        "corner_occluder_overlap": corner_occluder_overlap,
        "image_size": [width, height],
    }


def _summary(rows, skipped_audit, groups, seed, capture_side):
    cases = len(rows)
    affine = sum(1 for row in rows if row["affine"])
    all_in = sum(1 for row in rows if row["all_in_frame"])
    by_split = {}
    by_client = {}
    for row in rows:
        split = by_split.setdefault(row["split"], {"cases": 0, "affine": 0, "all_in_frame": 0})
        split["cases"] += 1
        split["affine"] += int(row["affine"])
        split["all_in_frame"] += int(row["all_in_frame"])
        client = by_client.setdefault(row["client"], {
            "cases": 0, "affine": 0, "all_in_frame": 0, "held_out": row["held_out"]})
        client["cases"] += 1
        client["affine"] += int(row["affine"])
        client["all_in_frame"] += int(row["all_in_frame"])
    cells = [row["effective_cell_px"] for row in rows if row["affine"]]
    tolerances = [row["pixel_size_of_025_cell"] for row in rows if row["affine"]]
    margins = [row["min_margin_cells"] for row in rows
               if row["min_margin_cells"] is not None]
    rate = all_in / cases if cases else 0.0
    if affine != cases:
        verdict = "corner-population-blocked"
    elif rate >= 0.95:
        verdict = "corner-population-valid"
    elif rate >= 0.90:
        verdict = "corner-population-subset"
    else:
        verdict = "corner-population-blocked"
    return {
        "status": "passed",
        "seed": seed,
        "groups": groups,
        "capture_side": capture_side,
        "p1_definition": ("development split (all cases) plus audit split cases whose client "
                          "is flagged held_out; audit-only unadmitted review configs are excluded"),
        "cases": cases,
        "skipped_audit_cases": skipped_audit,
        "held_out_clients": sorted({row["client"] for row in rows if row["held_out"]}),
        "affine_cases": affine,
        "all_four_corners_in_frame": all_in,
        "all_four_corners_rate": rate,
        "occluder_cases": sum(1 for row in rows if row["occluders"]),
        "corner_occluder_overlap_cases": sum(
            1 for row in rows if row["corner_occluder_overlap"] is True),
        "corner_occluder_unmeasured_cases": sum(
            1 for row in rows if row["corner_occluder_overlap"] is None),
        "effective_cell_px": {
            "min": min(cells) if cells else None,
            "median": statistics.median(cells) if cells else None,
            "max": max(cells) if cells else None,
        },
        "pixel_size_of_025_cell": {
            "min": min(tolerances) if tolerances else None,
            "median": statistics.median(tolerances) if tolerances else None,
            "max": max(tolerances) if tolerances else None,
        },
        "min_margin_cells": {
            "min": min(margins) if margins else None,
            "median": statistics.median(margins) if margins else None,
        },
        "by_split": by_split,
        "by_client": by_client,
        "verdict": verdict,
    }


def audit_population(seed=P1_SEED, groups=P1_GROUPS, capture_side=CAPTURE_SIDE):
    rows = []
    skipped_audit = 0
    for split in ("development", "audit"):
        for group_index in range(groups):
            for view in range(3):
                client = sample_client(group_index, view, split)
                if split == "audit" and not client.held_out:
                    skipped_audit += 1
                    continue
                case = sample_case_v3(group_index, view, split, seed,
                                      max_side=capture_side)
                rows.append(_row(split, group_index, view, case))
    return {
        "format": "corner-audit/1",
        "corpus": "v3",
        "summary": _summary(rows, skipped_audit, groups, seed, capture_side),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=P1_GROUPS)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--output", default="runs/corner-audit-v3-r1.json")
    args = parser.parse_args()
    report = audit_population(args.seed, args.groups, args.capture_side)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(json.dumps(summary, indent=1))
    print("report:", output)
    return 0 if summary["verdict"] != "corner-population-blocked" else 1


if __name__ == "__main__":
    sys.exit(main())
