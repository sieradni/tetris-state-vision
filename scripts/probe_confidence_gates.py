"""Read-only diagnostic: show which confidence gates fire on a frame and where off-grid edges sit.

This is an instrument, not a parser path.  It calls the shipped clean read and prints the
confidence feature values, the gate reasons and the image coordinates of the long off-grid
strong-edge runs that the occlusion-boundary feature counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image

import tetris_vision.clean as clean_module
from tetris_vision.clean import _rgb, EDGE_THRESHOLD, COLUMNS, ROWS
from tetris_vision.clean_confidence import evaluate, gate_reasons


def probe(path: Path, max_runs: int):
    array = _rgb(Image.open(path))
    overlay_cells = []
    original = clean_module._overlay_cell_mask

    def wrapped(work, lattice, features):
        cells = original(work, lattice, features)
        overlay_cells.append(sorted(cells))
        return cells

    clean_module._overlay_cell_mask = wrapped
    try:
        state, info = clean_module.read_clean(Image.open(path))
    finally:
        clean_module._overlay_cell_mask = original
    features = info.get("features") or {}
    verdict = evaluate(features) if features else None
    lattice = info["lattice"]
    ox, oy = lattice.origin
    ux, _ = lattice.u
    _, vy = lattice.v
    pitch_x, pitch_y = abs(ux), abs(vy)
    right = ox + COLUMNS * ux
    top = oy + ROWS * vy
    gray = array.mean(2)
    height, width = gray.shape
    bx0, bx1 = sorted((max(0, int(round(min(ox, right)))), min(width - 1, int(round(max(ox, right))))))
    by0, by1 = sorted((max(0, int(round(min(oy, top)))), min(height - 1, int(round(max(oy, top))))))
    strong_x = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=1)) > EDGE_THRESHOLD
    strong_y = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=0)) > EDGE_THRESHOLD
    xs = np.arange(bx0, bx1)
    ys = np.arange(by0, by1)
    grid_x = ox + np.arange(COLUMNS + 1) * ux
    grid_y = oy + np.arange(ROWS + 1) * vy
    dist_x = np.min(np.abs(xs[:, None] - grid_x[None, :]), axis=1)
    dist_y = np.min(np.abs(ys[:, None] - grid_y[None, :]), axis=1)
    mask_x = strong_x & (dist_x > 0.22 * pitch_x)[None, :]
    mask_y = strong_y & (dist_y > 0.22 * pitch_y)[:, None]
    runs = []
    for mask, step, axis in ((mask_x.T, pitch_y, "horizontal x at column"), (mask_y, pitch_x, "vertical y at row")):
        for index, line in enumerate(mask):
            if not line.any():
                continue
            pads = np.r_[False, line, False]
            edges = np.flatnonzero(pads[1:] != pads[:-1])
            for start, stop in zip(edges[0::2], edges[1::2]):
                cells = float(stop - start) / step
                if cells >= 0.8:
                    runs.append({
                        "axis": axis,
                        "index": int(index) + (bx0 if axis.startswith("horizontal") else by0),
                        "start": int(start) + (by0 if axis.startswith("horizontal") else bx0),
                        "stop": int(stop) + (by0 if axis.startswith("horizontal") else bx0),
                        "cells": round(cells, 3),
                        "image_span": (int(start) + (bx0 if axis.startswith("vertical") else by0),
                                       int(stop) + (bx0 if axis.startswith("vertical") else by0)),
                    })
    runs.sort(key=lambda run: -run["cells"])
    return {
        "path": str(path),
        "lattice": {"origin": [round(float(v), 2) for v in lattice.origin],
                    "u": [round(float(v), 3) for v in lattice.u],
                    "v": [round(float(v), 3) for v in lattice.v]},
        "board_box": [bx0, by0, bx1, by1],
        "image_size": [width, height],
        "verdict": {k: verdict.get(k) for k in ("verdict", "in_envelope", "reasons", "failure_probability")} if verdict else None,
        "gates": gate_reasons(features) if features else None,
        "offgrid_features": {k: features.get(k) for k in (
            "offgrid_run_max_cells", "offgrid_long_runs", "offgrid_edge_fraction",
            "offgrid_edge_density", "board_sharpness", "grid_support", "pitch_px",
            "active_present", "ghost_present", "queue_len", "hold_present")},
        "runs": runs[:max_runs],
        "run_count": len(runs),
        "actual": {
            "active": state.active.status,
            "ghost": state.ghost.status,
            "queue": len(state.queue.items),
            "board_exact_unknown": sum(1 for row in state.board.rows for cell in row if cell.occupied is None),
        },
        "overlay_cell_mask_calls": [len(cells) for cells in overlay_cells],
        "overlay_cells": overlay_cells[-1] if overlay_cells else [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--max-runs", type=int, default=12)
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    for path in arguments.images:
        record = probe(path, arguments.max_runs)
        if arguments.json:
            print(json.dumps(record, indent=1))
        else:
            print(record["path"])
            print(" verdict", record["verdict"], "gates", record["gates"])
            print(" features", record["offgrid_features"])
            print(" runs", record["run_count"], "top:")
            for run in record["runs"]:
                print("  ", run["axis"], "index", run["index"], "span", run["image_span"],
                      "cells", run["cells"])


if __name__ == "__main__":
    main()
