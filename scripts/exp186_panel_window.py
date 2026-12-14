"""EXP-186: declare the candidate window from the playfield rectangle and the frame, and re-ask the same score.

EXP-185 measured why the two never-fitted layouts' hold panel is never in the pool: the search's window is a fixed
`0`-`6` cells outward from the playfield's side, and on the committed evidence those panels sit **`10.5`-`19.8` cells**
(`minimal_light_v4`) and **`8.3`-`11.3` cells** (`custom_tile_v4`) out, on the `+1` side, where every fitted layout's hold
is `0.4`-`5.2` cells out on the `-1` side. No score can admit a box the pool never contains.

This instrument changes **one declaration and nothing else**: the candidate window is read off the playfield rectangle the
shipped read returns and the frame it sits in - columns from `0` outward to the frame edge on each side, rows from `-5` to
the frame's bottom - instead of the constants `0.0`-`6.0` and `-0.6`-`12.0`. The step (`0.5` cell), the icon ladder
(`0.30`-`0.55`), the crop, the head (`checkpoints/exp183-side-fit.pt`, no refit), the `0.10`-cell refinement, the `0.30`
suppression, the thresholds, the naming read and the label scheme are EXP-179 to EXP-185's, unchanged.

Each board records what EXP-185 recorded, so the two reports compare like for like: the strongest `hold` box and the
declared region it lands on, the best IoU the pool reaches with the true hold slot and that candidate's rank, the slot and
candidate sizes in cells, and the per-group read.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4, CLIENTS_BY_NAME_V4B, REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
import exp181_role_slots as role  # noqa: E402
import exp182_accept_calibration as cal  # noqa: E402
import exp183_side_channel as previous  # noqa: E402
import exp185_pool_diagnostic as source  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess, union_iou  # noqa: E402

CACHE = ROOT / "checkpoints" / "exp183-side-fit.pt"
STEP = base.STEP
ICON_RATIOS = base.ICON_RATIOS
ROW_TOP = -5.0
THRESHOLDS = cal.THRESHOLDS
FLOOR = cal.FLOOR
REFINE = base.REFINE
TOP = base.TOP
FITTED_LAYOUTS = list(base.DIVERSITY_CLIENTS)
SWAP_CLIENTS = list(base.SWAP_CLIENTS)
FIT_SEED_BASE = base.FIT_SEED_BASE
STRIDE_SEED = base.STRIDE_SEED
EVAL_SEED_BASE = base.EVAL_SEED_BASE
SWAP_SEED_BASE = base.SWAP_SEED_BASE
IOU_BAR = 0.50
FITTED_HOLD_BAR = 0.839
NAMING_BAR = 0.50
POOLED_NAMING_BAR = 0.455638
OFFSET_MEDIAN_BAR = 22.7
CEILING_SHARE = 0.50

PART_GROUPS = {1: ("fitted layout", "fitted real-match"),
               2: ("held-out real-match",),
               3: ("held-out layout",)}


def frame_window(board, cell, width, height):
    """The declared window, in cells: outward from each playfield side to the frame edge, and the frame's rows."""
    left, top, right, bottom = board
    return {"left_reach": max(left, 0.0)/cell, "right_reach": max(width-right, 0.0)/cell,
            "top_row": ROW_TOP, "bottom_row": (height-top)/cell}


def candidates(board, cell, window):
    """Every declared candidate slot in the frame-declared window, with its own parameterisation kept."""
    left, top, right, bottom = board
    rows = []
    for side in (-1, 1):
        reach = window["left_reach"] if side < 0 else window["right_reach"]
        for ratio in ICON_RATIOS:
            icon = cell*ratio
            width, height = 4*icon+8, 2*icon+4
            for column in np.arange(0.0, reach+1e-9, STEP):
                for row in np.arange(window["top_row"], window["bottom_row"]+1e-9, STEP):
                    x0 = (left-column*cell) if side < 0 else (right+column*cell)
                    y0 = top+row*cell
                    rows.append(((x0, y0, x0+width, y0+height), side, float(column), float(row), icon))
    return rows


def read_board(detector, pixels, board, cell, hold, queue, shapes):
    """EXP-185's record, on the frame-declared window."""
    height, width = pixels.shape[1], pixels.shape[2]   # pixels are a `3, H, W` tensor
    window = frame_window(board, cell, width, height)
    rows = candidates(board, cell, window)
    sides = torch.tensor([previous.side_of(row[1]) for row in rows])
    probability = previous.side_probabilities(detector, pixels, [row[0] for row in rows], sides)
    hold_probability = probability[:, role.HOLD]
    best = int(torch.argmax(hold_probability))
    best_box = rows[best][0]

    overlaps = [float(union_iou(row[0], hold)) for row in rows]
    ceiling = max(overlaps)
    ceiling_index = int(np.argmax(overlaps))
    order = torch.argsort(hold_probability, descending=True).tolist()
    ceiling_rank = order.index(ceiling_index)+1
    queue_overlaps = [float(union_iou(best_box, box)) for box in queue]
    centre_x, centre_y = source.centre(best_box)
    region = "elsewhere"
    if float(union_iou(best_box, hold)) >= IOU_BAR:
        region = "hold"
    elif queue_overlaps and max(queue_overlaps) >= IOU_BAR:
        region = "queue_%d" % int(np.argmax(queue_overlaps))
    elif source.inside((centre_x, centre_y), board):
        region = "playfield"

    accepted = {}
    for heading in (role.HOLD, role.FIRST, role.LATER):
        picked = torch.argsort(probability[:, heading], descending=True)[:TOP].tolist()
        refined, refined_sides = [], []
        for position in picked:
            box, side, column, row, icon = rows[position]
            for dcolumn in (-REFINE, 0., REFINE):
                for drow in (-REFINE, 0., REFINE):
                    refined.append((base.jitter(box, cell, dcolumn, drow, 1.0), side, column+dcolumn, row+drow, icon))
                    refined_sides.append(previous.side_of(side))
        refined_probability = previous.side_probabilities(detector, pixels, [row[0] for row in refined],
                                                          torch.tensor(refined_sides))
        accepted[heading] = [([float(value) for value in refined[position][0]],
                              float(refined_probability[position, heading]))
                             for position in torch.argsort(refined_probability[:, heading], descending=True).tolist()
                             if float(refined_probability[position, heading]) >= FLOOR]
    stored = {"candidates": len(rows), "accepted": accepted, "naming": {}}
    for threshold in THRESHOLDS:
        top_hold = cal.boxes_at({"accepted": accepted}, threshold)[role.HOLD]
        stored["naming"][threshold] = (silhouette_guess(pixels, top_hold[0]["box"], shapes, (0, 0, 0, 0))[0]
                                       if top_hold else None)
    stored["hold_best"] = {"iou": float(union_iou(best_box, hold)),
                           "probability": float(hold_probability[best]),
                           "offset": [float((centre_x-(hold[0]+hold[2])/2)/cell),
                                      float((centre_y-(hold[1]+hold[3])/2)/cell)]}
    stored["diagnosis"] = {
        "region": region, "queue_overlap": queue_overlaps,
        "inside_playfield": bool(source.inside((centre_x, centre_y), board)),
        "pool_ceiling": {"iou": float(ceiling), "rank": int(ceiling_rank), "pool": len(rows),
                         "met": bool(ceiling >= IOU_BAR)},
        "slot_cells": [float((hold[2]-hold[0])/cell), float((hold[3]-hold[1])/cell)],
        "largest_candidate_cells": float(max(max(row[0][2]-row[0][0], row[0][3]-row[0][1]) for row in rows)/cell),
        "window": {key: round(float(value), 3) for key, value in window.items()},
    }
    return stored


def collect(part, pilot, started, clients=None):
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.set_num_threads(4)
    restored = torch.load(CACHE, weights_only=False)
    detector = previous.SideDetector()
    detector.load_state_dict(restored["state"])
    detector.eval()
    counts, losses = list(restored["counts"]), list(restored["losses"])
    print(f"  head restored from {CACHE}: {counts} loss {losses[-1]:.4f}", flush=True)

    boards_each = 2 if pilot else 20
    layouts_each = 2 if pilot else 12
    fitted_each = 2 if pilot else 8
    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, EVAL_SEED_BASE, "held-out real-match", boards_each))
    if True:  # a pilot narrows the board count, never the block list, so a layout part is still readable
        for name in SWAP_CLIENTS:
            client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
            blocks.append((client, base.client_index(client), SWAP_SEED_BASE, "held-out layout", layouts_each))
        for name in FITTED_LAYOUTS:
            client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
            blocks.append((client, base.client_index(client), FIT_SEED_BASE+5000, "fitted layout", fitted_each))
        for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if not client.held_out:
                blocks.append((client, index, FIT_SEED_BASE, "fitted real-match", fitted_each))
    wanted = PART_GROUPS[part]
    blocks = [block for block in blocks if block[3] in wanted]
    if clients:
        names = {name.strip() for name in clients.split(",") if name.strip()}
        blocks = [block for block in blocks if block[0].name in names]

    rows = []
    for client, index, seed_base, group, boards in blocks:
        for slot in range(boards):
            seed = seed_base+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            stored = read_board(detector, prepared.pixels, board, cell, hold, queue, shapes)
            rows.append({"client": client.name, "group": group, "seed": seed, "cell": float(cell),
                         "playfield": [float(value) for value in board], "declared_hold": [float(v) for v in hold],
                         "declared_queue": [[float(v) for v in box] for box in queue],
                         "world": "empty" if world.hold is None else world.hold,
                         "grids": {"pool": stored}})
        print(f"  read {client.name}: {len(rows)} boards, {time.perf_counter()-started:.1f} s", flush=True)
    return rows, {"counts": counts, "loss_last": losses[-1]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--part", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument("--clients", type=str, default=None)
    parser.add_argument("--merge", type=Path, nargs="+", default=None)
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)

    if arguments.merge:
        rows, form = [], None
        for path in arguments.merge:
            part = json.loads(Path(path).read_text(encoding="utf-8"))
            if form is None:
                form = {"counts": part["form"]["counts"], "loss_last": part["form"]["loss_last"]}
            for row in part["rows"]:
                pool = row["pool"]
                pool["accepted"] = {int(k): value for k, value in pool["accepted"].items()}
                pool["naming"] = {float(k): value for k, value in pool["naming"].items()}
                rows.append({**{key: value for key, value in row.items() if key != "pool"},
                             "grids": {"pool": pool}})
        rows.sort(key=lambda row: (row["group"], row["client"], row["seed"]))
        report = source.analyse(rows, form, started)
        report["experiment"] = "EXP-186"
        report["merged_from"] = [str(path) for path in arguments.merge]
        report["form"]["window"] = {"columns": "0 to the frame edge on each side, step 0.5 cell",
                                    "rows": [ROW_TOP, "to the frame bottom, step 0.5 cell"],
                                    "icon_ratios": list(ICON_RATIOS),
                                    "exp185_window": {"x": [0.0, 6.0], "y": [-0.6, 12.0], "step": 0.5}}
    else:
        part = arguments.part or (2 if arguments.pilot else 1)
        rows, form = collect(part, bool(arguments.pilot), started, arguments.clients)
        if arguments.pilot:
            summary = {}
            for group in PART_GROUPS[part]:
                members = [row for row in rows if row["group"] == group]
                if not members:
                    continue
                ceilings = [row["grids"]["pool"]["diagnosis"]["pool_ceiling"]["iou"] for row in members]
                summary[group] = {"boards": len(members), "pool_ceiling_median": float(np.median(ceilings)),
                                  "met": int(sum(row["grids"]["pool"]["diagnosis"]["pool_ceiling"]["met"]
                                                for row in members)),
                                  "candidates_median": float(np.median([row["grids"]["pool"]["candidates"]
                                                                        for row in members])),
                                  "regions": {region: sum(1 for row in members
                                                          if row["grids"]["pool"]["diagnosis"]["region"] == region)
                                              for region in sorted({row["grids"]["pool"]["diagnosis"]["region"]
                                                                    for row in members})}}
            print(json.dumps({"boards": len(rows), "groups": summary,
                              "seconds": round(time.perf_counter()-started, 3)}, indent=1))
            return 0
        block = {"part": part, "form": form,
                 "rows": [{key: value for key, value in row.items() if key != "grids"}
                          | {"pool": row["grids"]["pool"]} for row in rows]}
        path = arguments.report or (ROOT / "docs" / ("exp186-panel-window-part%d.json" % part))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(block, indent=1), encoding="utf-8", newline="\n")
        print(f"  part {part} rows written to {path}: {len(rows)} boards", flush=True)
        return 0

    path = arguments.report or (ROOT / "docs" / "exp186-panel-window.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(f"  report written to {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
