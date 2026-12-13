"""EXP-177: a board-anchored panel box read, sized by the read's own lattice and identified by slot count.

EXP-176 fitted a convolutional read of the whole prepared frame and it transferred to no held-out client
(`learned-box-fails`): the frame is resampled to a fixed square, so a panel's scale on the net's grid is set by the
capture's own size, and the only thing the fit can hold is where panels sat on the canvases it saw. Its own finding
names the repair: be invariant to the frame's scale **by construction**, and decide identity by **relation to the
board**, which the read already returns.

This instrument is that repair, and it fits nothing:

* **Anchor.** The shipped read's own predicted lattice (`ImageParser.parse_image`), so the board's origin and its
  cell pitch `c` - in prepared pixels - are the whole coordinate system. A candidate slot is
  `(side, dx, dy, icon)` with `dx`/`dy` in cells from the board's corner and `icon` a declared ratio of `c`, so the
  same candidate describes the same panel on a `672`-pixel capture and on a `1024`-pixel one.
* **Detect.** The shipped panel reader's own trained slot classifier answers each candidate in a batch; the strongest
  `TOP` per side are kept and refined at a quarter cell.
* **Name.** EXP-170's declared silhouette read names each survivor, unchanged.
* **Identify.** A column that holds **one** icon slot is the hold panel; a column that holds **two or more** is the
  queue. That is a structural fact of the family (a hold is one slot), not an appearance, so it survives a client
  whose pieces look like the other client's.

Nothing is fitted, nothing under `src/` moves, and the truth is the renderer's declared layout, as in EXP-164/175.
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

from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.panelread import PanelConfig, _Sampler, _slot_scores  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import slot_box as true_slot_box  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402

ARTIFACT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
BOARDS = 40
SEED_BASE = 700000
STRIDE = 1000
ICON_RATIOS = (0.30, 0.34, 0.38, 0.42, 0.46, 0.50)   # icon / measured cell, around `_icon`'s `cell//2`
X_RANGE = (0.20, 3.40)                               # cells from the board's own side, outward
Y_RANGE = (-0.60, 12.00)                             # cells from the board's top, downward
STEP = 0.20                                          # cells
REFINE = 0.05                                        # cells, the second pass around each survivor
TOP = 8                                              # candidates kept per side
PROBABILITY = 0.50                                   # the slot classifier's own acceptance, as `align_hold` uses
IOU_BAR = 0.90
GAIN_BAR = 0.20
SHIPPED_HOLD_TERM = 0.150000


def board_frame(state, prepared):
    """The read's own board rectangle, in prepared pixels, from the lattice it returned."""
    lattice = getattr(state.board, "lattice", None) if state.board is not None else None
    if lattice is None:
        return None, None
    origin_x, origin_y = lattice.origin
    u, v = lattice.u, lattice.v
    xs = [origin_x+c*u[0]+r*v[0] for c, r in ((0, 0), (10, 0), (0, 20), (10, 20))]
    ys = [origin_y+c*u[1]+r*v[1] for c, r in ((0, 0), (10, 0), (0, 20), (10, 20))]
    cell = (abs(u[0])+abs(v[1]))/2
    return (min(xs), min(ys), max(xs), max(ys)), cell


def candidates(board, cell):
    """Every declared candidate slot, in prepared pixels, with its own parameterisation kept."""
    left, top, right, bottom = board
    rows = []
    for side in (-1, 1):
        for ratio in ICON_RATIOS:
            icon = cell*ratio
            width, height = 4*icon+8, 2*icon+4
            for column in np.arange(X_RANGE[0], X_RANGE[1]+1e-9, STEP):
                for row in np.arange(Y_RANGE[0], Y_RANGE[1]+1e-9, STEP):
                    x0 = (left-column*cell) if side < 0 else (right+column*cell)
                    y0 = top+row*cell
                    rows.append(((x0, y0, x0+width, y0+height), side, float(column), float(row), icon))
    return rows


def refine(box, side, column, row, icon, cell, keep):
    left, top = box[0], box[1]
    width, height = box[2]-box[0], box[3]-box[1]
    rows = []
    for dcolumn in (-keep, 0., keep):
        for drow in (-keep, 0., keep):
            x0 = left+dcolumn*cell
            y0 = top+drow*cell
            rows.append(((x0, y0, x0+width, y0+height), side, column+dcolumn, row+drow, icon))
    return rows


def detect(model, prepared, board, cell):
    """The strongest candidate slots per side, by the shipped classifier's own probability."""
    rows = candidates(board, cell)
    sampler = _Sampler(prepared.pixels, PanelConfig().slot_width, PanelConfig().slot_height)
    mass, probability = _slot_scores(model, sampler, [row[0] for row in rows])[:2]
    chosen = []
    for side in (-1, 1):
        index = [position for position, row in enumerate(rows) if row[1] == side]
        order = torch.argsort(probability[index], descending=True)[:TOP].tolist()
        picked = []
        for position in order:
            row = rows[index[position]]
            if float(probability[index[position]]) < PROBABILITY:
                continue
            picked.append(row)
        for row in picked:
            chosen.append(row)
    pass_two = [row for row in chosen
                for row in refine(row[0], row[1], row[2], row[3], row[4], cell, REFINE)]
    if not pass_two:
        return []
    mass, probability = _slot_scores(model, sampler, [row[0] for row in pass_two])[:2]
    survivors = []
    for position, row in enumerate(pass_two):
        if float(probability[position]) < PROBABILITY:
            continue
        survivors.append({"box": [float(value) for value in row[0]], "side": row[1],
                          "column": row[2], "row": row[3], "icon": row[4],
                          "probability": float(probability[position])})
    survivors.sort(key=lambda row: row["probability"], reverse=True)
    return survivors


def hold_read(survivors, source, shapes):
    """The hold panel by relation: the column with one slot. Ties go to the strongest slot."""
    columns = {}
    for row in survivors:
        columns.setdefault(row["side"], []).append(row)
    singles = [(side, group[0]) for side, group in columns.items() if len(group) == 1]
    if not singles:
        return None, {"columns": {str(side): len(group) for side, group in columns.items()}}
    singles.sort(key=lambda item: item[1]["probability"], reverse=True)
    side, best = singles[0]
    guess, score = silhouette_guess(source, best["box"], shapes, (0, 0, 0, 0))
    return {"box": best["box"], "side": side, "guess": guess, "score": score,
            "probability": best["probability"]}, {"columns": {str(s): len(g) for s, g in columns.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    model = read_parser.panel.model
    shapes = patterns()
    records = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(4 if arguments.pilot else arguments.boards):
            seed = SEED_BASE+client_index*STRIDE+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            state = read_parser.parse_image(drawn.image)
            board, cell = board_frame(state, prepared)
            record = {"client": client.name, "seed": seed, "cell": cell,
                      "world": "empty" if world.hold is None else world.hold}
            box = true_slot_box(drawn, client)
            scale = float(drawn.meta.get("resample_scale") or 1.)
            record["declared_slot"] = None if box is None else [
                box[0]*prepared.scale_x, box[1]*prepared.scale_y,
                box[2]*prepared.scale_x, box[3]*prepared.scale_y]
            if board is None:
                record["frame"] = None
                records.append(record)
                continue
            record["board"] = [float(value) for value in board]
            survivors = detect(model, prepared, board, cell)
            record["survivors"] = len(survivors)
            hold, structure = hold_read(survivors, prepared.pixels, shapes)
            record["structure"] = structure
            if hold is not None:
                record["read"] = {key: hold[key] for key in ("side", "guess", "score", "probability")}
                record["iou"] = (union_iou(hold["box"], record["declared_slot"])
                                 if record["declared_slot"] else None)
            records.append(record)
        print(f"  {client.name}: {len(records)} boards, {time.perf_counter()-started:.1f} s", flush=True)

    scored = [row for row in records if row.get("declared_slot") is not None]
    summary = {"boards": len(records), "with_frame": sum(1 for row in records if row.get("board")),
               "slots_found": sum(1 for row in scored if row.get("iou") is not None),
               "slot_at_iou_half": sum(1 for row in scored if (row.get("iou") or 0.) >= .5)}
    per_client = {}
    for client in sorted({row["client"] for row in records}):
        rows = [row for row in scored if row["client"] == client]
        found = [row for row in rows if row.get("iou") is not None]
        hits = sum(1 for row in rows if (row.get("iou") or 0.) >= .5)
        named = sum(1 for row in rows if row.get("read") and row["read"]["guess"] == row["world"])
        per_client[client] = {"boards": len(rows), "found": len(found), "slot_at_iou_half": hits,
                              "share": hits/len(rows) if rows else None,
                              "median_iou": float(np.median([row["iou"] for row in found])) if found else None,
                              "named": named, "accuracy": named/len(rows) if rows else None,
                              "baseline": SHIPPED_HOLD.get(client, SHIPPED_HOLD_TERM)}
    baseline = SHIPPED_HOLD_TERM
    pooled = float(np.mean([row["accuracy"]-row["baseline"] for row in per_client.values()])) if per_client else None
    report = {"experiment": "EXP-177", "git": git_state(), "pilot": bool(arguments.pilot),
              "boards": arguments.boards, "summary": summary, "per_client": per_client,
              "pooled_difference": pooled, "seconds": round(time.perf_counter()-started, 3),
              "candidates": {"icon_ratios": list(ICON_RATIOS), "x_range": list(X_RANGE),
                             "y_range": list(Y_RANGE), "step": STEP, "refine": REFINE, "top": TOP,
                             "probability": PROBABILITY, "identity": "a column with one slot is the hold"},
              "records": records}
    path = arguments.report or (ROOT / "docs" / ("exp177-board-relative-pilot.json" if arguments.pilot
                                                 else "exp177-board-relative.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"summary": summary, "per_client": per_client, "pooled": pooled}, indent=1))
    print(f"pilot={arguments.pilot} seconds={report['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
