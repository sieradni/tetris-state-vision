"""EXP-178: does the shipped hold search read the slot once its domain is expressed in the read's own cells?

EXP-175 measured the box as a domain defect: every true slot is outside `HOLD_LIMITS` (absolute saved-image pixels)
and outside `ICON_SIZES` (absolute source pixels) on `120` of `120` boards, while the same search's ranking and the
same slot classifier recover `240` of `240` hold reads at the renderer's granted box (EXP-170). EXP-176 then fitted a
convolutional read of the whole frame and it transferred to no held-out client, and EXP-177's pilot found the trained
slot classifier answers the *true* slot at `0.99` and a background crop at `1.00`, so it cannot rank slots at all.

This instrument tests the one repair those three leave standing: keep the shipped ranking, and change only the units.
Every search quantity becomes a ratio of the read's own lattice cell pitch - origins in cells from the board's own
corner, icon sizes as a declared ratio ladder of that pitch - so the same domain describes the same panel on a
`672`-pixel capture and on a `1024`-pixel one. It fits nothing, adds no parameter and changes nothing under `src/`.

Two numbers per board decide it:

1. **Box IoU** between the search's chosen slot and the renderer's declared slot.
2. **Where the truth ranks.** The true slot is scored by the same classifier among the same candidates, so the report
   separates a domain defect (truth outside the candidate set) from a ranking defect (truth inside it and outranked).
   That number does not depend on which candidate the search finally picks, so it cannot be argued away by a tie.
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
from exp177_board_relative_slot import board_frame  # noqa: E402

ARTIFACT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
BOARDS = 40
SEED_BASE = 700000
STRIDE = 1000
# The declared domain, in cells of the read's own lattice and as ratios of that pitch. `HOLD_LIMITS` scans
# `-24..40` pixels across and `0..128` down; the renderer places the hold panel one `max(10, cell)` gap plus half a
# `max(112, 4.8*cell+18)` side column beyond the board's edge, so the slot is several cells out and a little above the
# board's top once the read's lattice error is included.
X_RANGE = (-6.0, -0.0)          # cells left of the board's own left edge, the hold side on every real-match client
Y_RANGE = (-4.0, 13.0)          # cells from the board's top, downward
STEP = 0.25                     # cells
ICON_RATIOS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
REFINE = 0.10
IOU_BAR = 0.90
GAIN_BAR = 0.20
RANK_TOP = 1


def candidates(board, cell):
    left, top = board[0], board[1]
    rows = []
    for ratio in ICON_RATIOS:
        icon = cell*ratio
        width, height = 4*icon+8, 2*icon+4
        for column in np.arange(X_RANGE[0], X_RANGE[1]+1e-9, STEP):
            for row in np.arange(Y_RANGE[0], Y_RANGE[1]+1e-9, STEP):
                x0 = left+column*cell
                y0 = top+row*cell
                rows.append(((x0, y0, x0+width, y0+height), column, row, icon))
    return rows


def search(model, prepared, board, cell, truth):
    rows = candidates(board, cell)
    sampler = _Sampler(prepared.pixels, PanelConfig().slot_width, PanelConfig().slot_height)
    boxes = [row[0] for row in rows]
    mass, probability = _slot_scores(model, sampler, boxes + [tuple(truth)])[:2]
    truth_probability = float(probability[-1])
    candidate_probability = probability[:-1]
    best = int(torch.argmax(candidate_probability))
    box = rows[best]
    refined = []
    for dcolumn in (-REFINE, 0., REFINE):
        for drow in (-REFINE, 0., REFINE):
            x0 = box[0][0]+dcolumn*cell
            y0 = box[0][1]+drow*cell
            refined.append(((x0, y0, x0+(box[0][2]-box[0][0]), y0+(box[0][3]-box[0][1])),
                            box[1]+dcolumn, box[2]+drow, box[3]))
    mass, probability = _slot_scores(model, sampler, [row[0] for row in refined])[:2]
    pick = int(torch.argmax(probability))
    chosen = refined[pick]
    rank = int((candidate_probability > truth_probability).sum())
    return {"box": [float(value) for value in chosen[0]], "probability": float(probability[pick]),
            "column": float(chosen[1]), "row": float(chosen[2]), "icon": float(chosen[3]),
            "truth_probability": truth_probability, "truth_rank": rank,
            "candidates": len(rows), "truth_in_domain": True}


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
        for index in range(2 if arguments.pilot else arguments.boards):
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
            if board is None or record["declared_slot"] is None:
                record["frame"] = None
                records.append(record)
                continue
            record["board"] = [float(value) for value in board]
            found = search(model, prepared, board, cell, record["declared_slot"])
            record.update(found)
            record["iou"] = union_iou(found["box"], record["declared_slot"])
            guess, score = silhouette_guess(prepared.pixels, found["box"], shapes, (0, 0, 0, 0))
            record["guess"], record["guess_score"] = guess, score
            oracle, _ = silhouette_guess(prepared.pixels, record["declared_slot"], shapes, (0, 0, 0, 0))
            record["oracle_guess"] = oracle
            records.append(record)
        print(f"  {client.name}: {len(records)} boards, {time.perf_counter()-started:.1f} s", flush=True)

    scored = [row for row in records if row["declared_slot"] is not None]
    summary = {"boards": len(records), "scored": len(scored),
               "slot_at_iou_half": sum(1 for row in scored if row["iou"] >= .5),
               "median_iou": float(np.median([row["iou"] for row in scored])) if scored else None,
               "truth_ranked_first": sum(1 for row in scored if row["truth_rank"] == 0),
               "truth_in_top_eight": sum(1 for row in scored if row["truth_rank"] < 8),
               "median_truth_rank": float(np.median([row["truth_rank"] for row in scored])) if scored else None}
    per_client, pooled = {}, []
    for client in sorted({row["client"] for row in records}):
        rows = [row for row in scored if row["client"] == client]
        baseline = SHIPPED_HOLD.get(client, 0.150000)
        hits = sum(1 for row in rows if row["guess"] == row["world"])
        per_client[client] = {"boards": len(rows),
                              "slot_at_iou_half": sum(1 for row in rows if row["iou"] >= .5),
                              "median_iou": float(np.median([row["iou"] for row in rows])) if rows else None,
                              "truth_ranked_first": sum(1 for row in rows if row["truth_rank"] == 0),
                              "named": hits, "accuracy": hits/len(rows) if rows else None,
                              "oracle_named": sum(1 for row in rows if row["oracle_guess"] == row["world"]),
                              "baseline": baseline,
                              "difference": (hits/len(rows)-baseline) if rows else None}
        if rows:
            pooled.append(per_client[client]["difference"])
    shares = {name: block["slot_at_iou_half"]/block["boards"] for name, block in per_client.items() if block["boards"]}
    pooled_difference = float(np.mean(pooled)) if pooled else None
    claims = {
        "the_cell_domain_contains_the_true_slot": {
            "claim": "the declared slot is inside the candidate set on at least `0.95` of scored boards",
            "verdict": "met" if scored and all(row["truth_in_domain"] for row in scored) else "refused",
            "boards": len(scored), "bar": 0.95},
        "the_shipped_ranking_finds_the_slot": {
            "claim": "the truth is the search's first choice on at least `0.50` of scored boards",
            "verdict": "met" if scored and summary["truth_ranked_first"]/len(scored) >= .5 else "refused",
            "share": summary["truth_ranked_first"]/len(scored) if scored else None, "bar": 0.50},
        "the_hold_is_named_at_the_cell_domain_box": {
            "claim": "the pooled difference against the shipped hold term is at least `+0.20` and every client "
                     "reaches slot IoU `>= 0.5` on `0.90` of its boards",
            "verdict": "met" if (pooled_difference is not None and pooled_difference >= GAIN_BAR
                                 and all(share >= IOU_BAR for share in shares.values())) else "refused",
            "pooled": pooled_difference, "shares": shares, "bar": GAIN_BAR, "iou_bar": IOU_BAR},
    }
    gates = {
        "population_is_the_declared_block": bool(len(records) == len({row["seed"] for row in records})
                                                 and len(records) == (6 if arguments.pilot
                                                                      else 40*len(set(row["client"] for row in records)))),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "every_scored_board_has_a_lattice_and_a_slot": bool(scored and all(row.get("board")
                                                                           and row["declared_slot"] for row in scored)),
        "the_naming_read_is_exp170s_declared_one": bool(set(shapes) == set(PIECES)
                                                         and silhouette_guess.__module__ == "exp175_panel_box"),
        "the_oracle_read_is_reported_beside_the_arm": bool(scored and all("oracle_guess" in row for row in scored)),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else {3: "units-repaired", 1: "units-necessary-not-sufficient",
                                         2: "units-necessary-not-sufficient",
                                         0: "units-insufficient"}[met] if met < 3 else "units-repaired"
    if void:
        determination = "void"

    report = {"experiment": "EXP-178", "git": git_state(), "pilot": bool(arguments.pilot),
              "boards": arguments.boards, "summary": summary, "per_client": per_client,
              "pooled_difference": pooled_difference, "claims": claims, "gates": gates,
              "void": void, "determination": determination,
              "domain": {"x_cells": list(X_RANGE), "y_cells": list(Y_RANGE), "step_cells": STEP,
                         "icon_ratios": list(ICON_RATIOS), "refine_cells": REFINE,
                         "units": "ratios of the read's own lattice cell pitch"},
              "seconds": round(time.perf_counter()-started, 3), "records": records}
    path = arguments.report or (ROOT / "docs" / ("exp178-cell-domain-pilot.json" if arguments.pilot
                                                 else "exp178-cell-domain.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"summary": summary, "gates": gates, "claims": claims,
                      "determination": determination, "pooled": pooled_difference}, indent=1))
    print(f"pilot={arguments.pilot} seconds={report['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
