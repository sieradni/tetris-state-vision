"""EXP-184: a scale search on the accepted box, on EXP-183's side-aware head, with no refit.

EXP-183's head puts its strongest `hold` box on `realmatch_fourwide`'s slot (median `dx` `0.11`, `dy` `0.66` cells) and
reaches IoU `0.16`-`0.31`, so the miss is the box's extent. `scripts/exp184_extent_probe.py` measured why, on `16` boards
of the two held-out real-match clients: the accepted box has the **right aspect** (about `2:1`, like the slot) and the
**wrong size** - the slot is `1.49`-`2.07` times longer than the box on `fourwide` and `0.81`-`1.20` on `fourtris`, and
`IoU = 1/4` where the ratio is `2.0`. The refinement in EXP-179 to EXP-183 jitters **position only** (scale fixed at
`1.0`), so no candidate carries the extent the slot needs.

This instrument changes nothing but that one degree of freedom: the same head (`checkpoints/exp183-side-fit.pt`), the same
candidate grid, the same `0.10`-cell position jitter, the same `0.30` suppression, the same naming read, label scheme and
populations, with an isotropic **scale set** added to the refinement. Threshold calibration, claims, bars and the
per-group report are EXP-182's and EXP-183's.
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
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess, union_iou  # noqa: E402

CACHE = ROOT / "checkpoints" / "exp183-side-fit.pt"
SCALES = (1.0, 1.35, 1.65, 2.0)
THRESHOLDS = cal.THRESHOLDS
FLOOR = cal.FLOOR
REFINE = base.REFINE
TOP = base.TOP
SUPPRESS = cal.SUPPRESS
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
EXTENT_BAR = 1.15                    # slot/box linear ratio; EXP-184's probe measured `2.0` on `fourwide`


def scaled(box, cell, dcolumn, drow, scale):
    """The box moved by a fraction of a cell and grown or shrunk about its own centre."""
    centre_x, centre_y = (box[0]+box[2])/2+cell*dcolumn, (box[1]+box[3])/2+cell*drow
    half_w, half_h = (box[2]-box[0])/2*scale, (box[3]-box[1])/2*scale
    return (centre_x-half_w, centre_y-half_h, centre_x+half_w, centre_y+half_h)


def side_probabilities(detector, pixels, boxes, sides, chunk=1024):
    return previous.side_probabilities(detector, pixels, boxes, sides, chunk)


def read_board(detector, pixels, board, cell, hold, queue, shapes):
    """EXP-183's stored structure with a scale set in the refinement, and the accepted box's extent recorded."""
    rows = base.candidates(board, cell)
    sides = torch.tensor([previous.side_of(row[1]) for row in rows])
    probability = side_probabilities(detector, pixels, [row[0] for row in rows], sides)
    best = int(torch.argmax(probability[:, role.HOLD]))
    best_box = rows[best][0]
    offset = (((best_box[0]+best_box[2])/2-(hold[0]+hold[2])/2)/cell,
              ((best_box[1]+best_box[3])/2-(hold[1]+hold[3])/2)/cell)
    accepted = {}
    for heading in (role.HOLD, role.FIRST, role.LATER):
        order = torch.argsort(probability[:, heading], descending=True)[:TOP].tolist()
        refined, refined_sides = [], []
        for position in order:
            box, side, column, row, icon = rows[position]
            for scale in SCALES:
                for dcolumn in (-REFINE, 0., REFINE):
                    for drow in (-REFINE, 0., REFINE):
                        refined.append((scaled(box, cell, dcolumn, drow, scale), side, column+dcolumn, row+drow, icon))
                        refined_sides.append(previous.side_of(side))
        refined_probability = side_probabilities(detector, pixels, [row[0] for row in refined],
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
    return stored | {"hold_best": {"iou": float(union_iou(best_box, hold)),
                                   "probability": float(probability[best, role.HOLD]),
                                   "offset": [float(offset[0]), float(offset[1])]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--fit-cache", type=Path, default=CACHE)
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    pilot = bool(arguments.pilot)
    boards_each = 2 if pilot else 20
    layouts_each = 2 if pilot else 12
    fitted_each = 2 if pilot else 8

    restored = torch.load(arguments.fit_cache, weights_only=False)
    detector = previous.SideDetector()
    detector.load_state_dict(restored["state"])
    detector.eval()
    counts, losses, fit_seconds = list(restored["counts"]), list(restored["losses"]), float(restored["fit_seconds"])
    print(f"  head restored from {arguments.fit_cache}: {counts} loss {losses[-1]:.4f}", flush=True)

    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, EVAL_SEED_BASE, "held-out real-match", boards_each))
    if not pilot:
        for name in SWAP_CLIENTS:
            client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
            blocks.append((client, base.client_index(client), SWAP_SEED_BASE, "held-out layout", layouts_each))
        for name in FITTED_LAYOUTS:
            client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
            blocks.append((client, base.client_index(client), FIT_SEED_BASE+5000, "fitted layout", fitted_each))
        for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if not client.held_out:
                blocks.append((client, index, FIT_SEED_BASE, "fitted real-match", fitted_each))

    rows = []
    for client, index, seed_base, group, boards in blocks:
        for slot in range(boards):
            seed = seed_base+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            stored = read_board(detector, prepared.pixels, board, cell, hold, queue, shapes)
            rows.append({"client": client.name, "group": group, "seed": seed,
                         "declared_hold": list(hold), "declared_queue": [list(box) for box in queue],
                         "world": "empty" if world.hold is None else world.hold,
                         "cell": float(cell), "grids": {"scale": stored}})
        print(f"  read {client.name}: {len(rows)} boards, {time.perf_counter()-started:.1f} s", flush=True)

    if pilot:
        ratios, ious = [], []
        for row in rows:
            stored = row["grids"]["scale"]
            boxes = cal.boxes_at({"accepted": stored["accepted"]}, 0.20)[role.HOLD]
            if not boxes:
                continue
            box, hold = boxes[0]["box"], row["declared_hold"]
            ious.append(float(union_iou(box, hold)))
            ratios.append((hold[2]-hold[0])/(box[2]-box[0]) if box[2] > box[0] else float("nan"))
        print(json.dumps({"boards": len(rows), "median_slot_over_box_width": float(np.median(ratios)) if ratios else None,
                          "median_iou": float(np.median(ious)) if ious else None,
                          "seconds": round(time.perf_counter()-started, 3)}, indent=1))
        return 0

    table = {}
    for threshold in THRESHOLDS:
        per_client, groups = cal.measure(rows, "scale", threshold)
        table[f"scale@{threshold}"] = {"grid": "scale", "threshold": threshold,
                                       "groups": groups, "per_client": per_client}
    fitted = "fitted layout"
    chosen_key = max(table, key=lambda key: (round(table[key]["groups"][fitted]["hold_share"], 6),
                                             round(table[key]["groups"][fitted]["queue_share"] or 0., 6),
                                             round(table[key]["groups"][fitted]["first_share"] or 0., 6),
                                             table[key]["threshold"]))
    chosen = table[chosen_key]
    groups, per_client = chosen["groups"], chosen["per_client"]
    per_group = {"fitted layouts": {"boards": groups[fitted]["boards"], "hold_share": groups[fitted]["hold_share"],
                                    "queue_share": groups[fitted]["queue_share"],
                                    "first_share": groups[fitted]["first_share"],
                                    "accept_rate": groups[fitted]["accept_rate"],
                                    "naming": groups[fitted]["accuracy"]}}
    for name in ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4"):
        block = per_client[name]
        per_group[name] = {key: block[key] for key in
                           ("boards", "hold_share", "queue_share", "first_share", "accept_rate", "accuracy")}
        per_group[name]["naming"] = per_group[name].pop("accuracy")
    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled_naming = float(np.mean([per_client[name]["accuracy"] for name in held_out])) if held_out else None

    unseen = [row for row in rows if row["group"] == "held-out layout"]
    offsets = [abs(row["grids"]["scale"]["hold_best"]["offset"][0]) for row in unseen]
    median_offset = float(np.median(offsets)) if offsets else None
    unreached = sum(1 for row in unseen if row["grids"]["scale"]["hold_best"]["iou"] >= .5)
    extent = {}
    for name in ("realmatch_fourwide", "realmatch_fourtris"):
        ratios = []
        for row in rows:
            if row["client"] != name:
                continue
            boxes = cal.boxes_at(row["grids"]["scale"], table[chosen_key]["threshold"])[role.HOLD]
            if not boxes:
                continue
            box, hold = boxes[0]["box"], row["declared_hold"]
            if box[2] > box[0]:
                ratios.append((hold[2]-hold[0])/(box[2]-box[0]))
        extent[name] = float(np.median(ratios)) if ratios else None

    claims = {
        "the_hold_box_beats_the_deployed_read": {
            "claim": "`fourtris`, `fourwide`, `minimal_light_v4` and `custom_tile_v4` each reach `0.50` of their boards "
                     "with a hold box at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_client": {name: per_group[name]["hold_share"] for name in
                           ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")}},
        "the_hold_does_not_regress_on_the_fitted_layouts": {
            "claim": "the seven fitted layouts keep EXP-180's `0.839` hold box share",
            "bar": FITTED_HOLD_BAR, "measured": per_group["fitted layouts"]["hold_share"]},
        "the_queue_head_recovers_the_queue_slots": {
            "claim": "every group recovers `0.50` of its declared queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR, "per_group": {name: per_group[name]["queue_share"] for name in per_group}},
        "the_first_queue_slot_is_found": {
            "claim": "every group recovers `0.50` of its first queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR, "per_group": {name: per_group[name]["first_share"] for name in per_group}},
        "the_hold_is_named": {
            "claim": "each held-out real-match client names `0.50` of its boards and the pool names `0.455638`",
            "bar": NAMING_BAR, "pooled_bar": POOLED_NAMING_BAR,
            "per_client": {name: per_client[name]["accuracy"] for name in held_out}, "pooled": pooled_naming},
    }
    for name, claim in claims.items():
        if name == "the_hold_does_not_regress_on_the_fitted_layouts":
            claim["verdict"] = "met" if (claim["measured"] or 0.) >= claim["bar"] else "refused"
        elif name == "the_hold_is_named":
            claim["verdict"] = "met" if (all((value or 0.) >= NAMING_BAR for value in claim["per_client"].values())
                                         and (claim["pooled"] or 0.) >= POOLED_NAMING_BAR) else "refused"
        elif name == "the_hold_box_beats_the_deployed_read":
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"]
                                            for value in claim["per_client"].values()) else "refused"
        else:
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"]
                                            for value in claim["per_group"].values()) else "refused"
    gates = {
        "the_head_is_exp183s_unrefit": bool(counts == [27000, 1010, 218, 800] and abs(losses[-1]-0.03662628597634182) < 1e-9),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_scale_set_is_the_declared_one": list(SCALES) == [1.0, 1.35, 1.65, 2.0],
        "the_calibration_read_the_fitted_groups_only": bool(fitted in groups and chosen["grid"] == "scale"),
        "every_board_has_a_declared_hold": bool(all(row["declared_hold"] for row in rows)),
        "population_is_the_declared_block": bool(
            len(per_client) == len(REAL_MATCH_CLIENTS_V4)+len(FITTED_LAYOUTS)+len(SWAP_CLIENTS)),
        "the_label_scheme_is_exp181s": bool(list(role.ROLES) == ["background", "hold", "first_queue", "later_queue"]
                                            and bool(PIECES)),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else ("scale-generalizes" if met == 5 else "scale-partial" if met >= 3 else "scale-fails")
    report = {"experiment": "EXP-184", "git": git_state(),
              "form": {"crop": list(base.CROP), "scales": list(SCALES), "top": TOP, "refine": REFINE,
                       "per_candidate": len(SCALES)*9, "suppress": SUPPRESS, "counts": counts,
                       "loss_last": losses[-1], "fit_seconds": fit_seconds, "cache": str(arguments.fit_cache)},
              "calibration": {"chosen": chosen_key,
                              "rule": "highest fitted-layout hold share, then queue, then first queue, then the higher "
                                      "threshold",
                              "table": {key: {"threshold": value["threshold"],
                                              "fitted_layouts": {k: value["groups"][fitted][k] for k in
                                                                 ("hold_share", "queue_share", "first_share")},
                                              "fourwide": value["per_client"]["realmatch_fourwide"]["hold_share"],
                                              "minimal_light_v4": value["per_client"]["minimal_light_v4"]["hold_share"],
                                              "custom_tile_v4": value["per_client"]["custom_tile_v4"]["hold_share"]}
                                        for key, value in table.items()}},
              "per_group": per_group, "per_client": per_client, "claims": claims, "gates": gates, "void": void,
              "determination": determination, "pooled_naming_held_out": pooled_naming,
              "geometry": {"unseen_boards": len(unseen), "median_abs_horizontal_offset_cells": median_offset,
                           "unseen_hold_best_reached": unreached,
                           "exp182_median_abs_horizontal_offset_cells": 22.7,
                           "exp183_median_abs_horizontal_offset_cells": 24.09},
              "extent": {"median_slot_over_box_width": extent, "bar": EXTENT_BAR,
                         "exp184_probe": {"realmatch_fourwide": 2.0, "realmatch_fourtris": 1.347}},
              "rows": [{key: value for key, value in row.items() if key != "grids"}
                       | {"hold_best": row["grids"]["scale"]["hold_best"]} for row in rows],
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / ("exp184-scale-search-pilot.json" if pilot
                                                 else "exp184-scale-search.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": void, "determination": determination,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "chosen": chosen_key, "per_group": per_group, "extent": extent,
                      "median_offset": median_offset, "pooled_naming": pooled_naming,
                      "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
