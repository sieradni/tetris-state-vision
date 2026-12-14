"""EXP-185: where the confident `hold` box lands, and whether the candidate pool can express the slot at all.

EXP-182 to EXP-184 spent four search terms - the accept threshold, the candidate grid, the board side and the box extent -
and every one of them was refused. EXP-185 stops searching and diagnoses instead, on the unmodified head
(`checkpoints/exp183-side-fit.pt`) and the unmodified search, with no fit, no threshold change and no domain change.

For every board of the declared population it records, in board coordinates:

* the playfield rectangle the shipped read returns, and the cell pitch;
* the declared hold slot and every declared queue slot (the renderer's own boxes);
* the strongest `hold` box the head produces, and which of those regions it is on - the hold, a queue slot, the playfield
  interior, or none of them - with its offset in cells;
* the **candidate-pool ceiling**: the best IoU any candidate in the search's own pool reaches with the true hold slot, and
  the rank of that candidate in the head's `hold` order. A ceiling below `0.5` on a board means no head could admit a
  correct hold box there at this bar, so a miss there is a statement about the pool and not about the score.

The per-group read (hold, queue, first queue, accept rate, naming) is EXP-183's measurement, run again on the same
population and seeds so the report is self-contained.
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
OFFSET_MEDIAN_BAR = 22.7            # EXP-182's never-fitted median, in cells
RANK_BAR = 10                       # a `hold` candidate good enough to be the slot but ranked below this is a selection miss
CEILING_SHARE = 0.50                # a group whose pool reaches `0.5` on fewer boards than this has a pool barrier


def inside(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def centre(box):
    return (box[0]+box[2])/2, (box[1]+box[3])/2


def read_board(detector, pixels, board, cell, hold, queue, shapes):
    """EXP-183's stored structure plus the diagnostic: where the box is, and what the pool can reach."""
    rows = base.candidates(board, cell)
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
    centre_x, centre_y = centre(best_box)
    region = "elsewhere"
    if float(union_iou(best_box, hold)) >= IOU_BAR:
        region = "hold"
    elif queue_overlaps and max(queue_overlaps) >= IOU_BAR:
        region = "queue_%d" % int(np.argmax(queue_overlaps))
    elif inside((centre_x, centre_y), board):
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
        "region": region,
        "queue_overlap": queue_overlaps,
        "inside_playfield": bool(inside((centre_x, centre_y), board)),
        "centre_cells_from_board": float((centre_x-(board[0]+board[2])/2)/cell),
        "pool_ceiling": {"iou": float(ceiling), "rank": int(ceiling_rank), "pool": len(rows),
                         "met": bool(ceiling >= IOU_BAR)},
        "slot_cells": [float((hold[2]-hold[0])/cell), float((hold[3]-hold[1])/cell)],
        "largest_candidate_cells": float(max(max(row[0][2]-row[0][0], row[0][3]-row[0][1]) for row in rows)/cell),
    }
    return stored


def group_summary(rows, group):
    members = [row for row in rows if row["group"] == group]
    if not members:
        return None
    diagnosis = [row["grids"]["pool"]["diagnosis"] for row in members]
    ceilings = [entry["pool_ceiling"]["iou"] for entry in diagnosis]
    met = [entry["pool_ceiling"]["met"] for entry in diagnosis]
    ranks = [entry["pool_ceiling"]["rank"] for entry in diagnosis if entry["pool_ceiling"]["met"]]
    regions = {}
    for entry in diagnosis:
        regions[entry["region"]] = regions.get(entry["region"], 0)+1
    return {"boards": len(members), "pool_ceiling_median": float(np.median(ceilings)),
            "pool_ceiling_met_share": float(np.mean(met)),
            "pool_ceiling_met": int(sum(met)),
            "pool_ceiling_best_rank_median": float(np.median(ranks)) if ranks else None,
            "regions": regions,
            "slot_cells_median": [float(np.median([entry["slot_cells"][0] for entry in diagnosis])),
                                  float(np.median([entry["slot_cells"][1] for entry in diagnosis]))],
            "largest_candidate_cells_median": float(np.median([entry["largest_candidate_cells"]
                                                               for entry in diagnosis])),
            "median_abs_horizontal_offset_cells": float(np.median(
                [abs(row["grids"]["pool"]["hold_best"]["offset"][0]) for row in members]))}


PART_GROUPS = {1: ("fitted layout", "fitted real-match"),
               2: ("held-out real-match",),
               3: ("held-out layout",)}


def collect(part, pilot, started, clients=None):
    """Read the declared population's boards for one launch block."""
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.set_num_threads(2)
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
    wanted = PART_GROUPS[part]
    blocks = [block for block in blocks if block[3] in wanted]
    if clients:
        wanted_names = {name.strip() for name in clients.split(",") if name.strip()}
        blocks = [block for block in blocks if block[0].name in wanted_names]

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


def analyse(rows, form, started):
    """Every summary, gate and claim, from the merged per-board rows."""
    counts, losses = form["counts"], [form["loss_last"]]
    table = {}
    for threshold in THRESHOLDS:
        per_client, groups = cal.measure(rows, "pool", threshold)
        table[f"pool@{threshold}"] = {"threshold": threshold, "groups": groups, "per_client": per_client}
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
        per_group[name] = {"boards": block["boards"], "hold_share": block["hold_share"],
                           "queue_share": block["queue_share"], "first_share": block["first_share"],
                           "accept_rate": block["accept_rate"], "naming": block["accuracy"]}
    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled_naming = float(np.mean([per_client[name]["accuracy"] for name in held_out])) if held_out else None

    by_group = {group: group_summary(rows, group) for group in
                ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout")}
    per_held = {}
    for name in ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4"):
        members = [row for row in rows if row["client"] == name]
        diagnosis = [row["grids"]["pool"]["diagnosis"] for row in members]
        ceilings = [entry["pool_ceiling"]["iou"] for entry in diagnosis]
        ranks = [entry["pool_ceiling"]["rank"] for entry in diagnosis if entry["pool_ceiling"]["met"]]
        per_held[name] = {
            "boards": len(members),
            "pool_ceiling_median": float(np.median(ceilings)),
            "pool_ceiling_met_share": float(np.mean([entry["pool_ceiling"]["met"] for entry in diagnosis])),
            "pool_ceiling_met": int(sum(entry["pool_ceiling"]["met"] for entry in diagnosis)),
            "pool_ceiling_best_rank_median": float(np.median(ranks)) if ranks else None,
            "regions": {region: sum(1 for entry in diagnosis if entry["region"] == region)
                        for region in sorted({entry["region"] for entry in diagnosis})},
            "median_abs_horizontal_offset_cells": float(np.median(
                [abs(row["grids"]["pool"]["hold_best"]["offset"][0]) for row in members])),
            "slot_cells_median": [float(np.median([entry["slot_cells"][0] for entry in diagnosis])),
                                  float(np.median([entry["slot_cells"][1] for entry in diagnosis]))],
            "largest_candidate_cells_median": float(np.median([entry["largest_candidate_cells"]
                                                               for entry in diagnosis]))}
    never = [abs(row["grids"]["pool"]["hold_best"]["offset"][0]) for row in rows
             if row["group"] == "held-out layout"]
    never_offset = float(np.median(never)) if never else None

    barrier = [name for name in ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")
               if per_held[name]["pool_ceiling_met_share"] < CEILING_SHARE]
    selection = [name for name in per_held
                 if per_held[name]["pool_ceiling_best_rank_median"] is not None
                 and per_held[name]["pool_ceiling_best_rank_median"] > RANK_BAR]
    if barrier:
        binding, arm = "the candidate pool", "none"
    elif selection:
        binding, arm = "the selection", "board-anchored disambiguation from the fitted groups"
    else:
        binding, arm = "the score's ranking", "none"

    claims = {
        "the_hold_box_beats_the_deployed_read": {
            "claim": "`fourtris`, `fourwide`, `minimal_light_v4` and `custom_tile_v4` each reach `0.50`",
            "bar": IOU_BAR,
            "per_client": {name: per_group[name]["hold_share"] for name in
                           ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")}},
        "the_hold_does_not_regress_on_the_fitted_layouts": {
            "claim": "the seven fitted layouts keep `0.839`", "bar": FITTED_HOLD_BAR,
            "measured": per_group["fitted layouts"]["hold_share"]},
        "the_queue_head_recovers_the_queue_slots": {
            "claim": "every group recovers `0.50` of its declared queue slots", "bar": IOU_BAR,
            "per_group": {name: per_group[name]["queue_share"] for name in per_group}},
        "the_first_queue_slot_is_found": {
            "claim": "every group recovers `0.50` of its first queue slots", "bar": IOU_BAR,
            "per_group": {name: per_group[name]["first_share"] for name in per_group}},
        "the_hold_is_named": {
            "claim": "each held-out real-match client names `0.50` and the pool names `0.455638`",
            "bar": NAMING_BAR, "pooled_bar": POOLED_NAMING_BAR,
            "per_client": {name: per_client[name]["accuracy"] for name in held_out}, "pooled": pooled_naming},
        "the_pool_can_express_the_slot": {
            "claim": "on every bar client, at least `0.50` of boards carry a candidate that reaches IoU `0.5` with the "
                     "true hold slot, so a miss is the score's and not the pool's",
            "bar": CEILING_SHARE, "per_client": {name: per_held[name]["pool_ceiling_met_share"] for name in per_held}},
        "the_offset_shrinks_below_exp182": {
            "claim": "the never-fitted median absolute horizontal offset is below EXP-182's `22.7` cells",
            "bar": OFFSET_MEDIAN_BAR, "measured": never_offset},
    }
    for name, claim in claims.items():
        if name == "the_hold_is_named":
            claim["verdict"] = "met" if (all((value or 0.) >= NAMING_BAR for value in claim["per_client"].values())
                                         and (claim["pooled"] or 0.) >= POOLED_NAMING_BAR) else "refused"
        elif name in ("the_hold_does_not_regress_on_the_fitted_layouts",):
            claim["verdict"] = "met" if (claim["measured"] or 0.) >= claim["bar"] else "refused"
        elif name == "the_offset_shrinks_below_exp182":
            claim["verdict"] = "met" if (claim["measured"] or 99.) < claim["bar"] else "refused"
        elif name in ("the_hold_box_beats_the_deployed_read", "the_pool_can_express_the_slot"):
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"]
                                            for value in claim["per_client"].values()) else "refused"
        else:
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"]
                                            for value in claim["per_group"].values()) else "refused"
    gates = {
        "the_head_is_exp183s_unrefit": bool(counts == [27000, 1010, 218, 800]),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_search_is_exp179s": bool(base.ICON_RATIOS == (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
                                      and base.STEP == 0.5 and base.X_RANGE == (0.0, 6.0)),
        "the_diagnosis_read_every_board": bool(all("diagnosis" in row["grids"]["pool"] for row in rows)),
        "every_board_has_a_declared_hold_and_a_playfield": bool(
            all(row["declared_hold"] and row["playfield"] for row in rows)),
        "population_is_the_declared_block": bool(
            len(per_client) == len(REAL_MATCH_CLIENTS_V4)+len(FITTED_LAYOUTS)+len(SWAP_CLIENTS)),
        "the_label_scheme_is_exp181s": bool(list(role.ROLES) == ["background", "hold", "first_queue", "later_queue"]
                                            and bool(PIECES)),
    }
    void = not all(gates.values())
    report = {"experiment": "EXP-185", "git": git_state(),
              "form": {"crop": list(base.CROP), "counts": counts, "loss_last": losses[-1],
                       "candidate_pool": {"icon_ratios": list(base.ICON_RATIOS), "x_range": list(base.X_RANGE),
                                          "y_range": list(base.Y_RANGE), "step": base.STEP},
                       "refine": REFINE, "top": TOP},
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
              "diagnosis": {"by_group": by_group, "per_client": per_held,
                            "never_fitted_offset_median": never_offset,
                            "binding": binding, "arm": arm,
                            "rules": {"rank_bar": RANK_BAR, "ceiling_share": CEILING_SHARE,
                                      "offset_bar": OFFSET_MEDIAN_BAR}},
              "pooled_naming_held_out": pooled_naming,
              "rows": [{key: value for key, value in row.items() if key != "grids"}
                       | {"hold_best": row["grids"]["pool"]["hold_best"],
                          "diagnosis": row["grids"]["pool"]["diagnosis"]} for row in rows],
              "seconds": round(time.perf_counter()-started, 3)}
    print(json.dumps({"gates": gates, "void": void, "binding": binding, "arm": arm,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "chosen": chosen_key, "per_group": per_group, "per_held": per_held,
                      "by_group": by_group, "never_offset": never_offset, "pooled_naming": pooled_naming,
                      "seconds": report["seconds"]}, indent=1))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--part", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument("--clients", type=str, default=None,
                        help="comma-separated client names; one short launch block each")
    parser.add_argument("--merge", type=Path, nargs="+", default=None)
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)

    if arguments.merge:
        rows, form = [], None
        for path in arguments.merge:
            part_report = json.loads(Path(path).read_text(encoding="utf-8"))
            if form is None:
                form = {"counts": part_report["form"]["counts"], "loss_last": part_report["form"]["loss_last"]}
            for row in part_report["rows"]:
                pool = row["pool"]
                pool["accepted"] = {int(heading): value for heading, value in pool["accepted"].items()}
                pool["naming"] = {float(threshold): value for threshold, value in pool["naming"].items()}
                rows.append({**{key: value for key, value in row.items() if key != "pool"}, "grids": {"pool": pool}})
        report = analyse(rows, form, started)
        report["merged_from"] = [str(path) for path in arguments.merge]
    else:
        part = arguments.part or (2 if arguments.pilot else 1)
        rows, form = collect(part, bool(arguments.pilot), started, arguments.clients)
        if arguments.pilot:
            summary = {group: group_summary(rows, group) for group in PART_GROUPS[part]}
            print(json.dumps({"boards": len(rows), "groups": summary,
                              "seconds": round(time.perf_counter()-started, 3)}, indent=1))
            return 0
        if arguments.part is not None:
            block = {"part": arguments.part, "form": form,
                     "rows": [{key: value for key, value in row.items() if key != "grids"}
                              | {"pool": row["grids"]["pool"]} for row in rows]}
            path = arguments.report or (ROOT / "docs" / ("exp185-pool-diagnostic-part%d.json" % arguments.part))
            if arguments.clients and arguments.report is None:
                path = ROOT / "docs" / ("exp185-slice-%s.json" % arguments.clients.split(",")[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(block, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
            print(f"  part {arguments.part} rows written to {path}: {len(rows)} boards", flush=True)
            return 0
        report = analyse(rows, form, started)

    if arguments.report is not None:
        path = arguments.report
    elif arguments.merge:
        path = ROOT / "docs" / "exp185-pool-diagnostic.json"
    else:
        path = ROOT / "docs" / ("exp185-pool-diagnostic-part%d.json" % (arguments.part or 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(f"  report written to {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
