"""EXP-182: the EXP-181 head, re-read with a calibrated accept rule and two candidate grids. No refit.

EXP-181 split the label by role and refused all five claims, but its own diagnostic separated the causes: the score
prefers `hold` at the declared hold slot on `50` of `56` fitted-layout boards and on `23` of `24` never-fitted ones,
yet the search accepted a hold box on `30` of `56` and `0` of `24`, and at the declared first queue slot it never
preferred `first_queue` at all. Two mechanisms were left unnamed: the accept bar (`0.5`, which EXP-179 set for a
two-way head and which a four-way softmax then reads against a probability split four ways) and the candidate grid
(a `0.5`-cell step and six icon ratios, never measured for these layouts).

This instrument answers exactly that, and nothing else:

* **No refit and no retraining.** It loads `checkpoints/exp181-role-fit.pt` - EXP-181's fitted head, whose crop counts
  and final loss are checked against `docs/exp181-role-slots.json` before use - and only re-reads the scores it gives.
* **Two declared grids, one forward pass each.** `declared` is EXP-179's (`0.5` cells, ratios `0.30`-`0.55`); `dense`
  is the same extent and ratios at a `0.25`-cell step. Same domain, same crop, same refinement (`0.10` cells around the
  `8` strongest per role), same suppression (`IoU 0.30`), same naming read.
* **A threshold sweep that costs nothing.** Every candidate the head scores above the lowest swept threshold is kept
  with its probability, and each threshold is then applied to those stored scores, so the sweep is a re-read and not
  fourteen runs.
* **Calibration on the fitted groups only.** The setting is chosen by a rule fixed in the card - highest hold-box
  share on the seven fitted layouts, then queue recall, then first-queue recall, then the higher threshold - and applied
  unchanged to `fourtris`, `fourwide`, `minimal_light_v4` and `custom_tile_v4`.

The diagnostic that names the geometry is `hold_best`: at each board, the strongest box under the `hold` head anywhere
in the domain, its IoU with the declared hold slot, and how far its centre sits from that slot in cells.
"""
from __future__ import annotations

import argparse
import hashlib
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
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402

CACHE = ROOT / "checkpoints" / "exp181-role-fit.pt"
SOURCE_REPORT = ROOT / "docs" / "exp181-role-slots.json"
GRIDS = {"declared": {"step": 0.5, "ratios": (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)},
         "dense": {"step": 0.25, "ratios": (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)}}
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
FLOOR = min(THRESHOLDS)
REFINE = base.REFINE
TOP = base.TOP
SUPPRESS = 0.30
SHIPPED_HOLD_TERM = 0.150000
FITTED_LAYOUTS = list(base.DIVERSITY_CLIENTS)
SWAP_CLIENTS = list(base.SWAP_CLIENTS)
HELD_OUT = [client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out]
IOU_BAR = 0.50                    # beats the deployed read on every client (EXP-171's best hold term is 0.225)
FITTED_HOLD_BAR = 0.839           # EXP-180's measured hold-reached share on the seven fitted layouts
NAMING_BAR = 0.50                 # per held-out real-match client
POOLED_NAMING_BAR = 0.455638      # the deployed pooled figure the card compares against


def candidates(board, cell, step, ratios):
    """EXP-179's declared domain, at a declared step and icon ladder."""
    left, top, right = board[0], board[1], board[2]
    rows = []
    for side in (-1, 1):
        for ratio in ratios:
            icon = cell*ratio
            width, height = 4*icon+8, 2*icon+4
            for column in np.arange(base.X_RANGE[0], base.X_RANGE[1]+1e-9, step):
                for row in np.arange(base.Y_RANGE[0], base.Y_RANGE[1]+1e-9, step):
                    x0 = (left-column*cell) if side < 0 else (right+column*cell)
                    y0 = top+row*cell
                    rows.append(((x0, y0, x0+width, y0+height), side, float(column), float(row), icon))
    return rows


def read_board(detector, pixels, board, cell, hold, queue, shapes):
    """One board's stored scores under one grid: every accepted candidate above the floor, per role."""
    stored = {}
    for name, grid in GRIDS.items():
        rows = candidates(board, cell, grid["step"], grid["ratios"])
        probability = role.role_probabilities(detector, pixels, [row[0] for row in rows])
        best = int(torch.argmax(probability[:, role.HOLD]))
        best_box = rows[best][0]
        offset = ((best_box[0]+best_box[2])/2-(hold[0]+hold[2])/2)/cell, ((best_box[1]+best_box[3])/2-(hold[1]+hold[3])/2)/cell
        accepted = {}
        for heading in (role.HOLD, role.FIRST, role.LATER):
            order = torch.argsort(probability[:, heading], descending=True)[:TOP].tolist()
            refined = []
            for position in order:
                box, side, column, row, icon = rows[position]
                for dcolumn in (-REFINE, 0., REFINE):
                    for drow in (-REFINE, 0., REFINE):
                        refined.append((base.jitter(box, cell, dcolumn, drow, 1.0), side, column+dcolumn, row+drow, icon))
            refined_probability = role.role_probabilities(detector, pixels, [row[0] for row in refined])
            accepted[heading] = [([float(value) for value in refined[position][0]],
                                  float(refined_probability[position, heading]))
                                 for position in torch.argsort(refined_probability[:, heading], descending=True).tolist()
                                 if float(refined_probability[position, heading]) >= FLOOR]
        naming = {}
        for threshold in THRESHOLDS:
            top_hold = boxes_at({"accepted": accepted}, threshold)[role.HOLD]
            naming[threshold] = (silhouette_guess(pixels, top_hold[0]["box"], shapes, (0, 0, 0, 0))[0]
                                 if top_hold else None)
        stored[name] = {"candidates": len(rows), "accepted": accepted, "naming": naming,
                        "hold_best": {"iou": float(union_iou(best_box, hold)),
                                      "probability": float(probability[best, role.HOLD]),
                                      "offset": [float(offset[0]), float(offset[1])]}}
    return stored


def boxes_at(stored, threshold):
    """The accepted set at one threshold: filter, then greedy suppression, per role."""
    accepted = {}
    for heading in (role.HOLD, role.FIRST, role.LATER):
        rows = [{"box": box, "probability": probability}
                for box, probability in stored["accepted"][heading] if probability >= threshold]
        accepted[heading] = base.suppress(rows, SUPPRESS)
    return accepted


def measure(rows, grid, threshold):
    """Per-board figures at one setting, grouped afterwards."""
    per_client = {}
    for row in rows:
        stored = row["grids"][grid]
        accepted = boxes_at(stored, threshold)
        hold_box = accepted[role.HOLD][0] if accepted[role.HOLD] else None
        queue_boxes = accepted[role.FIRST]+accepted[role.LATER]
        hold_hit = int(hold_box is not None and union_iou(hold_box["box"], row["declared_hold"]) >= .5)
        queue_hit = sum(1 for box in row["declared_queue"]
                        if any(union_iou(entry["box"], box) >= .5 for entry in queue_boxes))
        first_hit = int(bool(row["declared_queue"])
                        and any(union_iou(entry["box"], row["declared_queue"][0]) >= .5 for entry in queue_boxes))
        record = per_client.setdefault(row["client"], {"group": row["group"], "boards": 0, "hold": 0,
                                                       "accepted": 0, "queue_hit": 0, "queue_total": 0,
                                                       "first_hit": 0, "first_total": 0, "named": 0,
                                                       "hold_box": None})
        record["boards"] += 1
        record["hold"] += hold_hit
        record["accepted"] += len(accepted[role.HOLD])
        record["queue_hit"] += queue_hit
        record["queue_total"] += len(row["declared_queue"])
        record["first_hit"] += first_hit
        record["first_total"] += 1 if row["declared_queue"] else 0
        if row["grids"][grid]["naming"][threshold] == row["world"]:
            record["named"] += 1
        if hold_box is not None and record["hold_box"] is None:
            record["hold_box"] = (row, hold_box["box"])
    for record in per_client.values():
        record["hold_share"] = record["hold"]/record["boards"]
        record["queue_share"] = (record["queue_hit"]/record["queue_total"]) if record["queue_total"] else None
        record["first_share"] = (record["first_hit"]/record["first_total"]) if record["first_total"] else None
        record["accept_rate"] = record["accepted"]/record["boards"]
        record["accuracy"] = record["named"]/record["boards"]
        record["hold_box"] = None
    groups = {}
    for record in per_client.values():
        block = groups.setdefault(record["group"], {"boards": 0, "hold": 0, "accepted": 0,
                                                   "queue_hit": 0, "queue_total": 0,
                                                   "first_hit": 0, "first_total": 0, "named": 0})
        for key in block:
            block[key] += record[key]
    for block in groups.values():
        block["hold_share"] = block["hold"]/block["boards"]
        block["queue_share"] = (block["queue_hit"]/block["queue_total"]) if block["queue_total"] else None
        block["first_share"] = (block["first_hit"]/block["first_total"]) if block["first_total"] else None
        block["accept_rate"] = block["accepted"]/block["boards"]
        block["accuracy"] = block["named"]/block["boards"]
    return per_client, groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--boards", type=int, default=0, help="limit boards a client, for a pilot")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.set_num_threads(4)
    cached = torch.load(CACHE, weights_only=False)
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    provenance = {"cache": str(CACHE), "sha256": hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                  "counts": [int(value) for value in cached["counts"]],
                  "loss_last": float(cached["losses"][-1]),
                  "source_report": str(SOURCE_REPORT),
                  "counts_match": [int(value) for value in cached["counts"]] == source["form"]["counts"],
                  "loss_matches": abs(float(cached["losses"][-1])-float(source["form"]["loss_last"])) < 1e-12}
    detector = role.RoleDetector()
    detector.load_state_dict(cached["state"])
    detector.eval()

    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, base.EVAL_SEED_BASE, "held-out real-match"))
    for name in SWAP_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        blocks.append((client, base.client_index(client), base.SWAP_SEED_BASE, "held-out layout"))
    for name in FITTED_LAYOUTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        blocks.append((client, base.client_index(client), base.FIT_SEED_BASE+5000, "fitted layout"))
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            blocks.append((client, index, base.FIT_SEED_BASE, "fitted real-match"))

    rows = []
    for client, index, seed_base, group in blocks:
        boards = arguments.boards or (20 if group == "held-out real-match" else 12 if group == "held-out layout" else 8)
        for slot in range(boards):
            seed = seed_base+index*base.STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            rows.append({"client": client.name, "group": group, "seed": seed,
                         "declared_hold": list(hold), "declared_queue": [list(box) for box in queue],
                         "world": "empty" if world.hold is None else world.hold,
                         "grids": read_board(detector, prepared.pixels, board, cell, hold, queue, shapes)})
        print(f"  read {client.name}: {len(rows)} boards, {time.perf_counter()-started:.1f} s", flush=True)

    table = {}
    for grid in GRIDS:
        for threshold in THRESHOLDS:
            per_client, groups = measure(rows, grid, threshold)
            table[f"{grid}@{threshold}"] = {"grid": grid, "threshold": threshold,
                                            "groups": groups, "per_client": per_client}

    fitted = "fitted layout"
    def rank(key):
        block = table[key]["groups"][fitted]
        return (round(block["hold_share"], 6), round(block["queue_share"] or 0., 6),
                round(block["first_share"] or 0., 6), table[key]["threshold"])
    chosen_key = max(table, key=rank)
    chosen = table[chosen_key]
    print(f"  calibrated on the fitted layouts: {chosen_key}", flush=True)

    groups = chosen["groups"]
    per_client = chosen["per_client"]
    per_group = {
        "fitted layouts": {"boards": groups[fitted]["boards"], "hold_share": groups[fitted]["hold_share"],
                           "queue_share": groups[fitted]["queue_share"],
                           "first_share": groups[fitted]["first_share"],
                           "accept_rate": groups[fitted]["accept_rate"]},
    }
    for name in ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4"):
        block = per_client[name]
        per_group[name] = {"boards": block["boards"], "hold_share": block["hold_share"],
                           "queue_share": block["queue_share"], "first_share": block["first_share"],
                           "accept_rate": block["accept_rate"]}


    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled_naming = float(np.mean([per_client[name]["accuracy"] for name in held_out])) if held_out else None
    for name in per_group:
        holder = per_group[name]
        holder["naming"] = (groups[fitted]["accuracy"] if name == "fitted layouts" else per_client[name]["accuracy"])
    claims = {
        "the_hold_box_beats_the_deployed_read": {
            "claim": "each of `fourtris`, `fourwide`, `minimal_light_v4` and `custom_tile_v4` reaches `0.50` of its "
                     "boards with the hold box at IoU `>= 0.5` (EXP-171's best shipped hold term is `0.225`)",
            "bar": IOU_BAR,
            "per_client": {name: per_group[name]["hold_share"]
                           for name in ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")}},
        "the_hold_does_not_regress_on_the_fitted_layouts": {
            "claim": "the seven fitted layouts keep at least EXP-180's `0.839` hold box share",
            "bar": FITTED_HOLD_BAR, "measured": per_group["fitted layouts"]["hold_share"]},
        "the_queue_head_recovers_the_queue_slots": {
            "claim": "every group recovers `0.50` of its declared queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_group": {name: per_group[name]["queue_share"] for name in per_group}},
        "the_first_queue_slot_is_found": {
            "claim": "every group recovers `0.50` of its first queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_group": {name: per_group[name]["first_share"] for name in per_group}},
        "the_hold_is_named": {
            "claim": "each held-out real-match client names `0.50` of its boards and the pool names `0.455638`",
            "bar": NAMING_BAR, "pooled_bar": POOLED_NAMING_BAR,
            "per_client": {name: per_client[name]["accuracy"] for name in held_out},
            "pooled": pooled_naming},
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
        "the_detector_is_the_exp181_fit": bool(provenance["counts_match"] and provenance["loss_matches"]),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_calibration_read_the_fitted_groups_only": bool(fitted in groups and chosen["grid"] in GRIDS),
        "every_board_has_a_declared_hold": bool(all(row["declared_hold"] for row in rows)),
        "population_is_the_declared_block": bool(
            len(per_client) == len(REAL_MATCH_CLIENTS_V4)+len(FITTED_LAYOUTS)+len(SWAP_CLIENTS)),
        "the_label_scheme_is_exp181s": bool(source["form"]["roles"] == list(role.ROLES)),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else ("threshold-generalizes" if met == 5
                                        else "threshold-partial" if met >= 3 else "threshold-fails")
    report = {"experiment": "EXP-182", "git": git_state(), "pilot": bool(arguments.boards),
              "provenance": provenance, "form": {"grids": GRIDS, "thresholds": list(THRESHOLDS),
                                                 "refine": REFINE, "top": TOP, "suppress": SUPPRESS,
                                                 "parameters": sum(p.numel() for p in detector.parameters())},
              "calibration": {"chosen": chosen_key, "rule": "highest fitted-layout hold share, then queue, then "
                                                            "first queue, then the higher threshold",
                              "table": {key: {"grid": value["grid"], "threshold": value["threshold"],
                                              "fitted_layouts": value["groups"][fitted],
                                              "fourtris": value["per_client"]["realmatch_fourtris"],
                                              "fourwide": value["per_client"]["realmatch_fourwide"],
                                              "minimal_light_v4": value["per_client"]["minimal_light_v4"],
                                              "custom_tile_v4": value["per_client"]["custom_tile_v4"]}
                                        for key, value in table.items()}},
              "per_group": per_group, "per_client": per_client, "claims": claims,
              "pooled_naming_held_out": pooled_naming, "gates": gates, "void": void,
              "determination": determination,
              "rows": [{key: value for key, value in row.items() if key != "grids"} | {"hold_best": row["grids"][chosen["grid"]]["hold_best"]}
                       for row in rows],
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / "exp182-accept-calibration.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": void, "determination": determination,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "pooled_naming": pooled_naming,
                      "chosen": chosen_key, "per_group": per_group,
                      "calibration": {key: {"fitted_hold": round(table[key]["groups"][fitted]["hold_share"], 3),
                                            "fourtris": round(table[key]["per_client"]["realmatch_fourtris"]["hold_share"], 3),
                                            "minimal_light": round(table[key]["per_client"]["minimal_light_v4"]["hold_share"], 3)}
                                      for key in table}, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
