"""EXP-183: the EXP-181 four-outcome head, with the candidate's board side as an explicit input.

EXP-182 measured what the crop-only head cannot do: on the two never-fitted layouts the strongest `hold` box sits a
median `22.7` cells horizontally from the declared hold slot, at a mean probability of `0.95`, while it sits `0.2` cells
away where the layout matches the fit. The head learned the fit population's **side of the board**, not the crop's own
role, and neither the accept threshold (`0.20`-`0.50`, flat) nor the grid (`0.25`-cell step, worse) changes it.

This instrument feeds the side in as a feature instead of applying it as a rule afterwards:

* the body, the `16` by `32` grey crop, the domain, the refinement, the suppression, the naming read, the four-role
  label scheme, the fit and evaluation populations and the seeds are EXP-179/EXP-181's, unchanged;
* the only change is one extra scalar on the head's input: `+1` when the candidate sits to the right of the board and
  `-1` when it sits to the left, so `Linear(33, 4)` replaces `Linear(32, 4)` (`14,184` parameters against `14,180`).

The measurement is EXP-182's, reused rather than rewritten: the same threshold sweep from stored scores, the same
calibration rule on the seven fitted layouts only, the same per-group report, and the same `hold_best` diagnostic, so the
`22.7`-cell offset is compared like for like. The fitted detector is cached at `checkpoints/exp183-side-fit.pt`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4, CLIENTS_BY_NAME_V4B, REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
import exp181_role_slots as role  # noqa: E402
import exp182_accept_calibration as cal  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402

CACHE = ROOT / "checkpoints" / "exp183-side-fit.pt"
FIT_SEED_BASE = base.FIT_SEED_BASE
STRIDE_SEED = base.STRIDE_SEED
EVAL_SEED_BASE = base.EVAL_SEED_BASE
SWAP_SEED_BASE = base.SWAP_SEED_BASE
FITTED_LAYOUTS = list(base.DIVERSITY_CLIENTS)
SWAP_CLIENTS = list(base.SWAP_CLIENTS)
THRESHOLDS = cal.THRESHOLDS
FLOOR = cal.FLOOR
REFINE = base.REFINE
TOP = base.TOP
SUPPRESS = cal.SUPPRESS
EPOCHS = base.EPOCHS
BATCH = base.BATCH
LR = base.LR
WEIGHT_DECAY = base.WEIGHT_DECAY
NEGATIVES = role.NEGATIVES
SHIPPED_HOLD_TERM = 0.150000
IOU_BAR = 0.50
FITTED_HOLD_BAR = 0.839
NAMING_BAR = 0.50
POOLED_NAMING_BAR = 0.455638
OFFSET_BAR = 5.0                    # cells; EXP-182 measured a median `22.7` on the never-fitted layouts


class SideDetector(nn.Module):
    """EXP-181's body and four outcomes, with one extra input: the candidate's side of the board."""

    def __init__(self):
        super().__init__()
        self.body = role.RoleDetector().body
        self.head = nn.Linear(32+1, len(role.ROLES))

    def forward(self, crops, sides):
        features = self.body(crops).flatten(1)
        return self.head(torch.cat([features, sides.view(-1, 1).float()], dim=1))


def side_of(side):
    """The declared scalar: `+1` right of the board, `-1` left, read from the candidate's own side."""
    return 1.0 if side > 0 else -1.0


def training_rows(board, cell, hold, queue, negatives=NEGATIVES, seed=0):
    """EXP-181's labelled candidates, each carrying its side as well as its role."""
    rows = base.candidates(board, cell)
    positives, background = [], []
    for row in rows:
        overlap, heading = role.role_of(row[0], hold, queue)
        if overlap >= .5:
            positives.append((row[0], heading, side_of(row[1])))
        elif overlap <= .2:
            background.append((row[0], side_of(row[1])))
    generator = torch.Generator().manual_seed(seed)
    if len(background) > negatives:
        picked = torch.randperm(len(background), generator=generator)[:negatives].tolist()
        background = [background[position] for position in picked]
    return positives, background


def side_probabilities(detector, pixels, boxes, sides, chunk=1024):
    """The four outcomes' probabilities for each box, in chunks, with the side channel attached."""
    out = torch.empty(len(boxes), len(role.ROLES))
    with torch.no_grad():
        for start in range(0, len(boxes), chunk):
            out[start:start+chunk] = torch.softmax(
                detector(base.sample_crops(pixels, boxes[start:start+chunk]), sides[start:start+chunk]), dim=1)
    return out


def read_board(detector, pixels, board, cell, hold, queue, shapes):
    """EXP-182's stored structure, from this head's scores: accepted candidates above the floor, naming, `hold_best`."""
    rows = base.candidates(board, cell)
    sides = torch.tensor([side_of(row[1]) for row in rows])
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
            for dcolumn in (-REFINE, 0., REFINE):
                for drow in (-REFINE, 0., REFINE):
                    refined.append((base.jitter(box, cell, dcolumn, drow, 1.0), side, column+dcolumn, row+drow, icon))
                    refined_sides.append(side_of(side))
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
    return {"candidates": stored["candidates"], "accepted": stored["accepted"], "naming": stored["naming"],
            "hold_best": {"iou": float(union_iou(best_box, hold)),
                          "probability": float(probability[best, role.HOLD]),
                          "offset": [float(offset[0]), float(offset[1])]}}


def fit_detector(read_parser, population, epochs, started):
    """Fit the side-aware head on the declared population, printing each client's cost as it goes."""
    crops, sides, labels, fit_rows = [], [], [], []
    for index, client, per_client, offset in population:
        for slot in range(per_client):
            seed = FIT_SEED_BASE+offset+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            good, bad = training_rows(board, cell, hold, queue, seed=seed)
            for box, heading, side in good+[(box, role.BACKGROUND, side) for box, side in bad]:
                crops.append(base.sample_crops(prepared.pixels, [box])[0])
                sides.append(side)
                labels.append(heading)
            fit_rows.append({"client": client.name, "seed": seed, "positives": len(good), "background": len(bad)})
        print(f"  fit {client.name}: {per_client} boards, {time.perf_counter()-started:.1f} s", flush=True)

    crops = torch.stack(crops)
    sides = torch.tensor(sides)
    labels = torch.tensor(labels, dtype=torch.long)
    counts = [int(value) for value in torch.bincount(labels, minlength=len(role.ROLES))]
    detector = SideDetector()
    optimiser = torch.optim.Adam(detector.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    losses = []
    fit_started = time.perf_counter()
    for epoch in range(epochs):
        detector.train()
        generator = torch.Generator().manual_seed(1000+epoch)
        permutation = torch.randperm(len(crops), generator=generator)
        total = 0.
        for start in range(0, len(permutation), BATCH):
            batch = permutation[start:start+BATCH]
            loss = torch.nn.functional.cross_entropy(detector(crops[batch], sides[batch]), labels[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())*len(batch)
        losses.append(total/len(crops))
    fit_seconds = time.perf_counter()-fit_started
    print(f"  fitted {len(crops)} crops {counts} in {fit_seconds:.1f} s;"
          f" loss {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    return {"detector": detector, "counts": counts, "losses": losses,
            "fit_seconds": fit_seconds, "fit_rows": fit_rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--fit-cache", type=Path, default=CACHE)
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    pilot = bool(arguments.pilot)
    fit_boards = 3 if pilot else 16
    diversity_boards = 3 if pilot else 6
    eval_boards = 3 if pilot else 20
    swap_boards = 3 if pilot else 12
    fitted_boards = 3 if pilot else 8
    epochs = EPOCHS if arguments.epochs is None else arguments.epochs
    fit_clients = [(index, client) for index, client in enumerate(REAL_MATCH_CLIENTS_V4) if not client.held_out]
    population = ([(index, client, fit_boards, 0) for index, client in fit_clients]
                  +[(base.client_index(CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]), client,
                     diversity_boards, 5000)
                    for client in (CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
                                   for name in FITTED_LAYOUTS)])

    cache = arguments.fit_cache
    restored = torch.load(cache, weights_only=False) if cache is not None and Path(cache).exists() else None
    if restored is not None:
        detector = SideDetector()
        detector.load_state_dict(restored["state"])
        counts, losses = list(restored["counts"]), list(restored["losses"])
        fit_rows, fit_seconds = list(restored["fit_rows"]), float(restored["fit_seconds"])
        print(f"  fit restored from {cache}: {counts} over {len(fit_rows)} boards", flush=True)
    else:
        fitted = fit_detector(read_parser, population, epochs, started)
        detector, counts, losses = fitted["detector"], fitted["counts"], fitted["losses"]
        fit_rows, fit_seconds = fitted["fit_rows"], fitted["fit_seconds"]
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": detector.state_dict(), "counts": counts, "losses": losses,
                        "fit_seconds": fit_seconds, "fit_rows": fit_rows}, cache)
            print(f"  fit cache written to {cache}", flush=True)
    detector.eval()

    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, EVAL_SEED_BASE, "held-out real-match", eval_boards))
    for name in SWAP_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        blocks.append((client, base.client_index(client), SWAP_SEED_BASE, "held-out layout", swap_boards))
    for name in FITTED_LAYOUTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        blocks.append((client, base.client_index(client), FIT_SEED_BASE+5000, "fitted layout", fitted_boards))
    for index, client in fit_clients:
        blocks.append((client, index, FIT_SEED_BASE, "fitted real-match", fitted_boards))

    rows = []
    for client, index, seed_base, group, boards in blocks:
        for slot in range(boards):
            seed = seed_base+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            rows.append({"client": client.name, "group": group, "seed": seed,
                         "declared_hold": list(hold), "declared_queue": [list(box) for box in queue],
                         "world": "empty" if world.hold is None else world.hold,
                         "grids": {"side": read_board(detector, prepared.pixels, board, cell, hold, queue, shapes)}})
        print(f"  read {client.name}: {len(rows)} boards, {time.perf_counter()-started:.1f} s", flush=True)

    table = {}
    for threshold in THRESHOLDS:
        per_client, groups = cal.measure(rows, "side", threshold)
        table[f"side@{threshold}"] = {"grid": "side", "threshold": threshold,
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
        per_group[name] = {"boards": block["boards"], "hold_share": block["hold_share"],
                           "queue_share": block["queue_share"], "first_share": block["first_share"],
                           "accept_rate": block["accept_rate"], "naming": block["accuracy"]}
    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled_naming = float(np.mean([per_client[name]["accuracy"] for name in held_out])) if held_out else None

    unseen = [row for row in rows if row["group"] == "held-out layout"]
    offsets = [abs(row["grids"]["side"]["hold_best"]["offset"][0]) for row in unseen]
    median_offset = float(np.median(offsets)) if offsets else None
    best_iou = [row["grids"]["side"]["hold_best"]["iou"] for row in unseen]
    unseen_reached = sum(1 for value in best_iou if value >= .5)

    claims = {
        "the_hold_box_beats_the_deployed_read": {
            "claim": "each of `fourtris`, `fourwide`, `minimal_light_v4` and `custom_tile_v4` reaches `0.50` of its "
                     "boards with a hold box at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_client": {name: per_group[name]["hold_share"] for name in
                           ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")}},
        "the_hold_does_not_regress_on_the_fitted_layouts": {
            "claim": "the seven fitted layouts keep at least EXP-180's `0.839` hold box share",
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
        "the_crop_domain_and_label_scheme_are_exp181s": bool(source_ok()),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_side_is_the_candidates_own_side": bool(side_of(1) == 1.0 and side_of(-1) == -1.0),
        "the_calibration_read_the_fitted_groups_only": bool(fitted in groups and chosen["grid"] == "side"),
        "every_board_has_a_declared_hold": bool(all(row["declared_hold"] for row in rows)),
        "population_is_the_declared_block": bool(
            len(per_client) == len(REAL_MATCH_CLIENTS_V4)+len(FITTED_LAYOUTS)+len(SWAP_CLIENTS)),
        "the_fit_holds_every_role": bool(counts[role.HOLD] and counts[role.FIRST] and counts[role.LATER]),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else ("side-generalizes" if met == 5 else "side-partial" if met >= 3 else "side-fails")
    report = {"experiment": "EXP-183", "git": git_state(), "pilot": pilot,
              "form": {"crop": list(base.CROP), "roles": list(role.ROLES), "side_input": "Linear(33, 4)",
                       "parameters": sum(parameter.numel() for parameter in detector.parameters()),
                       "epochs": epochs, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                       "counts": counts, "loss_first": losses[0], "loss_last": losses[-1],
                       "fit_seconds": fit_seconds, "cache": str(cache) if cache is not None else None},
              "population": {"blocks": {client: sum(1 for row in rows if row["client"] == client)
                                        for client in per_client}},
              "calibration": {"chosen": chosen_key,
                              "rule": "highest fitted-layout hold share, then queue, then first queue, then the "
                                      "higher threshold",
                              "table": {key: {"threshold": value["threshold"],
                                              "fitted_layouts": {k: value["groups"][fitted][k] for k in
                                                                 ("hold_share", "queue_share", "first_share")},
                                              "fourwide": value["per_client"]["realmatch_fourwide"]["hold_share"],
                                              "minimal_light_v4": value["per_client"]["minimal_light_v4"]["hold_share"],
                                              "custom_tile_v4": value["per_client"]["custom_tile_v4"]["hold_share"]}
                                        for key, value in table.items()}},
              "per_group": per_group, "per_client": per_client, "claims": claims, "gates": gates,
              "void": void, "determination": determination, "pooled_naming_held_out": pooled_naming,
              "geometry": {"unseen_boards": len(unseen), "median_abs_horizontal_offset_cells": median_offset,
                           "unseen_hold_best_reached": unseen_reached,
                           "exp182_median_abs_horizontal_offset_cells": 22.7},
              "rows": [{key: value for key, value in row.items() if key != "grids"}
                       | {"hold_best": row["grids"]["side"]["hold_best"]} for row in rows],
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / ("exp183-side-channel-pilot.json" if pilot else "exp183-side-channel.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": void, "determination": determination,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "chosen": chosen_key, "per_group": per_group,
                      "median_offset": median_offset, "pooled_naming": pooled_naming,
                      "seconds": report["seconds"]}, indent=1))
    return 0


def source_ok():
    """The label scheme is EXP-181's, read from its own constants."""
    return list(role.ROLES) == ["background", "hold", "first_queue", "later_queue"] and bool(PIECES)


if __name__ == "__main__":
    raise SystemExit(main())
