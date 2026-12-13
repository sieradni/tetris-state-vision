"""EXP-181: the same board-relative slot detector, with its target split by role instead of "a slot".

EXP-180 measured that a score trained on one positive class is **role-blind**: a hold slot and a queue slot carry the
same label, so nothing in the score can prefer one, identity falls entirely to the structure rule ("the column with
exactly one accepted slot is the hold"), and that rule cannot fire on an accepted set with no hold box in it - which is
what the two never-fitted layouts measure (`0` of `24` hold boxes while `0.370` of their slots are accepted).

This instrument keeps everything EXP-179 declared - the domain in cells, the `16` by `32` grey crop, the refinement, the
suppression, the naming read, and the fit and evaluation populations - and changes **one** thing: the head has four
outcomes, `background`, `hold`, `first_queue`, `later_queue`, and a candidate is labelled by the role of the declared
slot it overlaps. The search then runs one refinement per role, so the hold box and the queue boxes are chosen by their
own scores instead of by a column rule.

What it tests, stated before the run: if the shared label was the obstacle, the queue heads recover the queue slots and
the hold head still finds the hold, on layouts the fit never saw. If the crop carries no role at all - the slots are the
same kind of picture and only their place in the panel differs - the role heads separate no better than the old score,
and the diagnostic `role_at_declared_share` says so directly: at each declared slot, which role does the score prefer?

Every figure is reported per layout group - the seven fitted layouts, `fourtris`, `fourwide`, `minimal_light_v4` and
`custom_tile_v4` - with hold, queue and first-queue accuracy apart, never pooled only.

The fitted detector is cached at `checkpoints/exp181-role-fit.pt`, in the repository's own `checkpoints/` folder (which
is ignored like `runs/`), so a stopped run keeps its fit and an evaluation can be repeated without re-fitting.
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4, CLIENTS_BY_NAME_V4B, REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402

ARTIFACT = base.ARTIFACT
CROP = base.CROP
DIVERSITY_CLIENTS = base.DIVERSITY_CLIENTS
SWAP_CLIENTS = base.SWAP_CLIENTS
FIT_SEED_BASE = base.FIT_SEED_BASE
EVAL_SEED_BASE = base.EVAL_SEED_BASE
SWAP_SEED_BASE = base.SWAP_SEED_BASE
STRIDE_SEED = base.STRIDE_SEED
EPOCHS = base.EPOCHS
BATCH = base.BATCH
LR = base.LR
WEIGHT_DECAY = base.WEIGHT_DECAY
REFINE = base.REFINE
TOP = base.TOP
ACCEPT = base.ACCEPT
SHIPPED_HOLD_TERM = 0.150000
BACKGROUND, HOLD, FIRST, LATER = 0, 1, 2, 3
ROLES = ("background", "hold", "first_queue", "later_queue")
NEGATIVES = 300                   # background crops a board, sampled with a per-board seed
IOU_BAR = 0.90                    # the share bar, a count decided by its own arithmetic
FITTED_HOLD_BAR = 0.839           # EXP-180's measured hold-reached share on the seven fitted layouts
NAMING_BAR = 0.50                 # per held-out real-match client
POOLED_NAMING_BAR = 0.60          # above EXP-180's pooled 0.450
CACHE = ROOT / "checkpoints" / "exp181-role-fit.pt"


class RoleDetector(nn.Module):
    """One small convolutional body and four outcomes: background, hold, first queue, later queue."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(32, len(ROLES))

    def forward(self, crops):
        return self.head(self.body(crops).flatten(1))


def role_of(box, hold, queue):
    """The role of the declared slot this box overlaps most, and that overlap."""
    best, role = 0.0, BACKGROUND
    if hold is not None:
        overlap = union_iou(box, hold)
        if overlap > best:
            best, role = overlap, HOLD
    for position, slot in enumerate(queue):
        overlap = union_iou(box, slot)
        if overlap > best:
            best, role = overlap, (FIRST if position == 0 else LATER)
    return best, role


def training_rows(board, cell, hold, queue, negatives=NEGATIVES, seed=0):
    """The search's own candidates, each labelled by the role of the slot it covers.

    A candidate at IoU `0.5` or more with a declared slot carries that slot's role; one at `0.2` or less is background;
    the band between is left out of the fit, exactly as EXP-179 declared it.
    """
    rows = base.candidates(board, cell)
    positives, background = [], []
    for row in rows:
        overlap, role = role_of(row[0], hold, queue)
        if overlap >= .5:
            positives.append((row[0], role))
        elif overlap <= .2:
            background.append(row[0])
    generator = torch.Generator().manual_seed(seed)
    if len(background) > negatives:
        picked = torch.randperm(len(background), generator=generator)[:negatives].tolist()
        background = [background[position] for position in picked]
    return positives, background


def role_probabilities(detector, pixels, boxes, chunk=1024):
    """The four outcomes' probabilities for each box, in chunks so one pass never holds the whole domain."""
    out = torch.empty(len(boxes), len(ROLES))
    with torch.no_grad():
        for start in range(0, len(boxes), chunk):
            out[start:start+chunk] = torch.softmax(detector(base.sample_crops(pixels, boxes[start:start+chunk])), dim=1)
    return out


def search(detector, pixels, board, cell):
    """One refinement per role, so each role's box is chosen by that role's own score."""
    rows = base.candidates(board, cell)
    probability = role_probabilities(detector, pixels, [row[0] for row in rows])
    accepted = {}
    for role in (HOLD, FIRST, LATER):
        order = torch.argsort(probability[:, role], descending=True)[:TOP].tolist()
        refined = []
        for position in order:
            box, side, column, row, icon = rows[position]
            for dcolumn in (-REFINE, 0., REFINE):
                for drow in (-REFINE, 0., REFINE):
                    refined.append((base.jitter(box, cell, dcolumn, drow, 1.0), side, column+dcolumn, row+drow, icon))
        refined_probability = role_probabilities(detector, pixels, [row[0] for row in refined])
        picked = torch.argsort(refined_probability[:, role], descending=True).tolist()
        boxes = [{"box": [float(value) for value in refined[position][0]],
                  "probability": float(refined_probability[position, role])}
                 for position in picked if float(refined_probability[position, role]) >= ACCEPT]
        accepted[role] = base.suppress(boxes)
    return accepted, len(rows)


def evaluate(detector, read_parser, shapes, client, index, boards, seed_base, group):
    """Score one client's block: hold box, queue slots, first queue slot, naming and the role diagnostic."""
    rows = []
    for slot in range(boards):
        seed = seed_base+index*STRIDE_SEED+slot
        world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
        record = {"client": client.name, "seed": seed, "group": group,
                  "world": "empty" if world.hold is None else world.hold,
                  "declared_hold": None if hold is None else list(hold),
                  "declared_queue": [list(box) for box in queue]}
        if board is None or hold is None:
            rows.append(record)
            continue
        accepted, count = search(detector, prepared.pixels, board, cell)
        record["candidates"] = count
        record["accepted"] = {role: len(boxes) for role, boxes in accepted.items()}
        if accepted[HOLD]:
            top = accepted[HOLD][0]
            record["hold_box"], record["hold_probability"] = top["box"], top["probability"]
            record["hold_iou"] = union_iou(top["box"], hold)
            guess, guess_score = silhouette_guess(prepared.pixels, top["box"], shapes, (0, 0, 0, 0))
            record["guess"], record["score"] = guess, guess_score
        queue_boxes = accepted[FIRST]+accepted[LATER]
        record["queue_recovered"] = sum(1 for box in queue if any(union_iou(row["box"], box) >= .5 for row in queue_boxes))
        record["queue_total"] = len(queue)
        record["first_total"] = 1 if queue else 0
        record["first_recovered"] = int(bool(queue) and any(union_iou(row["box"], queue[0]) >= .5 for row in queue_boxes))
        declared = [hold]+list(queue[:1])
        probabilities = role_probabilities(detector, prepared.pixels, declared)
        record["role_at_declared"] = [int(value) for value in torch.argmax(probabilities, dim=1).tolist()]
        record["hold_probability_at_declared_hold"] = float(probabilities[0, HOLD])
        if len(declared) > 1:
            record["first_probability_at_declared_first"] = float(probabilities[1, FIRST])
        rows.append(record)
    return rows


def summarise(rows):
    scored = [row for row in rows if row.get("candidates")]
    queue_total = sum(row.get("queue_total", 0) for row in scored)
    queue_hit = sum(row.get("queue_recovered", 0) for row in scored)
    first_total = sum(row.get("first_total", 0) for row in scored)
    first_hit = sum(row.get("first_recovered", 0) for row in scored)
    hold_hit = sum(1 for row in scored if row.get("hold_iou", 0.) >= .5)
    declared = [row for row in scored if row.get("role_at_declared")]
    correct = sum(1 for row in declared
                  if row["role_at_declared"][0] == HOLD
                  and (len(row["role_at_declared"]) < 2 or row["role_at_declared"][1] == FIRST))
    return {"boards": len(rows), "scored": len(scored),
            "hold_hit": hold_hit,
            "hold_share": hold_hit/len(scored) if scored else None,
            "queue_slots": queue_total, "queue_slots_recovered": queue_hit,
            "queue_share": queue_hit/queue_total if queue_total else None,
            "first_slots": first_total, "first_slots_recovered": first_hit,
            "first_share": first_hit/first_total if first_total else None,
            "named": sum(1 for row in scored if row.get("guess") == row["world"]),
            "accuracy": (sum(1 for row in scored if row.get("guess") == row["world"])/len(scored)) if scored else None,
            "declared_slots": 2*len(declared), "declared_slots_correct": correct,
            "role_at_declared_share": correct/len(declared) if declared else None}


def fit_detector(read_parser, population, epochs, started):
    """Fit the four-outcome head on the declared population, printing each client's cost as it goes."""
    positives, poslabels, backgrounds, fit_rows = [], [], [], []
    for index, client, per_client, offset in population:
        for slot in range(per_client):
            seed = FIT_SEED_BASE+offset+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            good, bad = training_rows(board, cell, hold, queue, seed=seed)
            if good:
                positives.append(base.sample_crops(prepared.pixels, [box for box, _ in good]))
                poslabels.append(torch.tensor([role for _, role in good], dtype=torch.long))
            backgrounds.append(base.sample_crops(prepared.pixels, bad))
            fit_rows.append({"client": client.name, "seed": seed, "positives": len(good), "background": len(bad)})
        print(f"  fit {client.name}: {per_client} boards, {time.perf_counter()-started:.1f} s", flush=True)

    crops = torch.cat(positives+backgrounds)
    labels = torch.cat(poslabels+[torch.zeros(len(block), dtype=torch.long) for block in backgrounds])
    counts = [int(value) for value in torch.bincount(labels, minlength=len(ROLES))]
    del positives, poslabels, backgrounds
    detector = RoleDetector()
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
            loss = F.cross_entropy(detector(crops[batch]), labels[batch])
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
    parser.add_argument("--fit-cache", type=Path, default=CACHE,
                        help="the fitted detector, kept in the repository's ignored checkpoints/ folder")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    shapes = patterns()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    fit_clients = [(index, client) for index, client in enumerate(REAL_MATCH_CLIENTS_V4) if not client.held_out]
    diversity = [(CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]) for name in DIVERSITY_CLIENTS]
    pilot = bool(arguments.pilot)
    fit_boards = 3 if pilot else 16
    diversity_boards = 3 if pilot else 6
    eval_boards = 3 if pilot else 20
    swap_boards = 3 if pilot else 12
    fitted_boards = 3 if pilot else 8
    epochs = EPOCHS if arguments.epochs is None else arguments.epochs
    population = ([(index, client, fit_boards, 0) for index, client in fit_clients]
                  +[(base.client_index(client), client, diversity_boards, 5000) for client in diversity])

    cache = arguments.fit_cache
    restored = torch.load(cache, weights_only=False) if cache is not None and Path(cache).exists() else None
    if restored is not None:
        detector = RoleDetector()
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

    groups = {}

    def record(client, index, boards, seed_base, group):
        rows = evaluate(detector, read_parser, shapes, client, index, boards, seed_base, group)
        block = summarise(rows)
        groups[client.name] = {"group": group, "rows": rows, **block}
        print(f"  eval {client.name}: hold {block['hold_share']}, queue {block['queue_share']},"
              f" first {block['first_share']}, role {block['role_at_declared_share']}", flush=True)

    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            record(client, index, eval_boards, EVAL_SEED_BASE, "held-out real-match")
    for name in SWAP_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        record(client, base.client_index(client), swap_boards, SWAP_SEED_BASE, "held-out layout")
    for name in DIVERSITY_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        record(client, base.client_index(client), fitted_boards, FIT_SEED_BASE+5000, "fitted layout")
    for index, client in fit_clients:
        record(client, index, fitted_boards, FIT_SEED_BASE, "fitted real-match")

    fitted_layouts = list(DIVERSITY_CLIENTS)
    held_out = [name for name, block in groups.items() if block["group"] == "held-out real-match"]

    def pooled_names(names, key):
        rows = [row for name in names for row in groups[name]["rows"] if row.get("candidates")]
        return float(np.mean([row[key] for row in rows])) if rows else None

    def pooled_slots(names, hit_key, total_key):
        hit = sum(row.get(hit_key, 0) for name in names for row in groups[name]["rows"] if row.get("candidates"))
        total = sum(row.get(total_key, 0) for name in names for row in groups[name]["rows"] if row.get("candidates"))
        return hit/total if total else None

    per_group = {
        "fitted layouts": {"hold": pooled_names(fitted_layouts, "hold_iou") and pooled_slots(
                               fitted_layouts, "hold_iou", "hold_iou") or None,
                           "hold_flag": float(np.mean([row.get("hold_iou", 0.) >= .5 for name in fitted_layouts
                                                       for row in groups[name]["rows"] if row.get("candidates")])),
                           "queue": pooled_slots(fitted_layouts, "queue_recovered", "queue_total"),
                           "first": pooled_slots(fitted_layouts, "first_recovered", "first_total"),
                           "role": float(np.mean([row["role_at_declared"][0] == HOLD
                                                  for name in fitted_layouts for row in groups[name]["rows"]
                                                  if row.get("role_at_declared")])),
                           "naming": float(np.mean([row.get("guess") == row["world"] for name in fitted_layouts
                                                    for row in groups[name]["rows"] if row.get("candidates")]))},
        "fourtris": {"hold_flag": groups["realmatch_fourtris"]["hold_share"],
                     "queue": groups["realmatch_fourtris"]["queue_share"],
                     "first": groups["realmatch_fourtris"]["first_share"],
                     "role": groups["realmatch_fourtris"]["role_at_declared_share"],
                     "naming": groups["realmatch_fourtris"]["accuracy"]},
        "fourwide": {"hold_flag": groups["realmatch_fourwide"]["hold_share"],
                     "queue": groups["realmatch_fourwide"]["queue_share"],
                     "first": groups["realmatch_fourwide"]["first_share"],
                     "role": groups["realmatch_fourwide"]["role_at_declared_share"],
                     "naming": groups["realmatch_fourwide"]["accuracy"]},
        "minimal_light_v4": {"hold_flag": groups["minimal_light_v4"]["hold_share"],
                             "queue": groups["minimal_light_v4"]["queue_share"],
                             "first": groups["minimal_light_v4"]["first_share"],
                             "role": groups["minimal_light_v4"]["role_at_declared_share"],
                             "naming": groups["minimal_light_v4"]["accuracy"]},
        "custom_tile_v4": {"hold_flag": groups["custom_tile_v4"]["hold_share"],
                           "queue": groups["custom_tile_v4"]["queue_share"],
                           "first": groups["custom_tile_v4"]["first_share"],
                           "role": groups["custom_tile_v4"]["role_at_declared_share"],
                           "naming": groups["custom_tile_v4"]["accuracy"]},
    }
    for group in per_group.values():
        group.pop("hold", None)
    pooled_naming = float(np.mean([groups[name]["accuracy"] for name in held_out]))
    claims = {
        "the_hold_head_finds_the_hold": {
            "claim": "every group reaches `0.90` of its boards with the hold head's box at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_group": {name: per_group[name]["hold_flag"] for name in per_group}},
        "the_queue_head_recovers_the_queue_slots": {
            "claim": "every group recovers `0.90` of its declared queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_group": {name: per_group[name]["queue"] for name in per_group}},
        "the_first_queue_slot_is_found": {
            "claim": "every group recovers `0.90` of its first queue slots at IoU `>= 0.5`",
            "bar": IOU_BAR,
            "per_group": {name: per_group[name]["first"] for name in per_group}},
        "the_hold_does_not_regress_on_the_fitted_layouts": {
            "claim": "the seven fitted layouts keep at least EXP-180's `0.839` hold box share",
            "bar": FITTED_HOLD_BAR, "measured": per_group["fitted layouts"]["hold_flag"]},
        "the_hold_is_named": {
            "claim": "each held-out real-match client names `0.50` of its boards and the pool names `0.60`",
            "bar": NAMING_BAR, "pooled_bar": POOLED_NAMING_BAR,
            "per_client": {name: groups[name]["accuracy"] for name in held_out},
            "pooled": pooled_naming},
    }
    for name, claim in claims.items():
        if name == "the_hold_does_not_regress_on_the_fitted_layouts":
            claim["verdict"] = "met" if (claim["measured"] or 0.) >= claim["bar"] else "refused"
        elif name == "the_hold_is_named":
            claim["verdict"] = "met" if (all((value or 0.) >= NAMING_BAR for value in claim["per_client"].values())
                                         and (claim["pooled"] or 0.) >= POOLED_NAMING_BAR) else "refused"
        else:
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"]
                                            for value in claim["per_group"].values()) else "refused"

    gates = {
        "population_is_the_declared_block": bool(
            len(groups) == len(REAL_MATCH_CLIENTS_V4)+len(DIVERSITY_CLIENTS)+len(SWAP_CLIENTS)),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_fit_holds_no_held_out_client": bool(
            not ({client.name for _, client in fit_clients} | set(DIVERSITY_CLIENTS))
            & ({client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out} | set(SWAP_CLIENTS))),
        "the_input_is_the_prepared_frame_only": bool(
            base.sample_crops(torch.zeros(1, 8, 8), [(0., 0., 8., 8.)]).shape == (1, 1, CROP[0], CROP[1])),
        "the_naming_read_is_exp170s_declared_one": bool(set(shapes) == set(PIECES)
                                                         and silhouette_guess.__module__ == "exp175_panel_box"),
        "every_scored_board_has_a_declared_slot": bool(all(
            row.get("candidates") is None or row.get("declared_hold") is not None
            for block in groups.values() for row in block["rows"])),
        "the_target_carries_one_role_per_crop": bool(counts[HOLD] and counts[FIRST] and counts[LATER]
                                                      and counts[BACKGROUND]),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else ("role-generalizes" if met == 5
                                        else "role-partial" if met >= 3 else "role-fails")
    order = {"fitted layouts": 0, "fourtris": 1, "fourwide": 2, "minimal_light_v4": 3, "custom_tile_v4": 4}
    ordered = dict(sorted(per_group.items(), key=lambda item: order[item[0]]))
    report = {"experiment": "EXP-181", "git": git_state(), "pilot": pilot,
              "form": {"crop": list(CROP), "roles": list(ROLES),
                       "parameters": sum(parameter.numel() for parameter in detector.parameters()),
                       "epochs": epochs, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                       "counts": counts, "loss_first": losses[0], "loss_last": losses[-1],
                       "fit_seconds": fit_seconds, "cache": str(cache) if cache is not None else None},
              "population": {"blocks": {name: block["scored"] for name, block in groups.items()},
                             "fit_boards": fit_boards, "diversity_boards": diversity_boards,
                             "eval_boards": eval_boards, "swap_boards": swap_boards,
                             "fitted_boards": fitted_boards},
              "per_group": ordered, "groups": groups,
              "per_client": {name: {"group": block["group"], "boards": block["scored"],
                                    "hold_share": block["hold_share"], "queue_share": block["queue_share"],
                                    "first_share": block["first_share"], "accuracy": block["accuracy"],
                                    "role_at_declared_share": block["role_at_declared_share"],
                                    "baseline": SHIPPED_HOLD.get(name, SHIPPED_HOLD_TERM),
                                    "difference": None if block["accuracy"] is None
                                    else block["accuracy"]-SHIPPED_HOLD.get(name, SHIPPED_HOLD_TERM)}
                             for name, block in groups.items()},
              "claims": claims, "gates": gates, "void": void, "determination": determination,
              "pooled_naming_held_out": pooled_naming,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / ("exp181-role-slots-pilot.json" if pilot else "exp181-role-slots.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": void, "determination": determination,
                      "per_group": ordered,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "pooled_naming_held_out": pooled_naming}, indent=1))
    print(f"pilot={pilot} seconds={report['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
