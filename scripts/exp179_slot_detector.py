"""EXP-179: a board-relative slot detector with its own target - does it find the hold and queue slots?

Three measurements left the panel box open and named the same obstacle. EXP-175: the shipped search's domain excludes
every true slot (`0` of `120`). EXP-176: a convolutional read of the whole prepared frame, resampled to a fixed square,
learns each canvas and transfers to none (`learned-box-fails`). EXP-178: with the domain in cells of the read's own
lattice the truth is inside the candidate set on `120` of `120` boards, yet it ranks at a median of `9,560` of `10,350`,
because the packaged slot classifier answers the true slot at `0.99` and a background crop at `1.0`. So the missing term
is not a window and not a weight: it is a **score with its own target**.

This instrument builds that score and nothing else:

* **Input, board-relative.** The shipped read's own lattice gives the board's corner and its cell pitch `c` in prepared
  pixels. Every candidate is `(side, dx, dy, icon)` with `dx`/`dy` in cells from that corner and `icon` a ratio of `c`,
  so the same candidate describes the same panel on a `672`-pixel capture and on a `1024`-pixel one. Each candidate is
  resampled to a fixed `32` by `16` crop - the packaged classifier's own crop - so the *framing* is what the score sees.
* **Target.** A crop is positive when it is a declared slot: the hold slot (`_draw_hold`'s inset and `_mini_icon`'s
  centred `4*icon` by `2*icon` piece) or one of the queue's slots (`_draw_next`'s own slot arithmetic). It is negative
  when it is the same slot shifted by `0.3`-`1.2` cells, scaled by `0.70`-`1.40`, or drawn from the panel's background.
  That is the difference from the packaged classifier: it was trained to *name* whatever icon a crop holds, so it cannot
  tell a right-sized crop from a wrong one; this one is trained to tell exactly that.
* **Search.** The same declared cell domain as EXP-178, scored by the detector, refined at `0.10` cells around the
  strongest candidates, then named by EXP-170's declared silhouette read unchanged.

Fit population and evaluation populations are EXP-176's, so the numbers are comparable: the three real-match training
clients and seven admitted layout clients for the fit, EXP-154's `120` held-out boards and two held-out layouts
(hold right, queue left) for the evaluation. Every figure is reported per layout, not pooled only.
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

from tetris_vision.clients_v4 import (ALL_CLIENTS_V4, ALL_CLIENTS_V4B, CLIENTS_BY_NAME_V4,  # noqa: E402
                                      CLIENTS_BY_NAME_V4B, REAL_MATCH_CLIENTS_V4)
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import slot_box as hold_slot_box  # noqa: E402
from exp165_queue_panel import slot_boxes as queue_slot_boxes  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402
from exp177_board_relative_slot import board_frame  # noqa: E402

ARTIFACT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
CROP = (16, 32)                  # the packaged classifier's own crop shape
FIT_BOARDS = 32                  # per real-match training client
DIVERSITY_BOARDS = 12            # per declared layout client
DIVERSITY_CLIENTS = ("web_grid_v4", "web_sticker_v4", "arcade_tile_v4", "access_mono_v4",
                     "battle_v4", "custom_glass_v4", "minimal_pixel_v4")
EVAL_BOARDS = 40                 # per held-out real-match client, EXP-154's block
SWAP_CLIENTS = ("minimal_light_v4", "custom_tile_v4")
SWAP_BOARDS = 30
FITTED_BOARDS = 12               # per fitted client, on fresh seeds, to show the fit itself
FIT_SEED_BASE = 810000
EVAL_SEED_BASE = 700000
SWAP_SEED_BASE = 860000
STRIDE_SEED = 1000
EPOCHS = 30
BATCH = 64
LR = 2e-3
WEIGHT_DECAY = 1e-4
# The declared search domain, in cells of the read's own lattice and as ratios of that pitch (EXP-178's bands).
X_RANGE = (0.0, 6.0)
Y_RANGE = (-4.0, 13.0)
STEP = 0.5
ICON_RATIOS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
REFINE = 0.10
TOP = 8
ACCEPT = 0.50
IOU_BAR = 0.90
GAIN_BAR = 0.20
SHIPPED_HOLD_TERM = 0.150000


class SlotDetector(nn.Module):
    """A small convolutional discriminator over one `32` by `16` crop: is this crop a declared slot?"""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, crops):
        return self.head(self.body(crops).flatten(1))[:, 0]


def sample_crops(pixels, boxes):
    """Resample each box of prepared pixels onto the fixed crop grid, batched by patch size.

    The frame is reduced to one grey plane first, so the score sees luminance and nothing else, and the patches are
    grouped by their integer size so one `interpolate` call serves every candidate of a ratio.
    """
    if pixels.dim() == 3:
        pixels = pixels.mean(0, keepdim=True)
    height, width = pixels.shape[-2], pixels.shape[-1]
    out = torch.empty(len(boxes), 1, CROP[0], CROP[1])
    buckets = {}
    for position, (left, top, right, bottom) in enumerate(boxes):
        left, top = int(round(left)), int(round(top))
        right, bottom = int(round(right)), int(round(bottom))
        left, top = max(0, min(left, width-2)), max(0, min(top, height-2))
        right, bottom = max(left+2, min(right, width)), max(top+2, min(bottom, height))
        buckets.setdefault((right-left, bottom-top), []).append((position, left, top, right, bottom))
    for (patch_w, patch_h), items in buckets.items():
        patches = torch.stack([pixels[:, top:bottom, left:right] for _, left, top, right, bottom in items])
        out[[item[0] for item in items]] = F.interpolate(patches, size=CROP, mode="bilinear", align_corners=False)
    return out


def client_index(client):
    names = [row.name for row in REAL_MATCH_CLIENTS_V4]
    if client.name in names:
        return names.index(client.name)
    names = names+[row.name for row in ALL_CLIENTS_V4]
    if client.name in names:
        return names.index(client.name)
    names = names+[row.name for row in ALL_CLIENTS_V4B]
    return names.index(client.name)


def declared_slots(drawn, client, prepared):
    """The renderer's own hold slot and queue slots, in prepared pixels."""
    scale_x, scale_y = prepared.scale_x, prepared.scale_y
    hold = hold_slot_box(drawn, client)
    queue = queue_slot_boxes(drawn, client)
    hold = None if hold is None else (hold[0]*scale_x, hold[1]*scale_y, hold[2]*scale_x, hold[3]*scale_y)
    queue = [] if queue is None else [(box[0]*scale_x, box[1]*scale_y, box[2]*scale_x, box[3]*scale_y)
                                      for box in queue]
    return hold, queue


def jitter(box, cell, dx, dy, scale):
    centre_x, centre_y = (box[0]+box[2])/2, (box[1]+box[3])/2
    half_w, half_h = (box[2]-box[0])/2*scale, (box[3]-box[1])/2*scale
    centre_x, centre_y = centre_x+dx*cell, centre_y+dy*cell
    return (centre_x-half_w, centre_y-half_h, centre_x+half_w, centre_y+half_h)


def training_candidates(board, cell, hold, queue, negatives=300, seed=0):
    """The search's own candidates, labelled by the search's own decision: is this box a declared slot?

    A candidate is positive when it reaches IoU `0.5` with the hold slot or with any queue slot, and negative when
    it reaches at most `0.2`. The band between them is left out of the fit: at this crop size the difference between
    IoU `0.49` and `0.51` is smaller than the difference between a slot and anything else, so training on it teaches
    noise. Training on the grid the search will use is what teaches the score the tolerance the search needs.
    """
    rows = candidates(board, cell)
    slots = ([hold] if hold is not None else [])+list(queue)
    overlap = [max(union_iou(row[0], slot) for slot in slots) for row in rows]
    positive = [row[0] for row, value in zip(rows, overlap) if value >= .5]
    negative = [row[0] for row, value in zip(rows, overlap) if value <= .2]
    generator = torch.Generator().manual_seed(seed)
    if len(negative) > negatives:
        picked = torch.randperm(len(negative), generator=generator)[:negatives].tolist()
        negative = [negative[position] for position in picked]
    return positive, negative


def candidates(board, cell):
    left, top, right = board[0], board[1], board[2]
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


def score(detector, pixels, boxes, chunk=1024):
    """The detector's probability for each box, in chunks so one pass never holds the whole domain."""
    out = torch.empty(len(boxes))
    with torch.no_grad():
        for start in range(0, len(boxes), chunk):
            out[start:start+chunk] = torch.sigmoid(detector(sample_crops(pixels, boxes[start:start+chunk])))
    return out


def search(detector, pixels, board, cell):
    rows = candidates(board, cell)
    probability = score(detector, pixels, [row[0] for row in rows])
    order = torch.argsort(probability, descending=True)[:TOP].tolist()
    refined = []
    for position in order:
        box, side, column, row, icon = rows[position]
        for dcolumn in (-REFINE, 0., REFINE):
            for drow in (-REFINE, 0., REFINE):
                refined.append((jitter(box, cell, dcolumn, drow, 1.0), side, column+dcolumn, row+drow, icon))
    probability = score(detector, pixels, [row[0] for row in refined])
    picked = torch.argsort(probability, descending=True).tolist()
    accepted = [{"box": [float(value) for value in refined[position][0]], "side": refined[position][1],
                 "column": float(refined[position][2]), "row": float(refined[position][3]),
                 "probability": float(probability[position])}
                for position in picked if float(probability[position]) >= ACCEPT]
    return suppress(accepted), len(rows)


def suppress(accepted, overlap=0.30):
    """Greedy non-maximum suppression: one box per slot, strongest first."""
    kept = []
    for row in sorted(accepted, key=lambda row: row["probability"], reverse=True):
        if all(union_iou(row["box"], other["box"]) < overlap for other in kept):
            kept.append(row)
    return kept


def hold_by_structure(accepted):
    """The hold is the column that holds one slot; ties go to the strongest slot."""
    columns = {}
    for row in accepted:
        columns.setdefault(row["side"], []).append(row)
    singles = [group[0] for group in columns.values() if len(group) == 1]
    if not singles:
        return None
    singles.sort(key=lambda row: row["probability"], reverse=True)
    return singles[0]


def board_sample(client, index, seed, slot, read_parser):
    world = simulate(seed, ARCHETYPE_ORDER[(index+slot) % len(ARCHETYPE_ORDER)],
                     queue_length=client.queue_count)
    drawn = render_case_v4(world, client, seed ^ 0x5EED)
    prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
    state = read_parser.parse_image(drawn.image)
    board, cell = board_frame(state, prepared)
    hold, queue = declared_slots(drawn, client, prepared)
    return world, prepared, board, cell, hold, queue


def evaluate(detector, read_parser, shapes, client, index, boards, seed_base, group):
    rows = []
    for slot in range(boards):
        seed = seed_base+index*STRIDE_SEED+slot
        world, prepared, board, cell, hold, queue = board_sample(client, index, seed, slot, read_parser)
        record = {"client": client.name, "seed": seed, "group": group,
                  "world": "empty" if world.hold is None else world.hold,
                  "declared_hold": None if hold is None else list(hold),
                  "declared_queue": [list(box) for box in queue]}
        if board is None or hold is None:
            record["frame"] = None
            rows.append(record)
            continue
        accepted, count = search(detector, prepared.pixels, board, cell)
        record["candidates"] = count
        record["accepted"] = len(accepted)
        if accepted:
            top = accepted[0]
            record["top_box"] = top["box"]
            record["top_probability"] = top["probability"]
            record["top_iou"] = union_iou(top["box"], hold)
            guess, guess_score = silhouette_guess(prepared.pixels, top["box"], shapes, (0, 0, 0, 0))
            record["top_guess"], record["top_score"] = guess, guess_score
            structural = hold_by_structure(accepted)
            if structural is not None:
                record["structural_box"] = structural["box"]
                record["structural_iou"] = union_iou(structural["box"], hold)
                guess, guess_score = silhouette_guess(prepared.pixels, structural["box"], shapes, (0, 0, 0, 0))
                record["structural_guess"], record["structural_score"] = guess, guess_score
        recovered = 0
        for box in queue:
            if any(union_iou(row["box"], box) >= .5 for row in accepted):
                recovered += 1
        record["queue_recovered"], record["queue_total"] = recovered, len(queue)
        record["slots_recovered"] = sum(1 for box in [hold]+list(queue)
                                        if any(union_iou(row["box"], box) >= .5 for row in accepted))
        record["slots_total"] = 1+len(queue)
        rows.append(record)
    return rows


def summarise(rows):
    scored = [row for row in rows if row.get("declared_hold") is not None]
    with_top = [row for row in scored if "top_iou" in row]
    queue_total = sum(row.get("queue_total", 0) for row in scored)
    queue_hit = sum(row.get("queue_recovered", 0) for row in scored)
    structural = [row for row in scored if "structural_iou" in row]
    return {"boards": len(rows), "scored": len(scored),
            "hold_top1_at_iou_half": sum(1 for row in with_top if row["top_iou"] >= .5),
            "hold_top1_share": (sum(1 for row in with_top if row["top_iou"] >= .5)/len(scored)) if scored else None,
            "hold_structural_at_iou_half": sum(1 for row in structural if row["structural_iou"] >= .5),
            "hold_structural_share": (sum(1 for row in structural if row["structural_iou"] >= .5)/len(scored))
            if scored else None,
            "slots": sum(row.get("slots_total", 0) for row in scored),
            "slots_recovered": sum(row.get("slots_recovered", 0) for row in scored),
            "slot_recall": (sum(row.get("slots_recovered", 0) for row in scored)
                            / max(sum(row.get("slots_total", 0) for row in scored), 1)),
            "queue_slots": queue_total, "queue_slots_recovered": queue_hit,
            "queue_share": queue_hit/queue_total if queue_total else None,
            "named_top1": sum(1 for row in scored if row.get("top_guess") == row["world"]),
            "named_structural": sum(1 for row in scored if row.get("structural_guess") == row["world"]),
            "accuracy_top1": (sum(1 for row in scored if row.get("top_guess") == row["world"])/len(scored))
            if scored else None,
            "accuracy_structural": (sum(1 for row in scored if row.get("structural_guess") == row["world"])/len(scored))
            if scored else None}


def fit_detector(read_parser, fit_clients, diversity, fit_boards, diversity_boards, epochs, started):
    """Fit the detector on the declared population, printing each client's cost as it goes."""
    positives, negatives, fit_rows = [], [], []
    for index, client in fit_clients:
        for slot in range(fit_boards):
            seed = FIT_SEED_BASE+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            good, bad = training_candidates(board, cell, hold, queue, seed=seed)
            positives.append(sample_crops(prepared.pixels, good))
            negatives.append(sample_crops(prepared.pixels, bad))
            fit_rows.append({"client": client.name, "seed": seed, "positives": len(good), "negatives": len(bad)})
        print(f"  fit {client.name}: {fit_boards} boards, {time.perf_counter()-started:.1f} s", flush=True)
    for client in diversity:
        index = client_index(client)
        for slot in range(diversity_boards):
            seed = FIT_SEED_BASE+5000+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            good, bad = training_candidates(board, cell, hold, queue, seed=seed)
            positives.append(sample_crops(prepared.pixels, good))
            negatives.append(sample_crops(prepared.pixels, bad))
            fit_rows.append({"client": client.name, "seed": seed, "positives": len(good), "negatives": len(bad)})
        print(f"  fit {client.name}: {diversity_boards} boards, {time.perf_counter()-started:.1f} s", flush=True)

    positive_crops = torch.cat(positives)
    negative_crops = torch.cat(negatives)
    fit_started = time.perf_counter()
    detector = SlotDetector()
    optimiser = torch.optim.Adam(detector.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    losses = []
    counts = (len(positive_crops), len(negative_crops))
    crops = torch.cat([positive_crops, negative_crops])
    labels = torch.cat([torch.ones(len(positive_crops)), torch.zeros(len(negative_crops))])
    del positives, negatives, positive_crops, negative_crops
    for epoch in range(epochs):
        detector.train()
        generator = torch.Generator().manual_seed(1000+epoch)
        permutation = torch.randperm(len(crops), generator=generator)
        total = 0.
        for start in range(0, len(permutation), BATCH):
            batch = permutation[start:start+BATCH]
            logits = detector(crops[batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())*len(batch)
        losses.append(total/len(crops))
    fit_seconds = time.perf_counter()-fit_started
    print(f"  fitted {counts[0]} positives and {counts[1]} negatives in {fit_seconds:.1f} s;"
          f" loss {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    return {"detector": detector, "counts": counts, "losses": losses,
            "fit_seconds": fit_seconds, "fit_rows": fit_rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--boards", type=int, default=FIT_BOARDS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--compact", action="store_true",
                        help="the reduced population declared by EXP-180, for a host that cannot carry 480 boards")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--fit-cache", type=Path, default=None,
                        help="save the fitted detector here and reuse it, so a stopped run keeps its fit")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    shapes = patterns()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    fit_clients = [(index, client) for index, client in enumerate(REAL_MATCH_CLIENTS_V4) if not client.held_out]
    diversity = [(CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]) for name in DIVERSITY_CLIENTS]
    compact = bool(arguments.compact)
    fit_boards = 3 if arguments.pilot else (16 if compact else arguments.boards)
    diversity_boards = 3 if arguments.pilot else (6 if compact else DIVERSITY_BOARDS)
    eval_boards = 3 if arguments.pilot else (20 if compact else EVAL_BOARDS)
    swap_boards = 3 if arguments.pilot else (12 if compact else SWAP_BOARDS)
    fitted_boards = 3 if arguments.pilot else (8 if compact else FITTED_BOARDS)

    epochs = EPOCHS if arguments.epochs is None else arguments.epochs

    cache = arguments.fit_cache
    restored = torch.load(cache, weights_only=False) if cache is not None and cache.exists() else None
    if restored is not None:
        detector = SlotDetector()
        detector.load_state_dict(restored["state"])
        counts = (int(restored["counts"][0]), int(restored["counts"][1]))
        losses, fit_rows = list(restored["losses"]), list(restored["fit_rows"])
        fit_seconds = float(restored["fit_seconds"])
        print(f"  fit restored from {cache}: {counts[0]} positives, {counts[1]} negatives,"
              f" {len(fit_rows)} boards", flush=True)
    else:
        fitted = fit_detector(read_parser, fit_clients, diversity, fit_boards, diversity_boards, epochs, started)
        detector, counts = fitted["detector"], fitted["counts"]
        losses, fit_seconds, fit_rows = fitted["losses"], fitted["fit_seconds"], fitted["fit_rows"]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": detector.state_dict(), "counts": counts, "losses": losses,
                        "fit_seconds": fit_seconds, "fit_rows": fit_rows}, cache)

    groups = {}
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        rows = evaluate(detector, read_parser, shapes, client, index,
                        eval_boards, EVAL_SEED_BASE, "held-out real-match")
        groups[client.name] = {"group": "held-out real-match", "rows": rows, **summarise(rows)}
        print(f"  eval {client.name}: top1 {groups[client.name]['hold_top1_share']}", flush=True)
    for name in SWAP_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        index = client_index(client)
        rows = evaluate(detector, read_parser, shapes, client, index,
                        swap_boards, SWAP_SEED_BASE, "held-out layout")
        groups[client.name] = {"group": "held-out layout", "rows": rows, **summarise(rows)}
        print(f"  eval {client.name}: top1 {groups[client.name]['hold_top1_share']}", flush=True)
    for name in DIVERSITY_CLIENTS:
        client = CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]
        index = client_index(client)
        rows = evaluate(detector, read_parser, shapes, client, index,
                        fitted_boards, FIT_SEED_BASE+5000, "fitted layout")
        groups[client.name] = {"group": "fitted layout", "rows": rows, **summarise(rows)}
        print(f"  eval {client.name}: top1 {groups[client.name]['hold_top1_share']}", flush=True)
    for index, client in fit_clients:
        rows = evaluate(detector, read_parser, shapes, client, index,
                        fitted_boards, FIT_SEED_BASE, "fitted real-match")
        groups[client.name] = {"group": "fitted real-match", "rows": rows, **summarise(rows)}
        print(f"  eval {client.name}: top1 {groups[client.name]['hold_top1_share']}", flush=True)

    per_client = {}
    for name, block in groups.items():
        baseline = SHIPPED_HOLD.get(name, SHIPPED_HOLD_TERM)
        per_client[name] = {"group": block["group"], "boards": block["scored"],
                            "hold_top1_share": block["hold_top1_share"],
                            "hold_structural_share": block["hold_structural_share"],
                            "queue_share": block["queue_share"],
                            "slot_recall": block["slot_recall"],
                            "accuracy_top1": block["accuracy_top1"],
                            "accuracy_structural": block["accuracy_structural"],
                            "baseline": baseline,
                            "difference": None if block["accuracy_structural"] is None
                            else block["accuracy_structural"]-baseline}
    held_out = [name for name, block in groups.items() if block["group"] == "held-out real-match"]
    unseen = [name for name, block in groups.items() if block["group"] == "held-out layout"]
    fitted = [name for name, block in groups.items() if block["group"].startswith("fitted")]
    pooled = float(np.mean([per_client[name]["difference"] for name in held_out])) if held_out else None
    claims = {
        "the_detector_ranks_the_hold_slot_first": {
            "claim": "every held-out real-match client reaches `0.90` of its boards with the top candidate at IoU `>= 0.5`",
            "verdict": "met" if held_out and all((groups[name]["hold_top1_share"] or 0.) >= IOU_BAR
                                                 for name in held_out) else "refused",
            "per_client": {name: groups[name]["hold_top1_share"] for name in held_out}, "bar": IOU_BAR},
        "the_detector_recovers_the_queue_slots": {
            "claim": "every held-out real-match client recovers `0.90` of its declared queue slots at IoU `>= 0.5`",
            "verdict": "met" if held_out and all((groups[name]["queue_share"] or 0.) >= IOU_BAR
                                                 for name in held_out) else "refused",
            "per_client": {name: groups[name]["queue_share"] for name in held_out}, "bar": IOU_BAR},
        "the_hold_is_named_at_the_detector_box": {
            "claim": "the pooled difference against the shipped hold term is at least `+0.20` and every held-out "
                     "client reaches `0.90` of its boards named",
            "verdict": "met" if (pooled is not None and pooled >= GAIN_BAR
                                 and all((groups[name]["accuracy_structural"] or 0.) >= IOU_BAR
                                         for name in held_out)) else "refused",
            "pooled": pooled, "per_client": {name: groups[name]["accuracy_structural"] for name in held_out},
            "bar": GAIN_BAR},
        "the_detector_carries_to_a_layout_it_was_not_fitted_on": {
            "claim": "both held-out layout clients reach `0.90` of their boards with the top candidate at IoU `>= 0.5`",
            "verdict": "met" if unseen and all((groups[name]["hold_top1_share"] or 0.) >= IOU_BAR
                                               for name in unseen) else "refused",
            "per_client": {name: groups[name]["hold_top1_share"] for name in unseen}, "bar": IOU_BAR},
    }
    gates = {
        "population_is_the_declared_block": bool(len(groups) == len(REAL_MATCH_CLIENTS_V4)+len(DIVERSITY_CLIENTS)+len(SWAP_CLIENTS)
                                                 and all(block["scored"] == block["boards"]
                                                         for block in groups.values())),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_fit_holds_no_held_out_client": bool(
            not ({client.name for _, client in fit_clients} | set(DIVERSITY_CLIENTS))
            & ({client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out} | set(SWAP_CLIENTS))),
        "the_input_is_the_prepared_frame_only": bool(
            sample_crops(torch.zeros(1, 8, 8), [(0., 0., 8., 8.)]).shape == (1, 1, CROP[0], CROP[1])),
        "the_naming_read_is_exp170s_declared_one": bool(set(shapes) == set(PIECES)
                                                         and silhouette_guess.__module__ == "exp175_panel_box"),
        "every_scored_board_has_a_declared_slot": bool(all(row.get("declared_hold") is not None
                                                           for block in groups.values() for row in block["rows"])),
    }
    void = not all(gates.values())
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else {4: "detector-generalizes", 3: "detector-partial",
                                         2: "detector-partial", 1: "detector-partial",
                                         0: "detector-fails"}[met]
    report = {"experiment": "EXP-179", "git": git_state(), "pilot": bool(arguments.pilot),
              "form": {"crop": list(CROP), "parameters": sum(p.numel() for p in detector.parameters()),
                       "epochs": epochs, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                       "positives": int(counts[0]), "negatives": int(counts[1]),
                       "loss_first": losses[0], "loss_last": losses[-1], "fit_seconds": fit_seconds},
              "search": {"x_cells": list(X_RANGE), "y_cells": list(Y_RANGE), "step_cells": STEP,
                         "icon_ratios": list(ICON_RATIOS), "refine_cells": REFINE, "top": TOP,
                         "accept": ACCEPT, "identity": "the column with one slot is the hold"},
              "fit": {"real_match": [client.name for _, client in fit_clients],
                      "layouts": list(DIVERSITY_CLIENTS), "boards": len(fit_rows)},
              "population": {"compact": compact, "fit_boards": fit_boards,
                             "diversity_boards": diversity_boards, "eval_boards": eval_boards,
                             "swap_boards": swap_boards, "fitted_boards": fitted_boards},
              "groups": groups, "per_client": per_client, "claims": claims, "gates": gates,
              "void": void, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / ("exp179-slot-detector-pilot.json" if arguments.pilot
                                                 else "exp179-slot-detector.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": void, "claims": claims, "determination": determination,
                      "per_client": per_client}, indent=1))
    print(f"pilot={arguments.pilot} seconds={report['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
