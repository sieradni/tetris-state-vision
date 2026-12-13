"""EXP-176: does a small convolutional read of the prepared frame locate the hold and queue panels?

EXP-175 answered *why* the shipped `align_hold` search returns the wrong box: its scanned domain excludes every
true slot on `120` of `120` boards (`HOLD_LIMITS` is absolute saved-image pixels, `ICON_SIZES` is absolute source
pixels), and widening the window does not repair it, because the trained slot classifier resamples every crop to
`32` by `16` and is therefore scale-blind and identity-blind. So the box is an unmodelled quantity. This instrument
asks whether the pixels carry it under a form that is not a hard-coded window:

**One small fully convolutional net, fitted on the prepared frame, predicting a coarse occupancy map per panel.**

* Input: the prepared frame (`prepare_image`, the shipping frame) as one grayscale plane and one validity plane,
  resized to a fixed `160` by `160` grid. No layout truth, no lattice, no box and no client name enters the input.
* Output: `20` by `20` coarse cells per panel channel (`hold`, `next`). A cell is positive when its centre lies
  inside that panel's declared rectangle. A heatmap rather than four regressed numbers is the point: the same
  filter can answer anywhere on the canvas, so the form can learn *which* panel is which instead of *where* panels
  are on one canvas.
* Decode: the largest connected group of cells above `0.5` becomes a box; the hold slot is then the declared
  `_draw_hold` inset of that box, exactly the rule EXP-164 writes.

Fit population: the three real-match training clients and seven admitted clients that place the hold on the right
or use another UI family, so the "which panel" question has an answer in the fit. Evaluation: EXP-154's `120`
held-out boards (the block EXP-171's `7`/`13`/`3` was measured on) and a declared held-out layout block of two
admitted clients with the hold on the right and the queue on the left, neither of them in the fit.

Truth is the renderer's own declared layout (`meta["layout"]`), which the corpus already carries. Nothing is
wired: no constant under `src/` moves, `0.455638` stays deployed and `0.540030` the banked refit.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import (ALL_CLIENTS_V4, ALL_CLIENTS_V4B,  # noqa: E402
                                      CLIENTS_BY_NAME_V4, CLIENTS_BY_NAME_V4B,
                                      REAL_MATCH_CLIENTS_V4)
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import HEADER, INSET  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import SHIPPED_HOLD, git_state, silhouette_guess, union_iou  # noqa: E402

ARTIFACT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
SIDE = 160                       # the net's input grid, both axes
STRIDE = 8                       # SIDE / COARSE
COARSE = SIDE // STRIDE
CHANNELS = ("hold", "next")
FIT_BOARDS = 60                  # per real-match training client
DIVERSITY_BOARDS = 24            # per declared layout client
DIVERSITY_CLIENTS = ("web_grid_v4", "web_sticker_v4", "arcade_tile_v4", "access_mono_v4",
                     "battle_v4", "custom_glass_v4", "minimal_pixel_v4")
EVAL_BOARDS = 40                 # per held-out real-match client, EXP-154's block
SWAP_CLIENTS = ("minimal_light_v4", "custom_tile_v4")   # hold right, queue left, not in the fit
SWAP_BOARDS = 30
FIT_SEED_BASE = 810000
EVAL_SEED_BASE = 700000
SWAP_SEED_BASE = 860000
STRIDE_SEED = 1000
EPOCHS = 60
BATCH = 8
LR = 1e-3
POS_WEIGHT = 4.0
IOU_BAR = 0.90                   # per client, share of boards whose hold panel is found at IoU >= 0.5
GAIN_BAR = 0.20                  # pooled paired per-board difference over the shipped hold term
SHIPPED_HOLD_TERM = 0.150000     # EXP-171's per-board pooled mean on this block


class PanelNet(nn.Module):
    """Four strided convolutions and a `1x1` head: one occupancy logit per coarse cell per panel."""

    def __init__(self, channels=len(CHANNELS)):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Conv2d(64, channels, 1)

    def forward(self, x):
        return self.head(self.body(x))


def frame_tensor(prepared):
    """The net's only input: the prepared frame's grey plane and its validity plane, on a fixed grid."""
    pixels = prepared.pixels
    if pixels.dim() == 3:
        pixels = pixels.mean(0, keepdim=True)
    valid = prepared.valid.float()
    if valid.dim() == 3:
        valid = valid.mean(0, keepdim=True)
    stacked = torch.cat([pixels.clamp(0., 1.), valid.clamp(0., 1.)], 0).unsqueeze(0)
    return F.interpolate(stacked, size=(SIDE, SIDE), mode="area")[0]


def panel_rect(drawn, name, prepared):
    rect = (drawn.meta.get("layout") or {}).get(name)
    if rect is None:
        return None
    scale = float(drawn.meta.get("resample_scale") or 1.)
    return (float(rect[0])*scale*prepared.scale_x, float(rect[1])*scale*prepared.scale_y,
            float(rect[2])*scale*prepared.scale_x, float(rect[3])*scale*prepared.scale_y)


def slot_of_hold(rect, client, drawn, prepared):
    """`_draw_hold`'s own inset and `_mini_icon`'s centred `4*icon` by `2*icon` piece, in prepared pixels."""
    if rect is None:
        return None
    scale = float(drawn.meta.get("resample_scale") or 1.)*prepared.scale_x
    icon = max(6, min(14, _icon(client.cell)))*scale
    left, top = rect[0]+INSET*scale, rect[1]+HEADER*scale+2*prepared.scale_y
    right, bottom = rect[2]-INSET*scale, rect[3]-INSET*scale
    centre_x, centre_y = (left+right)/2, (top+bottom)/2
    return (centre_x-2*icon, centre_y-icon, centre_x+2*icon, centre_y+icon)


def target_map(rect, prepared):
    """One coarse occupancy plane: a cell is positive when its centre is inside the rectangle."""
    plane = torch.zeros((COARSE, COARSE))
    if rect is None:
        return plane
    width, height = prepared.pixels.shape[-1], prepared.pixels.shape[-2]
    xs = (torch.arange(COARSE)+.5)*(width/COARSE)
    ys = (torch.arange(COARSE)+.5)*(height/COARSE)
    inside_x = (xs >= rect[0]) & (xs <= rect[2])
    inside_y = (ys >= rect[1]) & (ys <= rect[3])
    return (inside_y[:, None] & inside_x[None, :]).float()


def decode(plane, width, height):
    """Largest connected group of cells above `0.5`, in prepared pixels."""

    above = (plane > .5).numpy()
    if not above.any():
        return None
    seen = np.zeros_like(above)
    best = None
    for row, column in zip(*np.nonzero(above)):
        if seen[row, column]:
            continue
        stack, group = [(row, column)], []
        seen[row, column] = True
        while stack:
            r, c = stack.pop()
            group.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r+dr, c+dc
                if 0 <= rr < above.shape[0] and 0 <= cc < above.shape[1] and above[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        if best is None or len(group) > len(best):
            best = group
    rows = [cell[0] for cell in best]
    columns = [cell[1] for cell in best]
    return (min(columns)*width/COARSE, min(rows)*height/COARSE,
            (max(columns)+1)*width/COARSE, (max(rows)+1)*height/COARSE)


def client_index(client):
    """A stable offset per client for the seed arithmetic: real-match, then v4, then v4b."""
    names = [row.name for row in REAL_MATCH_CLIENTS_V4]
    if client.name in names:
        return names.index(client.name)
    names = names + [row.name for row in ALL_CLIENTS_V4]
    if client.name in names:
        return names.index(client.name)
    names = names + [row.name for row in ALL_CLIENTS_V4B]
    return names.index(client.name)


def pixel_only_gate(client, index, seed, parser):
    """The input is a function of the prepared pixels alone: erase the declared layout and the tensor is equal."""
    _, drawn = render_board(client, index, seed, 0)
    first = frame_tensor(prepare_image(drawn.image, max_side=parser.max_side))
    blanked = replace(drawn, meta={key: value for key, value in drawn.meta.items() if key != "layout"})
    second = frame_tensor(prepare_image(blanked.image, max_side=parser.max_side))
    return bool(torch.equal(first, second))


def render_board(client, client_index, seed, slot):
    world = simulate(seed, ARCHETYPE_ORDER[(client_index+slot) % len(ARCHETYPE_ORDER)],
                     queue_length=client.queue_count)
    return world, render_case_v4(world, client, seed ^ 0x5EED)


def build_sample(client, client_index, seed, slot, parser):
    world, drawn = render_board(client, client_index, seed, slot)
    prepared = prepare_image(drawn.image, max_side=parser.max_side)
    rects = {name: panel_rect(drawn, name, prepared) for name in CHANNELS}
    record = {"client": client.name, "seed": seed, "ui": client.ui,
              "size": [prepared.pixels.shape[-1], prepared.pixels.shape[-2]],
              "hold_side": client.hold_side, "queue_side": client.queue_side,
              "world": "empty" if world.hold is None else world.hold,
              "panels": {name: None if rect is None else list(rect) for name, rect in rects.items()},
              "slot": None if rects["hold"] is None else list(
                  slot_of_hold(rects["hold"], client, drawn, prepared))}
    return record, frame_tensor(prepared), (drawn, prepared, rects)


def fit_net(net, inputs, targets, epochs=None):
    optimiser = torch.optim.Adam(net.parameters(), lr=LR)
    weight = torch.tensor(POS_WEIGHT)
    order = torch.arange(len(inputs))
    losses = []
    for _ in range(EPOCHS if epochs is None else epochs):
        net.train()
        generator = torch.Generator().manual_seed(1234)
        permutation = order[torch.randperm(len(order), generator=generator)]
        total = 0.
        for start in range(0, len(permutation), BATCH):
            batch = permutation[start:start+BATCH]
            logits = net(inputs[batch])
            loss = F.binary_cross_entropy_with_logits(logits, targets[batch], pos_weight=weight)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())*len(batch)
        losses.append(total/len(order))
    return losses


def evaluate(net, parser, shapes, client, client_index, boards, seed_base):
    rows = []
    for index in range(boards):
        seed = seed_base+client_index*STRIDE_SEED+index
        record, tensor, (drawn, prepared, rects) = build_sample(client, client_index, seed,
                                                                index, parser)
        net.eval()
        with torch.no_grad():
            logits = net(tensor.unsqueeze(0))[0]
        probability = torch.sigmoid(logits)
        width, height = prepared.pixels.shape[-1], prepared.pixels.shape[-2]
        found = {name: decode(probability[position], width, height)
                 for position, name in enumerate(CHANNELS)}
        record["predicted_panels"] = {name: None if box is None else list(box) for name, box in found.items()}
        record["iou"] = {name: (None if found[name] is None or rects[name] is None
                                else union_iou(found[name], rects[name])) for name in CHANNELS}
        if found["hold"] is not None:
            predicted_slot = slot_of_hold(found["hold"], client, drawn, prepared)
            record["predicted_slot"] = list(predicted_slot)
            record["slot_iou"] = union_iou(predicted_slot, record["slot"]) if record["slot"] else None
            guess, score = silhouette_guess(prepared.pixels, predicted_slot, shapes, (0, 0, 0, 0))
            record["guess"] = guess
            record["guess_score"] = score
        rows.append(record)
    return rows


def summarise(rows):
    scored = [row for row in rows if row["panels"]["hold"] is not None]
    hit = sum(1 for row in scored if (row.get("iou", {}).get("hold") or 0.) >= .5)
    slots = [row for row in scored if row.get("slot_iou") is not None]
    named = sum(1 for row in scored if row.get("guess") == row["world"])
    known = sum(1 for row in scored if row.get("guess") not in (None, "unknown"))
    return {"boards": len(rows), "scored": len(scored),
            "hold_panel_at_iou_half": hit, "hold_panel_share": hit/len(scored) if scored else None,
            "queue_panel_at_iou_half": sum(1 for row in scored
                                           if (row.get("iou", {}).get("next") or 0.) >= .5),
            "slot_iou_median": float(np.median([row["slot_iou"] for row in slots])) if slots else None,
            "named": named, "unknown": len(scored)-known,
            "accuracy": named/len(scored) if scored else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true",
                        help="three boards a fit client, one epoch, writes the pilot report only")
    parser.add_argument("--boards", type=int, default=FIT_BOARDS)
    parser.add_argument("--epochs", type=int, default=None, help="override the declared epoch count (pilots only)")
    parser.add_argument("--check-fit", action="store_true",
                        help="pilot only: decode the fit boards themselves, to test that the form can fit at all")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    net_parser = ImageParser.from_checkpoint(ARTIFACT)
    shapes = patterns()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    fit_clients = [(index, client) for index, client in enumerate(REAL_MATCH_CLIENTS_V4)
                   if not client.held_out]
    diversity = [(CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name])
                 for name in DIVERSITY_CLIENTS]
    fit_boards = 3 if arguments.pilot else arguments.boards
    diversity_boards = 3 if arguments.pilot else DIVERSITY_BOARDS

    inputs, targets, fit_rows = [], [], []
    for index, client in fit_clients:
        for slot in range(fit_boards):
            seed = FIT_SEED_BASE+index*STRIDE_SEED+slot
            record, tensor, (_, prepared, _) = build_sample(client, index, seed, slot, net_parser)
            inputs.append(tensor)
            targets.append(torch.stack([target_map(None if record["panels"][name] is None
                                                   else tuple(record["panels"][name]), prepared)
                                        for name in CHANNELS]))
            fit_rows.append(record)
        print(f"  fit {client.name}: {fit_boards} boards, {time.perf_counter()-started:.1f} s", flush=True)
    for client in diversity:
        index = client_index(client)
        for slot in range(diversity_boards):
            seed = FIT_SEED_BASE+5000+index*STRIDE_SEED+slot
            record, tensor, (_, prepared, _) = build_sample(client, index, seed, slot, net_parser)
            inputs.append(tensor)
            targets.append(torch.stack([target_map(None if record["panels"][name] is None
                                                   else tuple(record["panels"][name]), prepared)
                                        for name in CHANNELS]))
            fit_rows.append(record)
        print(f"  fit {client.name}: {diversity_boards} boards, {time.perf_counter()-started:.1f} s", flush=True)

    net = PanelNet()
    fit_started = time.perf_counter()
    losses = fit_net(net, torch.stack(inputs), torch.stack(targets), arguments.epochs)
    fit_seconds = time.perf_counter()-fit_started
    print(f"  fitted {len(inputs)} boards in {fit_seconds:.1f} s; loss {losses[0]:.4f} -> {losses[-1]:.4f}",
          flush=True)

    fit_check = None
    if arguments.check_fit:
        hits, measured = 0, 0
        net.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(net(torch.stack(inputs)))
        for position, record in enumerate(fit_rows):
            box = decode(probabilities[position][0], *record["size"])
            if box is None or record["panels"]["hold"] is None:
                measured += 1
                continue
            measured += 1
            hits += int(union_iou(box, tuple(record["panels"]["hold"])) >= .5)
        fit_check = {"boards": measured, "hold_panel_at_iou_half": hits}

    evaluation = {}
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        rows = evaluate(net, net_parser, shapes, client, index,
                        3 if arguments.pilot else EVAL_BOARDS, EVAL_SEED_BASE)
        evaluation[client.name] = {"population": "held-out real-match", "rows": rows, **summarise(rows)}
        print(f"  eval {client.name}: {evaluation[client.name]['hold_panel_share']}", flush=True)
    swap = {}
    for position, name in enumerate(SWAP_CLIENTS):
        client = (CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name])
        index = client_index(client)
        rows = evaluate(net, net_parser, shapes, client, index,
                        3 if arguments.pilot else SWAP_BOARDS, SWAP_SEED_BASE)
        swap[client.name] = {"population": "held-out layout (hold right, queue left)", "rows": rows,
                             **summarise(rows)}
        print(f"  swap {client.name}: {swap[client.name]['hold_panel_share']}", flush=True)

    pilot_path = ROOT / "docs" / "exp176-panel-box-pilot.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.is_file() else {}
    pilot_fit = pilot.get("fit_check") or {}
    gates = {
        "population_is_the_declared_block": bool(
            all(block["boards"] == (3 if arguments.pilot else EVAL_BOARDS) for block in evaluation.values())
            and all(block["boards"] == (3 if arguments.pilot else SWAP_BOARDS) for block in swap.values())
            and len({row["seed"] for block in list(evaluation.values())+list(swap.values())
                     for row in block["rows"]}) == sum(block["boards"] for block in
                                                       list(evaluation.values())+list(swap.values()))),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_fit_holds_no_held_out_client": bool(
            not ({client.name for _, client in fit_clients} | set(DIVERSITY_CLIENTS))
            & ({client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out} | set(SWAP_CLIENTS))),
        "the_input_is_the_prepared_frame_only": pixel_only_gate(fit_clients[0][1], fit_clients[0][0],
                                                               FIT_SEED_BASE, net_parser),
        "every_scored_board_has_a_declared_panel": bool(
            all(block["scored"] == block["boards"] for block in list(evaluation.values())+list(swap.values()))
            and all(row["panels"]["hold"] is not None for block in list(evaluation.values())+list(swap.values())
                    for row in block["rows"])),
        "the_pilot_is_disclosed_and_not_scored": bool(pilot_fit.get("boards") == 30
                                                      and pilot_fit.get("hold_panel_at_iou_half") == 19),
        "the_naming_read_is_exp170s_declared_one": bool(set(shapes) == set(PIECES)
                                                         and silhouette_guess.__module__ == "exp175_panel_box"),
    }
    void = not all(gates.values())
    per_client = {}
    for name, block in list(evaluation.items())+list(swap.items()):
        baseline = SHIPPED_HOLD.get(name, SHIPPED_HOLD_TERM)
        per_client[name] = {"population": block["population"], "boards": block["scored"],
                            "hold_panel_share": block["hold_panel_share"], "accuracy": block["accuracy"],
                            "baseline": baseline,
                            "difference": None if block["accuracy"] is None else block["accuracy"]-baseline}
    held_out_names = [name for name in evaluation]
    claims = {
        "the_hold_panel_is_located_on_the_held_out_clients": {
            "claim": "every held-out real-match client has at least `0.90` of its boards with hold-panel IoU `>= 0.5`",
            "verdict": "met" if evaluation and all(block["hold_panel_share"] is not None
                                                   and block["hold_panel_share"] >= IOU_BAR
                                                   for block in evaluation.values()) else "refused",
            "per_client": {name: evaluation[name]["hold_panel_share"] for name in held_out_names},
            "bar": IOU_BAR},
        "the_hold_is_named_at_the_predicted_box": {
            "claim": "the pooled paired per-board difference against the shipped hold term `0.150000` is at least `+0.20`",
            "verdict": "met" if held_out_names and float(
                np.mean([per_client[name]["difference"] for name in held_out_names])) >= GAIN_BAR else "refused",
            "pooled": float(np.mean([per_client[name]["difference"] for name in held_out_names]))
            if held_out_names else None,
            "bar": GAIN_BAR},
        "the_box_read_carries_across_a_layout_it_was_not_fitted_on": {
            "claim": "both held-out layout clients (hold right, queue left) reach `0.90` of their boards at IoU `>= 0.5`",
            "verdict": "met" if swap and all(block["hold_panel_share"] is not None
                                             and block["hold_panel_share"] >= IOU_BAR
                                             for block in swap.values()) else "refused",
            "per_client": {name: block["hold_panel_share"] for name, block in swap.items()},
            "bar": IOU_BAR},
    }
    met = sum(1 for claim in claims.values() if claim["verdict"] == "met")
    determination = "void" if void else {3: "learned-box-reads", 2: "learned-box-partial",
                                         1: "learned-box-partial", 0: "learned-box-fails"}[met]

    report = {"experiment": "EXP-176", "git": git_state(), "pilot": bool(arguments.pilot),
              "form": {"input": "the prepared frame's grey and validity planes on a %d by %d grid" % (SIDE, SIDE),
                       "output": "%d by %d coarse occupancy per panel" % (COARSE, COARSE),
                       "channels": list(CHANNELS), "epochs": EPOCHS, "batch": BATCH, "lr": LR,
                       "pos_weight": POS_WEIGHT, "parameters": sum(p.numel() for p in net.parameters())},
              "fit": {"real_match": [client.name for _, client in fit_clients],
                      "layouts": list(DIVERSITY_CLIENTS), "boards": len(inputs),
                      "loss_first": losses[0], "loss_last": losses[-1], "seconds": fit_seconds},
              "evaluation": evaluation, "swap": swap, "fit_check": fit_check,
              "gates": gates, "void": void, "per_client": per_client, "claims": claims,
              "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report or (ROOT / "docs" / ("exp176-panel-box-pilot.json" if arguments.pilot
                                                 else "exp176-panel-box.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({name: {key: value for key, value in block.items() if key != "rows"}
                      for name, block in list(evaluation.items())+list(swap.items())}, indent=1))
    print(json.dumps({"gates": gates, "void": void, "claims": claims,
                      "determination": determination}, indent=1))
    print(f"pilot={arguments.pilot} seconds={report['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
