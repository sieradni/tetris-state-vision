"""EXP-187: predict the hold panel's rectangle from the playfield, the lattice and the declared panel offsets.

EXP-186 closed the candidate-crop search family: with the panel inside the pool (`0.658` and `0.819` best IoU on the two
never-fitted layouts) the unchanged score still ranked the true slot at `504.5` and `2392`, so hold share stayed `0.000`.
The reframe is that the slot **rectangle is determined, not searched**: the hold panel sits a near-constant distance from
the frame edge on its declared side, so the playfield's own rectangle, the cell pitch and the declared panel side and
offsets fix it.

This instrument estimates that mapping on the **seven fitted layouts only** and applies it unchanged:

* `pad` - the hold panel's far edge to the frame edge on its declared side, in cells (median over the fitted boards,
  pooled per declared side when that side has at least eight fitted boards);
* `width` - the hold panel's width in cells (median, same pooling);
* `height` - the hold panel's height in cells (median, pooled);
* the vertical band - the fitted `5`th and `95`th percentiles of the panel's top relative to the playfield's top, in
  cells.

The predicted rectangle is then the band from the frame edge inward by `pad` and `width` and from the playfield's top by
that vertical range. It is consumed **whole**: the existing naming read (`silhouette_guess`, unchanged) names the piece in
that rectangle. Nothing else is touched - no candidate grid, no threshold, no crop, no head, no label.

Every board records the predicted band and the tight fitted-height box, the IoU each reaches with the true panel, the
predicted centre's offset in cells, the naming answer and whether it equals the declared hold piece, and - from the
committed EXP-186 report at the same client and seed - the deployed path's own naming answer, so the comparison is paired.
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
import exp179_slot_detector as base  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess, union_iou  # noqa: E402

FITTED_LAYOUTS = list(base.DIVERSITY_CLIENTS)
SWAP_CLIENTS = list(base.SWAP_CLIENTS)
FIT_SEED_BASE = base.FIT_SEED_BASE
STRIDE_SEED = base.STRIDE_SEED
EVAL_SEED_BASE = base.EVAL_SEED_BASE
SWAP_SEED_BASE = base.SWAP_SEED_BASE
BAR_CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "minimal_light_v4", "custom_tile_v4")
IOU_BAR = 0.50
LOCALIZE_SHARE = 0.50
LOCALIZE_DX = 1.0
FITTED_NAMING_BAR = 0.839
NAMING_BAR = 0.50
POOLED_NAMING_BAR = 0.455638
OFFSET_MEDIAN_BAR = 22.7
DEPLOYED_REPORT = ROOT / "docs" / "exp186-panel-window.json"
PART_GROUPS = {0: ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout"),
               1: ("fitted layout", "fitted real-match"),
               2: ("held-out real-match",),
               3: ("held-out layout",)}


def clients_of(name):
    return CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]


def panel_side(name):
    """The declared side of the hold panel: a client declaration, never a pixel measurement."""
    client = clients_of(name)
    return 1 if client.hold_side == "right" else -1


def geometry(board, cell, hold, width):
    """The truth's geometry relative to the playfield and the frame, in cells."""
    left, top, right, bottom = board
    side = panel_side_of_box(board, hold)
    edge = width if side > 0 else 0.0
    far = (edge-hold[2])/cell if side > 0 else hold[0]/cell
    return {"side": side, "pad": far, "width": (hold[2]-hold[0])/cell,
            "top": (hold[1]-top)/cell, "height": (hold[3]-hold[1])/cell,
            "dx": ((hold[0]+hold[2])/2-(right if side > 0 else left))/cell*side}


def panel_side_of_box(board, box):
    return 1 if (box[0]+box[2])/2 >= (board[0]+board[2])/2 else -1


def fit(rows, width_of):
    """The mapping's constants, estimated on the seven fitted layouts only."""
    entries = []
    for row in rows:
        if row["group"] != "fitted layout":
            continue
        left, top, right, bottom = row["playfield"]
        hold = row["declared_hold"]
        cell, width = row["cell"], width_of(row)
        entry = geometry(row["playfield"], cell, hold, width)
        entries.append(entry)
    if not entries:
        raise SystemExit("the fit needs the fitted-layout rows")
    pooled = {"pad": float(np.median([entry["pad"] for entry in entries])),
              "top": float(np.median([entry["top"] for entry in entries])),
              "width": float(np.median([entry["width"] for entry in entries])),
              "height": float(np.median([entry["height"] for entry in entries])),
              "top_low": float(np.percentile([entry["top"] for entry in entries], 5)),
              "top_high": float(np.percentile([entry["top"] for entry in entries], 95))}
    by_side = {}
    for side in (-1, 1):
        members = [entry for entry in entries if entry["side"] == side]
        by_side[str(side)] = {"boards": len(members),
                              "pad": float(np.median([entry["pad"] for entry in members])) if members else None,
                              "width": float(np.median([entry["width"] for entry in members])) if members else None}
    constants = dict(pooled)
    for side in (-1, 1):
        block = by_side[str(side)]
        if block["boards"] >= 8:
            constants["pad_side_%d" % side] = block["pad"]
            constants["width_side_%d" % side] = block["width"]
    return constants, {"pooled": pooled, "by_side": by_side, "boards": len(entries)}


def predict(board, cell, width, side, constants):
    """The predicted rectangles, from the playfield, the pitch, the frame edge and the fitted constants."""
    left, top, right, bottom = board
    pad = constants.get("pad_side_%d" % side, constants["pad"])
    panel = constants.get("width_side_%d" % side, constants["width"])
    edge = width if side > 0 else 0.0
    far = edge-side*pad*cell
    near = far-side*panel*cell
    x0, x1 = min(near, far), max(near, far)
    terminal = constants["top"]
    tight = (x0, top+terminal*cell, x1, top+(terminal+constants["height"])*cell)
    band = (x0, top+constants["top_low"]*cell, x1, top+constants["top_high"]*cell)
    return tight, band, {"pad": pad, "width": panel, "top": terminal, "height": constants["height"],
                         "top_band": [constants["top_low"], constants["top_high"]]}


def deployed_naming():
    """The deployed path's per-client naming accuracy, from the committed EXP-186 report.

    EXP-186's merged rows carry the aggregate per client and not the per-board answer, so the comparison is at client
    level on the same population and seeds; the report is the same one EXP-186 decided on.
    """
    if not DEPLOYED_REPORT.exists():
        return {}
    report = json.loads(DEPLOYED_REPORT.read_text(encoding="utf-8"))
    return {name: float(block["accuracy"]) for name, block in report["per_client"].items()}


def deployed_seeds():
    """The client and seed set the committed comparison covers."""
    if not DEPLOYED_REPORT.exists():
        return set()
    report = json.loads(DEPLOYED_REPORT.read_text(encoding="utf-8"))
    return {(row["client"], int(row["seed"])) for row in report["rows"]}


def collect(part, started, clients=None):
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.set_num_threads(4)
    boards_each, layouts_each, fitted_each = 20, 12, 8
    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, EVAL_SEED_BASE, "held-out real-match", boards_each))
    for name in SWAP_CLIENTS:
        client = clients_of(name)
        blocks.append((client, base.client_index(client), SWAP_SEED_BASE, "held-out layout", layouts_each))
    for name in FITTED_LAYOUTS:
        client = clients_of(name)
        blocks.append((client, base.client_index(client), FIT_SEED_BASE+5000, "fitted layout", fitted_each))
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            blocks.append((client, index, FIT_SEED_BASE, "fitted real-match", fitted_each))
    wanted = PART_GROUPS[part]
    blocks = [block for block in blocks if block[3] in wanted]
    if clients:
        names = {name.strip() for name in clients.split(",") if name.strip()}
        blocks = [block for block in blocks if block[0].name in names]

    rows, pixels_list = [], []
    for client, index, seed_base, group, boards in blocks:
        for slot in range(boards):
            seed = seed_base+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            pixels = prepared.pixels
            width = pixels.shape[2]
            side = 1 if client.hold_side == "right" else -1
            pixels_list.append(prepared.pixels)
            rows.append({"client": client.name, "group": group, "seed": seed, "cell": float(cell),
                         "frame_width": int(width),
                         "playfield": [float(value) for value in board],
                         "declared_hold": [float(value) for value in hold],
                         "declared_side": side, "declared_hold_side": client.hold_side,
                         "declared_queue_side": client.queue_side, "declared_queue_count": client.queue_count,
                         "world": "empty" if world.hold is None else world.hold,
                         "truth": {key: float(value) for key, value in
                                   geometry(board, cell, hold, width).items()}})
        print(f"  read {client.name}: {len(rows)} boards, {time.perf_counter()-started:.1f} s", flush=True)
    return rows, pixels_list


def measure(rows, pixels_list, constants, deployed, shapes):
    """Every predicted rectangle, its IoU, its offset and its naming answer, from the fitted constants only."""
    for row, pixels in zip(rows, pixels_list):
        board, cell = row["playfield"], row["cell"]
        hold = row["declared_hold"]
        width = row["frame_width"]
        tight, band, used = predict(board, cell, width, row["declared_side"], constants)
        truth = row["truth"]
        centre_x = (band[0]+band[2])/2
        edge = width if row["declared_side"] > 0 else 0.0
        row["prediction"] = {
            "rectangle": [float(value) for value in tight], "band": [float(value) for value in band],
            "used": used, "iou": float(union_iou(tight, hold)), "band_iou": float(union_iou(band, hold)),
            "dx_cells": float((centre_x-(hold[0]+hold[2])/2)/cell),
            "dy_cells": float(((tight[1]+tight[3])/2-(hold[1]+hold[3])/2)/cell),
            "localized": bool(union_iou(tight, hold) >= IOU_BAR)}
        guess, score = silhouette_guess(pixels, tight, shapes, (0, 0, 0, 0))
        band_guess, _ = silhouette_guess(pixels, band, shapes, (0, 0, 0, 0))
        row["prediction"]["guess"] = guess
        row["prediction"]["band_guess"] = band_guess
        row["prediction"]["named"] = bool(guess == row["world"])
        row["prediction"]["band_named"] = bool(band_guess == row["world"])
        row["prediction"]["deployed_naming"] = deployed.get(row["client"])
    return rows


def group_block(rows, group):
    members = [row for row in rows if row["group"] == group]
    if not members:
        return None
    return {"boards": len(members),
            "iou_median": float(np.median([row["prediction"]["iou"] for row in members])),
            "iou_share": float(np.mean([row["prediction"]["localized"] for row in members])),
            "band_iou_median": float(np.median([row["prediction"]["band_iou"] for row in members])),
            "median_abs_dx_cells": float(np.median([abs(row["prediction"]["dx_cells"]) for row in members])),
            "median_dy_cells": float(np.median([row["prediction"]["dy_cells"] for row in members])),
            "naming": float(np.mean([row["prediction"]["named"] for row in members])),
            "band_naming": float(np.mean([row["prediction"]["band_named"] for row in members])),
            "deployed_naming": (float(np.mean([row["prediction"]["deployed_naming"] for row in members]))
                                if all(row["prediction"]["deployed_naming"] is not None for row in members) else None)}


def analyse(rows, constants, fit_block, form, started, seeds=None):
    per_group = {group: group_block(rows, group) for group in
                 ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout")}
    per_client = {}
    for name in sorted({row["client"] for row in rows}):
        members = [row for row in rows if row["client"] == name]
        block = group_block([{**row, "group": name} for row in members], name)
        block["group"] = members[0]["group"]
        per_client[name] = block
    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled = float(np.mean([per_client[name]["naming"] for name in held_out])) if held_out else None
    pooled_deployed = float(np.mean([per_client[name]["deployed_naming"] for name in held_out])) if held_out else None
    def getc(name, key):
        return (per_client.get(name) or {}).get(key)

    never = [abs(row["prediction"]["dx_cells"]) for row in rows if row["group"] == "held-out layout"]
    never_offset = float(np.median(never)) if never else None
    fitted = per_group["fitted layout"]

    claims = {
        "the_mapping_localizes_the_panel": {
            "claim": "each bar client's predicted rectangle reaches IoU `0.5` with the true panel on `0.50` of boards",
            "bar": LOCALIZE_SHARE,
            "per_client": {name: getc(name, "iou_share") for name in BAR_CLIENTS},
            "median_iou": {name: getc(name, "iou_median") for name in BAR_CLIENTS}},
        "the_naming_reads_the_predicted_panel": {
            "claim": "naming the predicted rectangle recovers `0.50` of each bar client's declared hold piece",
            "bar": NAMING_BAR, "per_client": {name: getc(name, "naming") for name in BAR_CLIENTS}},
        "the_naming_beats_the_deployed_read": {
            "claim": "the predicted band names `0.455638` pooled over the held-out real-match clients, and no bar client "
                     "is below the deployed path on the same boards",
            "bar": POOLED_NAMING_BAR, "pooled": pooled, "pooled_deployed": pooled_deployed,
            "per_client": {name: [getc(name, "naming"), getc(name, "deployed_naming")] for name in BAR_CLIENTS}},
        "the_fitted_layouts_do_not_regress": {
            "claim": "the seven fitted layouts name `0.839` from the predicted rectangle",
            "bar": FITTED_NAMING_BAR, "measured": fitted["naming"]},
        "the_offset_shrinks_below_exp182": {
            "claim": "the never-fitted median absolute horizontal offset of the predicted centre is below `22.7` cells",
            "bar": OFFSET_MEDIAN_BAR, "measured": never_offset},
    }
    for name, claim in claims.items():
        if name == "the_naming_beats_the_deployed_read":
            paired = all((value[0] or 0.) >= (value[1] if value[1] is not None else 1.) 
                         for value in claim["per_client"].values())
            claim["verdict"] = "met" if (claim["pooled"] or 0.) >= claim["bar"] and paired else "refused"
        elif name == "the_offset_shrinks_below_exp182":
            claim["verdict"] = "met" if (claim["measured"] if claim["measured"] is not None else 99.) < claim["bar"] else "refused"
        elif "per_client" in claim:
            claim["verdict"] = "met" if all((value or 0.) >= claim["bar"] for value in claim["per_client"].values()) else "refused"
        else:
            claim["verdict"] = "met" if (claim["measured"] or 0.) >= claim["bar"] else "refused"

    localized_all = all((getc(name, "iou_share") or 0.) >= LOCALIZE_SHARE for name in BAR_CLIENTS)
    named_all = all((getc(name, "naming") or 0.) >= NAMING_BAR for name in BAR_CLIENTS)
    if all(claim["verdict"] == "met" for claim in claims.values()):
        verdict = "rectangle-generalizes"
    elif localized_all and (claims["the_fitted_layouts_do_not_regress"]["verdict"] == "met"):
        verdict = "rectangle-localizes-naming-binds"
    else:
        verdict = "rectangle-fails"
    family = ("the_panel_localization_family_is_exhausted"
              if not localized_all else "the_rectangle_localizes")
    gates = {
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_mapping_was_fitted_on_the_seven_fitted_layouts": bool(fit_block["boards"] == 56),
        "every_board_has_a_declared_hold_and_a_playfield": bool(all(row["declared_hold"] and row["playfield"]
                                                                    for row in rows)),
        "the_deployed_comparison_is_the_committed_report": bool(
            all((row["client"], int(row["seed"])) in (seeds or set()) for row in rows)),
        "population_is_the_declared_block": bool(len(per_client) == len(REAL_MATCH_CLIENTS_V4)
                                                 + len(FITTED_LAYOUTS) + len(SWAP_CLIENTS)),
    }
    report = {"experiment": "EXP-187", "git": git_state(),
              "form": {"constants": constants, "fit": fit_block,
                       "names": "pad: far edge to the frame edge in cells; width, height in cells; top band: 5th-95th "
                                "percentile of the panel top against the playfield top, in cells",
                       "localize_dx_cells": LOCALIZE_DX,
                       "deployed_report": str(DEPLOYED_REPORT),
                       "comparison": "per client on the same population and seeds; EXP-186's rows carry the aggregate "
                                     "accuracy, not the per-board answer"},
              "per_group": per_group, "per_client": per_client, "claims": claims,
              "gates": gates, "void": not all(gates.values()), "verdict": verdict, "family": family,
              "pooled_naming_held_out": pooled, "pooled_naming_deployed": pooled_deployed,
              "never_fitted_offset_median": never_offset,
              "rows": rows, "seconds": round(time.perf_counter()-started, 3)}
    print(json.dumps({"gates": gates, "verdict": verdict, "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "per_group": per_group, "per_client": per_client, "constants": constants,
                      "pooled": pooled, "pooled_deployed": pooled_deployed, "never_offset": never_offset,
                      "seconds": report["seconds"]}, indent=1))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", type=int, choices=(0, 1, 2, 3), default=None)
    parser.add_argument("--clients", type=str, default=None)
    parser.add_argument("--merge", type=Path, nargs="+", default=None)
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)
    shapes = patterns()

    if arguments.merge:
        rows, form, fit_block, constants = [], None, None, None
        for path in arguments.merge:
            part = json.loads(Path(path).read_text(encoding="utf-8"))
            if form is None:
                form, fit_block, constants = part["form"], part["form"]["fit"], part["form"]["constants"]
            rows.extend(part["rows"])
        rows.sort(key=lambda row: (row["group"], row["client"], row["seed"]))
        report = analyse(rows, constants, fit_block, form, started, deployed_seeds())
        report["merged_from"] = [str(path) for path in arguments.merge]
    else:
        part = 0 if arguments.part is None else arguments.part
        rows, pixels_list = collect(part, started, arguments.clients)
        constants, fit_block = fit(rows, lambda row: row["frame_width"])
        measure(rows, pixels_list, constants, deployed_naming(), shapes)
        report = analyse(rows, constants, fit_block, {"constants": constants, "fit": fit_block}, started,
                         deployed_seeds())
    path = arguments.report or (ROOT / "docs" / "exp187-panel-rectangle.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if report is None:
        path.write_text(json.dumps({"part": part, "form": {"constants": constants, "fit": fit_block},
                                    "rows": rows}, indent=1), encoding="utf-8", newline="\n")
    else:
        path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(f"  report written to {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
