"""EXP-187: predict the hold panel's rectangle from the playfield, the lattice and the declared panel offsets.

EXP-186 closed the candidate-crop search family: with the panel inside the pool (`0.658` and `0.819` best IoU on the two
never-fitted layouts) the unchanged score still ranked the true slot at `504.5` and `2392`, so hold share stayed `0.000`.
The reframe is that the slot **rectangle is determined, not searched**: the hold panel sits a near-constant distance from
the frame edge on its declared side, so the playfield's own rectangle, the cell pitch and the declared panel side and
offsets fix it.

This instrument estimates that mapping on the **seven fitted layouts only** and applies it unchanged:

* `pad` - the hold panel's far edge to the frame edge on its declared side, in cells (median over the fitted boards,
  pooled per declared side when that side has at least eight fitted boards);
* `width`, `height` - the panel's width and height in cells (medians, same pooling);
* `top` - the panel's top against the playfield's top, in cells (median).

The predicted rectangle is the band from the frame edge inward by `pad` and `width`, and from the playfield's top by
`top` and `height`. The existing naming read (`silhouette_guess`, unchanged) names the piece in it. Nothing else is
touched - no candidate grid, threshold, crop, head, refinement, suppression or label.

Boards are streamed one at a time: the fit is one pass over the fitted-layout blocks, the measurement a second pass over
the whole population, and no board's pixels outlive its row (V-396).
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
SHARE_BAR = 0.50
FITTED_NAMING_BAR = 0.839
NAMING_BAR = 0.50
POOLED_NAMING_BAR = 0.455638
OFFSET_MEDIAN_BAR = 22.7
SIDE_MINIMUM = 8
DEPLOYED_REPORT = ROOT / "docs" / "exp186-panel-window.json"
PART_GROUPS = {0: ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout"),
               1: ("fitted layout", "fitted real-match"),
               2: ("held-out real-match",),
               3: ("held-out layout",)}


def clients_of(name):
    return CLIENTS_BY_NAME_V4.get(name) or CLIENTS_BY_NAME_V4B[name]


def blocks_of(part, clients=None):
    """The declared population's blocks: client, index, seed base, group, board count."""
    blocks = []
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            blocks.append((client, index, EVAL_SEED_BASE, "held-out real-match", 20))
    for name in SWAP_CLIENTS:
        client = clients_of(name)
        blocks.append((client, base.client_index(client), SWAP_SEED_BASE, "held-out layout", 12))
    for name in FITTED_LAYOUTS:
        client = clients_of(name)
        blocks.append((client, base.client_index(client), FIT_SEED_BASE+5000, "fitted layout", 8))
    for index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            blocks.append((client, index, FIT_SEED_BASE, "fitted real-match", 8))
    wanted = PART_GROUPS[part]
    blocks = [block for block in blocks if block[3] in wanted]
    if clients:
        names = {name.strip() for name in clients.split(",") if name.strip()}
        blocks = [block for block in blocks if block[0].name in names]
    return blocks


def stream(blocks, read_parser, started, tag):
    """Yield one board at a time: its row and its prepared pixels. Nothing is retained across boards."""
    for client, index, seed_base, group, boards in blocks:
        for slot in range(boards):
            seed = seed_base+index*STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            row = {"client": client.name, "group": group, "seed": int(seed), "cell": float(cell),
                   "frame_width": int(prepared.pixels.shape[2]),
                   "playfield": [float(value) for value in board],
                   "declared_hold": [float(value) for value in hold],
                   "declared_side": 1 if client.hold_side == "right" else -1,
                   "declared_hold_side": client.hold_side, "declared_queue_side": client.queue_side,
                   "declared_queue_count": client.queue_count,
                   "world": "empty" if world.hold is None else world.hold}
            yield row, prepared.pixels
        print(f"  {tag} {client.name}: {time.perf_counter()-started:.1f} s", flush=True)


def geometry(row):
    """The truth's geometry against the playfield and the frame, in cells."""
    left, top, right, bottom = row["playfield"]
    hold, cell, side = row["declared_hold"], row["cell"], row["declared_side"]
    edge = row["frame_width"] if side > 0 else 0.0
    return {"pad": (edge-hold[2])/cell if side > 0 else hold[0]/cell, "width": (hold[2]-hold[0])/cell,
            "top": (hold[1]-top)/cell, "height": (hold[3]-hold[1])/cell}


def fit(rows):
    """The mapping's constants, from the seven fitted layouts' boards only."""
    entries = [geometry(row) for row in rows if row["group"] == "fitted layout"]
    if not entries:
        raise SystemExit("the fit needs the fitted-layout rows")
    pooled = {key: float(np.median([entry[key] for entry in entries])) for key in ("pad", "width", "top", "height")}
    pooled["top_low"] = float(np.percentile([entry["top"] for entry in entries], 5))
    pooled["top_high"] = float(np.percentile([entry["top"] for entry in entries], 95))
    by_side = {}
    for side in (-1, 1):
        members = [entry for group_row in rows if group_row["group"] == "fitted layout"
                   and group_row["declared_side"] == side for entry in [geometry(group_row)]]
        by_side[str(side)] = {"boards": len(members),
                              "pad": float(np.median([entry["pad"] for entry in members])) if members else None,
                              "width": float(np.median([entry["width"] for entry in members])) if members else None}
    constants = dict(pooled)
    for side in (-1, 1):
        if by_side[str(side)]["boards"] >= SIDE_MINIMUM:
            constants["pad_side_%d" % side] = by_side[str(side)]["pad"]
            constants["width_side_%d" % side] = by_side[str(side)]["width"]
    block = {"pooled": pooled, "by_side": by_side, "boards": len(entries),
             "rule": "median per constant; per side when that side has at least %d fitted boards" % SIDE_MINIMUM}
    return constants, block


def predict(row, constants):
    """The predicted rectangle, from the playfield, the pitch, the frame edge and the fitted constants."""
    left, top, right, bottom = row["playfield"]
    cell, side = row["cell"], row["declared_side"]
    pad = constants.get("pad_side_%d" % side, constants["pad"])
    panel = constants.get("width_side_%d" % side, constants["width"])
    edge = row["frame_width"] if side > 0 else 0.0
    far = edge-side*pad*cell
    near = far-side*panel*cell
    x0, x1 = min(near, far), max(near, far)
    rectangle = (x0, top+constants["top"]*cell, x1, top+(constants["top"]+constants["height"])*cell)
    band = (x0, top+constants["top_low"]*cell, x1, top+constants["top_high"]*cell)
    return rectangle, band, {"pad": pad, "width": panel, "top": constants["top"], "height": constants["height"],
                            "top_band": [constants["top_low"], constants["top_high"]]}


def measure(row, pixels, constants, deployed, shapes):
    """The prediction, its IoU, its offset and its naming answer, from the fitted constants only."""
    hold = row["declared_hold"]
    cell = row["cell"]
    rectangle, band, used = predict(row, constants)
    centre_x = (rectangle[0]+rectangle[2])/2
    guess, _ = silhouette_guess(pixels, rectangle, shapes, (0, 0, 0, 0))
    band_guess, _ = silhouette_guess(pixels, band, shapes, (0, 0, 0, 0))
    overlap = float(union_iou(rectangle, hold))
    row["prediction"] = {
        "rectangle": [float(value) for value in rectangle], "band": [float(value) for value in band], "used": used,
        "iou": overlap, "band_iou": float(union_iou(band, hold)),
        "dx_cells": float((centre_x-(hold[0]+hold[2])/2)/cell),
        "dy_cells": float(((rectangle[1]+rectangle[3])/2-(hold[1]+hold[3])/2)/cell),
        "localized": bool(overlap >= IOU_BAR),
        "guess": guess, "named": bool(guess == row["world"]),
        "band_guess": band_guess, "band_named": bool(band_guess == row["world"]),
        "deployed_naming": deployed.get(row["client"])}
    return row


def deployed_naming():
    """The deployed path's per-client naming accuracy, from the committed EXP-186 report on the same seeds."""
    if not DEPLOYED_REPORT.exists():
        return {}
    report = json.loads(DEPLOYED_REPORT.read_text(encoding="utf-8"))
    return {name: float(block["accuracy"]) for name, block in report["per_client"].items()}


def deployed_seeds():
    if not DEPLOYED_REPORT.exists():
        return set()
    report = json.loads(DEPLOYED_REPORT.read_text(encoding="utf-8"))
    return {(row["client"], int(row["seed"])) for row in report["rows"]}


def block_summary(members):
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


def analyse(rows, constants, fit_block, started, seeds):
    per_client = {}
    for name in sorted({row["client"] for row in rows}):
        members = [row for row in rows if row["client"] == name]
        per_client[name] = block_summary(members) | {"group": members[0]["group"]}
    per_group = {}
    for group in ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout"):
        members = [row for row in rows if row["group"] == group]
        if members:
            per_group[group] = block_summary(members)

    def getc(name, key):
        return (per_client.get(name) or {}).get(key)

    held_out = [name for name in per_client if per_client[name]["group"] == "held-out real-match"]
    pooled = float(np.mean([per_client[name]["naming"] for name in held_out])) if held_out else None
    pooled_deployed = float(np.mean([per_client[name]["deployed_naming"] for name in held_out])) if held_out else None
    never = [abs(row["prediction"]["dx_cells"]) for row in rows if row["group"] == "held-out layout"]
    never_offset = float(np.median(never)) if never else None
    fitted = per_group.get("fitted layout", {})

    claims = {
        "the_mapping_localizes_the_panel": {
            "claim": "each bar client's predicted rectangle reaches IoU `0.5` with the true panel on `0.50` of boards",
            "bar": SHARE_BAR, "per_client": {name: getc(name, "iou_share") for name in BAR_CLIENTS},
            "median_iou": {name: getc(name, "iou_median") for name in BAR_CLIENTS}},
        "the_naming_reads_the_predicted_rectangle": {
            "claim": "naming the predicted rectangle recovers `0.50` of each bar client's declared hold piece",
            "bar": NAMING_BAR, "per_client": {name: getc(name, "naming") for name in BAR_CLIENTS}},
        "the_naming_beats_the_deployed_read": {
            "claim": "pooled naming over the held-out real-match clients is `0.455638` and no bar client is below the "
                     "deployed path on the same boards",
            "bar": POOLED_NAMING_BAR, "pooled": pooled, "pooled_deployed": pooled_deployed,
            "per_client": {name: [getc(name, "naming"), getc(name, "deployed_naming")] for name in BAR_CLIENTS}},
        "the_fitted_layouts_do_not_regress": {
            "claim": "the seven fitted layouts name `0.839` from the predicted rectangle",
            "bar": FITTED_NAMING_BAR, "measured": fitted.get("naming")},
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
            claim["verdict"] = ("met" if (claim["measured"] if claim["measured"] is not None else 99.) < claim["bar"]
                                else "refused")
        elif "per_client" in claim:
            claim["verdict"] = ("met" if all((value or 0.) >= claim["bar"] for value in claim["per_client"].values())
                                else "refused")
        else:
            claim["verdict"] = "met" if (claim["measured"] or 0.) >= claim["bar"] else "refused"

    localized_all = all((getc(name, "iou_share") or 0.) >= SHARE_BAR for name in BAR_CLIENTS)
    if all(claim["verdict"] == "met" for claim in claims.values()):
        verdict = "rectangle-generalizes"
    elif localized_all and claims["the_fitted_layouts_do_not_regress"]["verdict"] == "met":
        verdict = "rectangle-localizes-naming-binds"
    else:
        verdict = "rectangle-fails"
    never_zero = [name for name in ("minimal_light_v4", "custom_tile_v4") if (getc(name, "iou_share") or 0.) == 0.]
    dead = [name for name in BAR_CLIENTS
            if (getc(name, "iou_share") or 0.) == 0. and (getc(name, "naming") or 0.) == 0.]
    family = ("the_panel_localization_family_is_exhausted" if never_zero else
              "the_mapping_localizes" if all((getc(name, "iou_share") or 0.) >= SHARE_BAR for name in BAR_CLIENTS)
              else "no_kill")
    gates = {
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_mapping_was_fitted_on_the_seven_fitted_layouts": bool(fit_block["boards"] == 56),
        "every_board_has_a_declared_hold_and_a_playfield": bool(all(row["declared_hold"] and row["playfield"]
                                                                    for row in rows)),
        "the_deployed_comparison_is_the_committed_report": bool(
            all((row["client"], int(row["seed"])) in seeds for row in rows)),
        "population_is_the_declared_block": bool(len(per_client) == len(REAL_MATCH_CLIENTS_V4)
                                                 + len(FITTED_LAYOUTS) + len(SWAP_CLIENTS)),
    }
    report = {"experiment": "EXP-187", "git": git_state(),
              "form": {"constants": constants, "fit": fit_block,
                       "names": "pad: panel's far edge to the frame edge, cells; width, height, top: panel against the "
                                "playfield top, cells; top band: fitted 5th-95th percentile, cells",
                       "deployed_report": str(DEPLOYED_REPORT),
                       "comparison": "per client on the same population and seeds; EXP-186's rows carry the aggregate "
                                     "accuracy, not the per-board answer"},
              "per_group": per_group, "per_client": per_client, "claims": claims,
              "gates": gates, "void": not all(gates.values()), "verdict": verdict, "family": family,
              "pooled_naming_held_out": pooled, "pooled_naming_deployed": pooled_deployed,
              "never_fitted_offset_median": never_offset, "kill": {"dead_groups": dead, "never_zero": never_zero,
                                                                 "rule": "dead when IoU share and naming are both "
                                                                         "0.000; the family is exhausted when either "
                                                                         "never-fitted layout's IoU share is 0.000"},
              "rows": rows,
              "seconds": round(time.perf_counter()-started, 3)}
    print(json.dumps({"gates": gates, "void": report["void"], "verdict": verdict, "family": family,
                      "claims": {name: claim["verdict"] for name, claim in claims.items()},
                      "per_group": per_group, "per_client": per_client, "constants": constants,
                      "pooled": pooled, "pooled_deployed": pooled_deployed, "never_offset": never_offset,
                      "seconds": report["seconds"]}, indent=1))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", type=int, choices=(0, 1, 2, 3), default=None)
    parser.add_argument("--clients", type=str, default=None)
    parser.add_argument("--constants", type=Path, default=None,
                        help="a part report whose fitted constants this block reuses, so the fit is measured once")
    parser.add_argument("--merge", type=Path, nargs="+", default=None)
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)
    shapes = patterns()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    part = 0 if arguments.part is None else arguments.part

    if arguments.merge:
        rows, form = [], None
        for path in arguments.merge:
            chunk = json.loads(Path(path).read_text(encoding="utf-8"))
            if form is None:
                form = chunk["form"]
            rows.extend(chunk["rows"])
        rows.sort(key=lambda row: (row["group"], row["client"], row["seed"]))
        report = analyse(rows, form["constants"], form["fit"], started, deployed_seeds())
        report["merged_from"] = [str(path) for path in arguments.merge]
    else:
        if arguments.constants:
            form = json.loads(Path(arguments.constants).read_text(encoding="utf-8"))["form"]
            constants, fit_block = form["constants"], form["fit"]
        else:
            fitted_rows = []
            for row, _ in stream(blocks_of(1), read_parser, started, "fit"):
                row["truth"] = geometry(row)
                fitted_rows.append(row)
            constants, fit_block = fit(fitted_rows)
        print(f"  fitted constants from {fit_block['boards']} boards: {json.dumps(constants)}", flush=True)
        deployed = deployed_naming()
        rows = []
        for row, pixels in stream(blocks_of(part, arguments.clients), read_parser, started, "read"):
            measure(row, pixels, constants, deployed, shapes)
            rows.append(row)
        rows.sort(key=lambda row: (row["group"], row["client"], row["seed"]))
        report = analyse(rows, constants, fit_block, started, deployed_seeds())
    path = arguments.report or (ROOT / "docs" / "exp187-panel-rectangle.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(f"  report written to {path}: {len(rows)} boards", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
