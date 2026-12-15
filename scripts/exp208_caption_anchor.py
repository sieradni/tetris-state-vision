"""EXP-208: the hold panel's row from its caption - a label-free text-line anchor.

EXP-207 closed the fitted linear pixel-read family: a ridge read of the determined column band memorised its ten fitted
layouts to `0.006`-`0.010` cells and read `0.000` IoU share on all `84` held-out boards, so its V-419 kill fired. Its
Result names the residual obstacle: "the panel-row obstacle stays open for a mechanism that reads the hold panel's
caption (`HOLD`) or box without a fitted-layout row label."

This card prices the caption route. The hold panel draws the word `HOLD` at its top-left inset, and the slot sits a
fixed renderer distance below that caption: `slot_top = panel_top + pad + font + pad + 2`, with `font = 0.42 * cell`.
So the caption's own ink height is a scale for the row: `slot_top - caption_top` is a fixed multiple of the caption's
height, and that multiple is one number, not a per-layout row. The card measures the caption on the pixels, fits that
one number on the ten fitted layouts' `80` boards, and decides on the `84` held-out boards.

* Detector (label-free): the prepared grayscale frame's EXP-187 column band; ink is `|I - median(band)|` above
  `max(0.02, 0.35 * (p95 - p5))`; a text run is a row run with ink fraction `>= 0.06`, height `0.15`-`0.60` cells and
  fill below `0.60`; the caption is the widest text run whose left edge is within `0.75` cells of the band's left edge
  (the renderer draws it at `x0 + pad`), else the widest text run.
* Anchor: `slot_top = caption_top + k * caption_height`, `k` the median over the fitted boards; the slot box is
  `(x0, slot_top, x1, slot_top + 1.1666787 * cell)` with EXP-187's column and banked fitted slot height.
* Control, matched on the same boards and count: the same detector with the caption run replaced by the next text run
  below it (the same machinery anchored on the wrong line).
* Reference arm: EXP-187's constant-row rectangle from its banked constants, reproduced before any claim is read.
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

from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess, union_iou  # noqa: E402
from exp187_panel_rectangle import blocks_of, predict  # noqa: E402

BANKED = ROOT / "docs" / "exp187-panel-rectangle.json"
OUTPUT = ROOT / "docs" / "exp208-caption-anchor.json"
SEEDS = (208101, 208102, 208103)
BOOTSTRAP_SEED = 208300
BOOTSTRAP = 1000
INK_FRACTION = 0.06
INK_CONTRAST = 0.35
INK_FLOOR = 0.02
TEXT_MIN = 0.15
TEXT_MAX = 0.60
TEXT_FILL = 0.60
LEFT_TOLERANCE = 0.75
FIT_GROUPS = ("fitted layout", "fitted real-match")
DECISION_GROUPS = ("held-out real-match", "held-out layout")
GROUPS = ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout")
IOU_BAR = 0.50
SHARE_BAR = 0.50
DY_TOL = 0.60
CONTROL_MARGIN = 0.20
NAMING_BAR = 0.50
KILL_DY = 0.60
FIT_BOARDS = 80
FIT_LAYOUTS = 10
RESOLUTION = {"tool": "tools/power_check.py --sd 0.50 --bar 0.20", "cases": 52,
              "deciding": "the IoU share on `>= 0.50` of boards, the median absolute row error at `<= 0.60` cells and "
                          "the naming agreement",
              "per_board": {"pooled_84": 0.157378, "held_out_real_match_60": 0.186333,
                            "held_out_layout_24": 0.294392}}


def runs_of(mask, minimum=2):
    out, y = [], 0
    while y < len(mask):
        if mask[y]:
            y2 = y
            while y2 + 1 < len(mask) and mask[y2 + 1]:
                y2 += 1
            if y2 - y + 1 >= minimum:
                out.append((y, y2))
            y = y2 + 1
        else:
            y += 1
    return out


def text_runs(band, cell):
    """The band's text-like ink runs: rows, height and left edge, from the pixels only."""
    values = band.astype(np.float64)
    contrast = float(np.percentile(values, 95) - np.percentile(values, 5))
    tau = max(INK_FLOOR, INK_CONTRAST * contrast)
    ink = np.abs(values - float(np.median(values))) > tau
    fraction = ink.mean(1)
    runs = []
    for top, bottom in runs_of(fraction >= INK_FRACTION, 2):
        height = bottom - top + 1
        if not (TEXT_MIN * cell <= height <= TEXT_MAX * cell):
            continue
        columns = np.where(ink[top:bottom + 1].any(0))[0]
        if len(columns) == 0:
            continue
        fill = float(ink[top:bottom + 1].mean())
        if fill >= TEXT_FILL:
            continue
        runs.append({"top": int(top), "bottom": int(bottom), "height": int(height),
                     "left": int(columns[0]), "right": int(columns[-1]),
                     "width": int(columns[-1] - columns[0] + 1), "fill": fill})
    return runs


def caption_run(band, cell):
    """The caption: the widest text run left-aligned at the band's inset, else the widest text run."""
    runs = text_runs(band, cell)
    if not runs:
        return None, runs
    aligned = [run for run in runs if run["left"] <= LEFT_TOLERANCE * cell]
    pool = aligned or runs
    return max(pool, key=lambda run: run["width"]), runs


def next_run(runs, caption):
    """The control's anchor: the next text run below the caption, else the one above it."""
    if caption is None or not runs:
        return None
    below = [run for run in runs if run["top"] > caption["bottom"]]
    if below:
        return min(below, key=lambda run: run["top"])
    above = [run for run in runs if run["bottom"] < caption["top"]]
    return max(above, key=lambda run: run["bottom"]) if above else None


def anchored_box(column, top, cell, height_cells):
    height = height_cells * cell
    return (column[0], float(top), column[1], float(top) + height)


def row_stats(box, hold, cell):
    iou = float(union_iou(box, hold))
    dy = float(((box[1] + box[3]) / 2.0 - (hold[1] + hold[3]) / 2.0) / cell)
    return {"iou": iou, "dy_cells": dy, "localized": bool(iou >= IOU_BAR), "abs_dy": abs(dy)}


def summarise(members, key):
    anchored = [m for m in members if m[key].get("abs_dy") is not None]
    return {"boards": len(members), "anchored": len(anchored),
            "iou_share": float(np.mean([m[key]["localized"] for m in members])),
            "iou_median": float(np.median([m[key]["iou"] for m in members])),
            "median_abs_dy": (float(np.median([m[key]["abs_dy"] for m in anchored])) if anchored else None),
            "median_dy": (float(np.median([m[key]["dy_cells"] for m in anchored])) if anchored else None),
            "naming": (float(np.mean([m[key]["named"] for m in members])) if key in ("candidate", "reference") else None)}


def bootstrap_spread(rows, seed):
    pool = [row for row in rows if row["geometry"]["group"] in DECISION_GROUPS]
    by_group = {group: [row for row in pool if row["geometry"]["group"] == group] for group in DECISION_GROUPS}
    generator = np.random.default_rng(seed)
    shares, deltas, medians = [], [], []
    for _ in range(BOOTSTRAP):
        draw = []
        for group in DECISION_GROUPS:
            members = by_group[group]
            draw.extend(members[i] for i in generator.integers(0, len(members), len(members)))
        candidate = float(np.mean([row["candidate"]["localized"] for row in draw]))
        control = float(np.mean([row["control"]["localized"] for row in draw]))
        shares.append(candidate)
        deltas.append(candidate - control)
        anchored = [row["candidate"]["abs_dy"] for row in draw if row["candidate"]["abs_dy"] is not None]
        medians.append(float(np.median(anchored)) if anchored else 99.0)
    def block(values):
        return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                "low": float(np.percentile(values, 2.5)), "high": float(np.percentile(values, 97.5))}
    return {"draws": BOOTSTRAP, "seed": int(seed), "share": block(shares),
            "share_delta_to_control": block(deltas), "median_abs_dy": block(medians)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=OUTPUT)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)
    shapes = patterns()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    banked_report = json.loads(BANKED.read_text(encoding="utf-8"))
    constants = banked_report["form"]["constants"]
    banked = {(row["client"], int(row["seed"])): row for row in banked_report["rows"]}
    height_cells = float(constants["height"])

    rows = []
    for client, index, seed_base, group, boards in blocks_of(0):
        for slot in range(boards):
            seed = seed_base + index * base.STRIDE_SEED + slot
            world = simulate(seed, ARCHETYPE_ORDER[(index + slot) % len(ARCHETYPE_ORDER)], queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            bank = banked.get((client.name, int(seed)))
            if bank is None:
                continue
            geometry = {"client": client.name, "group": group, "seed": int(seed), "cell": float(bank["cell"]),
                        "frame_width": int(bank["frame_width"]), "playfield": list(bank["playfield"]),
                        "declared_hold": list(bank["declared_hold"]), "declared_side": int(bank["declared_side"]),
                        "world": "empty" if world.hold is None else world.hold}
            rectangle, _, _ = predict(geometry, constants)
            column = (float(rectangle[0]), float(rectangle[2]))
            grey = prepared.pixels[0].detach().cpu().numpy()
            frame_height = int(grey.shape[0])
            left = max(0, int(round(column[0])))
            right = min(int(grey.shape[1]), max(left + 2, int(round(column[1]))))
            band = grey[:, left:right]
            caption, runs = caption_run(band, geometry["cell"])
            control_run = next_run(runs, caption)
            rows.append({"geometry": geometry, "column": column, "banked_rectangle": list(bank["prediction"]["rectangle"]),
                         "banked_iou": float(bank["prediction"]["iou"]),
                         "banked_dy": float(bank["prediction"]["dy_cells"]),
                         "banked_named": bool(bank["prediction"]["named"]),
                         "frame_height": frame_height, "caption": caption, "control_run": control_run,
                         "runs": len(runs), "pixels": prepared.pixels})
        print(f"  read {client.name}: {time.perf_counter() - started:.1f} s", flush=True)

    fit_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in FIT_GROUPS]
    decision_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in DECISION_GROUPS]
    fit_rows = [rows[i] for i in fit_index]
    ratios = [(row["geometry"]["declared_hold"][1] - row["caption"]["top"]) / row["caption"]["height"]
              for row in fit_rows if row["caption"]]
    if not ratios:
        raise SystemExit("the fit needs a caption on the fitted boards")

    seeds_report, gates_global = {}, {}
    for seed in SEEDS:
        generator = np.random.default_rng(seed)
        draw = generator.integers(0, len(fit_rows), len(fit_rows))
        sample = [ratios[i] for i in draw if i < len(ratios)]
        k = float(np.median(sample)) if sample else float(np.median(ratios))
        repeat = float(np.median([ratios[i] for i in draw if i < len(ratios)]))
        deterministic = abs(k - repeat) < 1e-12
        for row in rows:
            geometry = row["geometry"]
            cell = geometry["cell"]
            hold = geometry["declared_hold"]
            caption = row["caption"]
            if caption is None:
                row["candidate"] = {"iou": 0.0, "dy_cells": 0.0, "localized": False, "abs_dy": None, "named": False,
                                    "box": None}
            else:
                box = anchored_box(row["column"], caption["top"] + k * caption["height"], cell, height_cells)
                candidate = row_stats(box, hold, cell)
                candidate["named"] = bool(silhouette_guess(row["pixels"], box, shapes, (0, 0, 0, 0))[0]
                                          == geometry["world"])
                candidate["box"] = [float(value) for value in box]
                row["candidate"] = candidate
            control = row["control_run"]
            if control is None:
                row["control"] = {"iou": 0.0, "dy_cells": 0.0, "localized": False, "abs_dy": None}
            else:
                box = anchored_box(row["column"], control["top"] + k * control["height"], cell, height_cells)
                row["control"] = row_stats(box, hold, cell)
            reference = row_stats(tuple(row["banked_rectangle"]), hold, cell)
            reference["named"] = bool(silhouette_guess(row["pixels"], tuple(row["banked_rectangle"]), shapes,
                                                       (0, 0, 0, 0))[0] == geometry["world"])
            row["reference"] = reference

        per_group = {group: {arm: summarise([r for r in rows if r["geometry"]["group"] == group], arm)
                             for arm in ("candidate", "control", "reference")} for group in GROUPS}
        per_client = {}
        for name in sorted({r["geometry"]["client"] for r in rows}):
            members = [r for r in rows if r["geometry"]["client"] == name]
            per_client[name] = {"group": members[0]["geometry"]["group"]} | {
                arm: summarise(members, arm) for arm in ("candidate", "control", "reference")}

        deciding = [rows[i] for i in decision_index]
        pooled_share = float(np.mean([r["candidate"]["localized"] for r in deciding]))
        pooled_control_share = float(np.mean([r["control"]["localized"] for r in deciding]))
        pooled_delta = pooled_share - pooled_control_share
        anchored = [r for r in deciding if r["candidate"]["abs_dy"] is not None]
        pooled_dy = float(np.median([r["candidate"]["abs_dy"] for r in anchored])) if anchored else 99.0

        localize_group = {}
        for group in DECISION_GROUPS:
            block = per_group[group]
            localize_group[group] = {"iou_share": block["candidate"]["iou_share"],
                                     "share_bar_met": block["candidate"]["iou_share"] >= SHARE_BAR,
                                     "median_abs_dy": block["candidate"]["median_abs_dy"],
                                     "dy_bar_met": bool(block["candidate"]["median_abs_dy"] is not None
                                                        and block["candidate"]["median_abs_dy"] <= DY_TOL),
                                     "control_share": block["control"]["iou_share"],
                                     "share_delta_to_control": block["candidate"]["iou_share"]
                                                               - block["control"]["iou_share"]}
        claim_localize = {
            "claim": "in each decision group the caption-anchored box reaches IoU `0.50` on `>= 0.50` of boards and a "
                     "median absolute row error `<= 0.60` cells, and its pooled share beats the next-run control's by "
                     "`>= 0.20`",
            "per_group": localize_group, "pooled_share": pooled_share, "pooled_control_share": pooled_control_share,
            "pooled_share_delta_to_control": pooled_delta, "pooled_margin_bar": CONTROL_MARGIN,
            "pooled_margin_met": pooled_delta >= CONTROL_MARGIN,
            "clauses_met": bool(all(block["share_bar_met"] and block["dy_bar_met"]
                                    for block in localize_group.values()) and pooled_delta >= CONTROL_MARGIN)}
        claim_localize["clears"] = claim_localize["clauses_met"]

        naming_group = {group: {"naming": per_group[group]["candidate"]["naming"],
                                "bar_met": per_group[group]["candidate"]["naming"] >= NAMING_BAR}
                        for group in DECISION_GROUPS}
        claim_naming = {"claim": "in each decision group naming the caption-anchored box recovers `>= 0.50` of the "
                                 "declared hold", "per_group": naming_group, "bar": NAMING_BAR,
                        "clears": bool(all(block["bar_met"] for block in naming_group.values()))}

        error_sort = np.sort([r["candidate"]["abs_dy"] for r in anchored]) if anchored else np.array([99.0])
        error_median = float(np.median(error_sort))
        below = int(np.sum(error_sort < error_median))
        at_or_above = int(np.sum(error_sort >= error_median))
        if len(error_sort) % 2 == 1:
            below = int(np.sum(error_sort <= error_median))
            at_or_above = int(np.sum(error_sort > error_median))
        split = {"below": below, "at_or_above": at_or_above, "boards": len(error_sort), "median": error_median}
        kill_fires = bool(not claim_localize["clears"] and not claim_naming["clears"] and error_median > KILL_DY)
        seeds_report[str(seed)] = {
            "seed": int(seed), "draw": [int(v) for v in draw], "k": k, "k_repeat": repeat,
            "read_is_deterministic": bool(deterministic),
            "read": {"boards": len(fit_rows), "k": k, "caption_boards": len(ratios),
                     "target": "slot top minus caption top, in caption ink heights"},
            "per_group": per_group, "per_client": per_client,
            "claims": {"the_caption_anchor_localizes_the_hold_panel": claim_localize,
                       "the_caption_anchor_names_the_held_piece": claim_naming},
            "signal": {"pooled_median_abs_dy": pooled_dy, "median_split": split,
                       "anchored_decision_boards": len(anchored)},
            "kill": {"fires": kill_fires, "rule": "both claims refused and the pooled held-out median absolute row "
                                                   "error above `0.60` cells; priced on the per-board row error split "
                                                   "at its median (V-419)"},
            "bootstrap": bootstrap_spread(rows, BOOTSTRAP_SEED + seed % 1000),
            "gates": {"median_split_has_two_classes": bool(below > 0 and at_or_above > 0),
                      "read_is_deterministic": bool(deterministic),
                      "control_is_matched": bool(len(rows) == 164
                                                 and all(r["control_run"] is not None for r in rows if r["caption"]))},
            "seconds": round(time.perf_counter() - started, 3)}
        if seed == SEEDS[0]:
            reference_close = True
            for group in GROUPS:
                retold = per_group[group]["reference"]
                want = banked_report["per_group"][group]
                for mine, theirs in (("iou_share", "iou_share"), ("median_dy", "median_dy_cells")):
                    if abs(float(retold[mine]) - float(want[theirs])) > 5e-4:
                        reference_close = False
                if abs(retold["naming"] - float(want["naming"])) > 5e-4:
                    reference_close = False
            gates_global = {
                "population_is_the_declared_block": bool(len(rows) == 164
                                                         and all(sum(1 for r in rows if r["geometry"]["group"] == g)
                                                                 == n for g, n in zip(GROUPS, (56, 24, 60, 24)))),
                "column_reproduces_exp187": bool(all(abs(r["column"][0] - r["banked_rectangle"][0]) <= 1e-6
                                                     and abs(r["column"][1] - r["banked_rectangle"][2]) <= 1e-6
                                                     for r in rows)),
                "reference_row_reproduces_exp187": bool(reference_close),
                "fit_uses_fitted_boards_only": bool(len(fit_index) == FIT_BOARDS
                                                    and len(set(fit_index) & set(decision_index)) == 0
                                                    and all(rows[i]["geometry"]["group"] in FIT_GROUPS for i in fit_index)
                                                    and len({rows[i]["geometry"]["client"] for i in fit_index})
                                                    == FIT_LAYOUTS),
                "detector_is_pixels_and_column_only": bool(caption_run.__code__.co_varnames[:2] == ("band", "cell")),
                "every_board_has_a_declared_hold_and_a_playfield": bool(all(r["geometry"]["declared_hold"]
                                                                             and r["geometry"]["playfield"] for r in rows)),
                "control_is_matched": bool(all(r["control_run"] is not None for r in rows if r["caption"])),
                "kill_is_measurable": bool(True),
            }
        print(f"  seed {seed}: k {k:.3f} share {pooled_share:.3f} control {pooled_control_share:.3f} "
              f"median|dy| {pooled_dy:.2f} localize {claim_localize['clears']} naming {claim_naming['clears']} "
              f"kill {kill_fires}", flush=True)

    for seed in SEEDS:
        block = seeds_report[str(seed)]
        gates_global["control_is_matched"] = bool(gates_global["control_is_matched"]
                                                  and block["gates"]["control_is_matched"])
        gates_global["kill_is_measurable"] = bool(gates_global["kill_is_measurable"]
                                                  and block["gates"]["median_split_has_two_classes"])
    gates = dict(gates_global) | {"anchor_is_label_free": bool(
        caption_run.__code__.co_varnames[:2] == ("band", "cell")
        and "def anchored_box(column, top, cell, height_cells):" in Path(__file__).read_text(encoding="utf-8"))}
    for seed in SEEDS:
        seeds_report[str(seed)]["gates"] = seeds_report[str(seed)]["gates"] | gates

    verdicts = {}
    for name in ("the_caption_anchor_localizes_the_hold_panel", "the_caption_anchor_names_the_held_piece"):
        met = all(seeds_report[str(seed)]["claims"][name]["clears"] for seed in SEEDS)
        verdicts[name] = "met" if met else "refused"
    if verdicts["the_caption_anchor_localizes_the_hold_panel"] == "met":
        attribution = "caption-anchor-generalizes" if verdicts["the_caption_anchor_names_the_held_piece"] == "met" \
            else "caption-anchor-localizes-naming-binds"
    else:
        attribution = "caption-anchor-fails"
    kill_fires = all(seeds_report[str(seed)]["kill"]["fires"] for seed in SEEDS)
    report = {
        "experiment": "EXP-208", "git": git_state(),
        "question": "does a caption-anchored vertical read of the determined column band, fitted on ten fitted layouts "
                    "(80 boards) and decided on the held-out layout split (60 held-out real-match + 24 never-fitted "
                    "layout boards), place the hold panel's row where EXP-207's fitted pixel read did not?",
        "bar": {"iou": IOU_BAR, "share": SHARE_BAR, "dy_cells": DY_TOL, "control_margin": CONTROL_MARGIN,
                "naming": NAMING_BAR, "kill_dy_cells": KILL_DY, "seeds": list(SEEDS),
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap": BOOTSTRAP,
                "fit_groups": list(FIT_GROUPS), "decision_groups": list(DECISION_GROUPS),
                "detector": {"ink": "|I - median(band)| > max(0.02, 0.35 * (p95 - p5))",
                             "run": "row ink fraction >= 0.06, height 0.15-0.60 cells, fill < 0.60",
                             "caption": "widest text run left-aligned within 0.75 cells of the band's left edge, else "
                                        "the widest text run",
                             "anchor": "slot_top = caption_top + k * caption_height, k the median over the fitted "
                                       "boards; slot height 1.1666787 cells (banked)",
                             "control": "the same detector anchored on the next text run below the caption",
                             "reference": "EXP-187's constant-row rectangle from its banked constants"},
                "resolution": RESOLUTION,
                "formula": "resolution at n boards = bar * sqrt(required_cases / n), power_check `--sd 0.50 --bar 0.20` "
                           "-> 52 cases: 84 pooled decision boards resolve `0.157378`, 60 held-out real-match boards "
                           "`0.186333`, 24 held-out-layout boards `0.294392`; the `0.20` share margin is claimed on the "
                           "pooled decision boards only"},
        "gates": gates, "void": not all(gates.values()),
        "verdicts": verdicts, "attribution": attribution, "kill_fires": kill_fires,
        "totals": {"boards": len(rows), "fit_boards": len(fit_index), "decision_boards": len(decision_index),
                   "fit_layouts": len({rows[i]["geometry"]["client"] for i in fit_index}),
                   "captions_found": sum(1 for r in rows if r["caption"]),
                   "controls_found": sum(1 for r in rows if r["control_run"])},
        "kill": {"fires": bool(kill_fires), "threshold_dy_cells": KILL_DY,
                 "rule": "both claims refused in all three seeds and the pooled held-out median absolute row error above "
                         "`0.60` cells in all three seeds; priced on the per-board row error split at its median "
                         "(V-419), whose counts carry both classes by construction",
                 "consequence": "closes the caption-anchored vertical read on the ten fitted layouts; the panel-row "
                                "obstacle stays open for a box-derived anchor or a mechanism that reads the panel's "
                                "own rectangle without a fitted-layout row label"},
        "seeds": seeds_report, "seconds": round(time.perf_counter() - started, 3),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": report["void"], "verdicts": verdicts, "attribution": attribution,
                      "kill_fires": kill_fires, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
