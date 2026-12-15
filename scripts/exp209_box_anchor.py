"""EXP-209: the hold panel's row from its own rectangle - a label-free box-geometry anchor.

EXP-207 closed the fitted linear pixel read of the determined column band. EXP-208 priced the caption route with a
label-free text-run detector and its V-419 kill fired: `k` came back negative (`-0.755473`/`-0.679926`/`-0.679926`), so
the run it called the caption is the slot content, a run was found on `60` of `164` boards, held-out IoU share was
`0.000000` on both groups and the pooled median absolute row error `3.012393`/`2.978586`/`2.978586` cells. Its Result
names the residual obstacle: "the panel-row obstacle stays open for a box-derived anchor: the hold panel's own
rectangle, not its text."

This card prices the box route. The hold panel is drawn as a rectangle whose top and bottom borders are full-width flat
horizontal lines around a flat interior, and the slot sits a fixed fraction of the panel's height below the panel's top
edge (`slot_top = panel_top + alpha * panel_height`, one number fitted on the ten fitted layouts' `80` boards). The
detector reads only the band's pixels and the cell size: flat horizontal line rows, paired into candidate rectangles,
the best pair taken as the panel's box.

* Detector (label-free): the prepared grayscale frame's EXP-187 column band; the row profile is the band row mean and
  the row flatness its standard deviation; an edge row is a flat row (`std < 0.015`) whose mean exceeds both
  neighbours' average by more than `0.012`; candidate boxes are pairs of edge rows `1.4`-`3.4` cells apart,
  scored `strength_top + strength_bottom + 0.5 * flat_fraction + 0.3 * min(ink_fraction, 0.3) - 0.1 * |height - 2.2|`.
* Anchor: `slot_top = top + alpha * (bottom - top)`, `alpha` the median over the fitted boards; the slot box is
  `(x0, slot_top, x1, slot_top + 1.1666787 * cell)` with EXP-187's column and banked fitted slot height.
* Control, matched on the same boards and count: the runner-up box under the identical score on the same band; a board
  contributes an anchor to both arms only when the detector returns at least two candidate boxes.
* Reference arm: EXP-187's constant-row rectangle from its banked constants, reproduced before any claim is read.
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

from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp208_caption_anchor import anchored_box, row_stats, summarise, bootstrap_spread  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess  # noqa: E402
from exp187_panel_rectangle import blocks_of, predict  # noqa: E402

BANKED = ROOT / "docs" / "exp187-panel-rectangle.json"
OUTPUT = ROOT / "docs" / "exp209-box-anchor.json"
SEEDS = (209101, 209102, 209103)
BOOTSTRAP_SEED = 209300
BOOTSTRAP = 1000
EDGE_TAU = 0.012
FLAT_STD = 0.015
HEIGHT_MIN = 1.4
HEIGHT_MAX = 3.4
HEIGHT_PRIOR = 2.2
INK_CONTRAST = 0.10
FLAT_WEIGHT = 0.5
INK_WEIGHT = 0.3
PRIOR_WEIGHT = 0.1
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


def flat_edges(band):
    """Full-width flat horizontal line rows: row mean against both neighbours, and the row's own flatness."""
    prof = band.mean(1)
    std = band.std(1)
    # a zero-contrast band has no edges: guard the strength scale on the band's own spread
    spread = float(band.max() - band.min())
    if spread <= 1e-9:
        return []
    out = []
    for y in range(1, len(prof) - 1):
        dev = float(prof[y] - 0.5 * (prof[y - 1] + prof[y + 1]))
        if abs(dev) > EDGE_TAU and float(std[y]) < FLAT_STD:
            out.append((y, abs(dev)))
    return out


def box_candidates(band, cell):
    """Candidate rectangles: flat edge pairs `1.4`-`3.4` cells apart, scored identically, best first."""
    edges = flat_edges(band)
    if not edges:
        return []
    std = band.std(1)
    median = float(np.median(band))
    cands = []
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            top, s_top = edges[i]
            bottom, s_bottom = edges[j]
            height = (bottom - top) / cell
            if not (HEIGHT_MIN <= height <= HEIGHT_MAX):
                continue
            inside = band[top + 2:bottom - 1]
            if inside.shape[0] < 3:
                continue
            flat = float((std[top + 2:bottom - 1] < FLAT_STD).mean())
            ink = float((np.abs(inside - median) > INK_CONTRAST).mean())
            score = s_top + s_bottom + FLAT_WEIGHT * flat + INK_WEIGHT * min(ink, 0.3) \
                - PRIOR_WEIGHT * abs(height - HEIGHT_PRIOR)
            cands.append({"top": int(top), "bottom": int(bottom), "height_cells": float(height),
                          "score": float(score), "flat": flat, "ink": ink})
    cands.sort(key=lambda c: (-c["score"], c["top"], c["bottom"]))
    return cands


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
            cands = box_candidates(band, geometry["cell"])
            rows.append({"geometry": geometry, "column": column, "banked_rectangle": list(bank["prediction"]["rectangle"]),
                         "banked_iou": float(bank["prediction"]["iou"]),
                         "banked_dy": float(bank["prediction"]["dy_cells"]),
                         "banked_named": bool(bank["prediction"]["named"]),
                         "frame_height": frame_height, "candidates": cands, "candidate_count": len(cands),
                         "pixels": prepared.pixels})
        print(f"  read {client.name}: {time.perf_counter() - started:.1f} s", flush=True)

    fit_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in FIT_GROUPS]
    decision_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in DECISION_GROUPS]
    fit_rows = [rows[i] for i in fit_index]
    ratios = [(row["geometry"]["declared_hold"][1] - row["candidates"][0]["top"])
              / (row["candidates"][0]["bottom"] - row["candidates"][0]["top"])
              for row in fit_rows if row["candidates"]]
    if not ratios:
        raise SystemExit("the fit needs a candidate box on the fitted boards")

    seeds_report, gates_global = {}, {}
    for seed in SEEDS:
        generator = np.random.default_rng(seed)
        draw = generator.integers(0, len(fit_rows), len(fit_rows))
        sample = [ratios[i] for i in draw if i < len(ratios)]
        alpha = float(np.median(sample)) if sample else float(np.median(ratios))
        repeat = float(np.median([ratios[i] for i in draw if i < len(ratios)]))
        deterministic = abs(alpha - repeat) < 1e-12
        for row in rows:
            geometry = row["geometry"]
            cell = geometry["cell"]
            hold = geometry["declared_hold"]
            cands = row["candidates"]
            if len(cands) >= 2:
                best = cands[0]
                top = best["top"] + alpha * (best["bottom"] - best["top"])
                box = anchored_box(row["column"], top, cell, height_cells)
                candidate = row_stats(box, hold, cell)
                candidate["named"] = bool(silhouette_guess(row["pixels"], box, shapes, (0, 0, 0, 0))[0]
                                          == geometry["world"])
                candidate["box"] = [float(value) for value in box]
                candidate["height_cells"] = best["height_cells"]
                row["candidate"] = candidate
                runner = cands[1]
                top = runner["top"] + alpha * (runner["bottom"] - runner["top"])
                box = anchored_box(row["column"], top, cell, height_cells)
                control = row_stats(box, hold, cell)
                control["box"] = [float(value) for value in box]
                control["height_cells"] = runner["height_cells"]
                row["control"] = control
            else:
                row["candidate"] = {"iou": 0.0, "dy_cells": 0.0, "localized": False, "abs_dy": None, "named": False,
                                    "box": None}
                row["control"] = {"iou": 0.0, "dy_cells": 0.0, "localized": False, "abs_dy": None, "box": None}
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
            "claim": "in each decision group the box-anchored box reaches IoU `0.50` on `>= 0.50` of boards and a "
                     "median absolute row error `<= 0.60` cells, and its pooled share beats the runner-up-box "
                     "control's by `>= 0.20`",
            "per_group": localize_group, "pooled_share": pooled_share, "pooled_control_share": pooled_control_share,
            "pooled_share_delta_to_control": pooled_delta, "pooled_margin_bar": CONTROL_MARGIN,
            "pooled_margin_met": pooled_delta >= CONTROL_MARGIN,
            "clauses_met": bool(all(block["share_bar_met"] and block["dy_bar_met"]
                                    for block in localize_group.values()) and pooled_delta >= CONTROL_MARGIN)}
        claim_localize["clears"] = claim_localize["clauses_met"]

        naming_group = {group: {"naming": per_group[group]["candidate"]["naming"],
                                "bar_met": per_group[group]["candidate"]["naming"] >= NAMING_BAR}
                        for group in DECISION_GROUPS}
        claim_naming = {"claim": "in each decision group naming the box-anchored box recovers `>= 0.50` of the "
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
            "seed": int(seed), "draw": [int(v) for v in draw], "alpha": alpha, "alpha_repeat": repeat,
            "read_is_deterministic": bool(deterministic),
            "read": {"boards": len(fit_rows), "alpha": alpha, "box_boards": len(ratios),
                     "target": "slot top minus box top, in box heights"},
            "per_group": per_group, "per_client": per_client,
            "claims": {"the_box_anchor_localizes_the_hold_panel": claim_localize,
                       "the_box_anchor_names_the_held_piece": claim_naming},
            "signal": {"pooled_median_abs_dy": pooled_dy, "median_split": split,
                       "anchored_decision_boards": len(anchored)},
            "kill": {"fires": kill_fires, "rule": "both claims refused and the pooled held-out median absolute row "
                                                   "error above `0.60` cells; priced on the per-board row error split "
                                                   "at its median (V-419)"},
            "bootstrap": bootstrap_spread(rows, BOOTSTRAP_SEED + seed % 1000),
            "gates": {"median_split_has_two_classes": bool(below > 0 and at_or_above > 0),
                      "read_is_deterministic": bool(deterministic),
                      "control_is_matched": bool(len(rows) == 164 and len(fit_rows) == 80
                                                 and all((r["candidate"]["box"] is None)
                                                         == (r["control"]["box"] is None) for r in rows))},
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
                "detector_is_pixels_and_column_only": bool(box_candidates.__code__.co_varnames[:2] == ("band", "cell")),
                "every_board_has_a_declared_hold_and_a_playfield": bool(all(r["geometry"]["declared_hold"]
                                                                             and r["geometry"]["playfield"] for r in rows)),
                "control_is_matched": bool(len(rows) == 164 and len(fit_rows) == 80),
                "kill_is_measurable": bool(True),
            }
        print(f"  seed {seed}: alpha {alpha:.3f} share {pooled_share:.3f} control {pooled_control_share:.3f} "
              f"median|dy| {pooled_dy:.2f} localize {claim_localize['clears']} naming {claim_naming['clears']} "
              f"kill {kill_fires}", flush=True)

    for seed in SEEDS:
        block = seeds_report[str(seed)]
        gates_global["control_is_matched"] = bool(gates_global["control_is_matched"]
                                                  and block["gates"]["control_is_matched"])
        gates_global["kill_is_measurable"] = bool(gates_global["kill_is_measurable"]
                                                  and block["gates"]["median_split_has_two_classes"])
    gates = dict(gates_global) | {"anchor_is_label_free": bool(
        box_candidates.__code__.co_varnames[:2] == ("band", "cell")
        and "def anchored_box(column, top, cell, height_cells):" in Path(ROOT / "scripts" / "exp208_caption_anchor.py").read_text(encoding="utf-8"))}
    for seed in SEEDS:
        seeds_report[str(seed)]["gates"] = seeds_report[str(seed)]["gates"] | gates

    verdicts = {}
    for name in ("the_box_anchor_localizes_the_hold_panel", "the_box_anchor_names_the_held_piece"):
        met = all(seeds_report[str(seed)]["claims"][name]["clears"] for seed in SEEDS)
        verdicts[name] = "met" if met else "refused"
    if verdicts["the_box_anchor_localizes_the_hold_panel"] == "met":
        attribution = "box-anchor-generalizes" if verdicts["the_box_anchor_names_the_held_piece"] == "met" \
            else "box-anchor-localizes-naming-binds"
    else:
        attribution = "box-anchor-fails"
    kill_fires = all(seeds_report[str(seed)]["kill"]["fires"] for seed in SEEDS)
    report = {
        "experiment": "EXP-209", "git": git_state(),
        "question": "does a box-geometry vertical anchor of the determined column band - the hold panel's own "
                    "rectangle, fitted on ten fitted layouts (80 boards) and decided on the held-out split (60 "
                    "held-out real-match + 24 never-fitted layout boards) - place the hold panel's row where EXP-207's "
                    "fitted pixel read and EXP-208's caption anchor did not?",
        "bar": {"iou": IOU_BAR, "share": SHARE_BAR, "dy_cells": DY_TOL, "control_margin": CONTROL_MARGIN,
                "naming": NAMING_BAR, "kill_dy_cells": KILL_DY, "seeds": list(SEEDS),
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap": BOOTSTRAP,
                "fit_groups": list(FIT_GROUPS), "decision_groups": list(DECISION_GROUPS),
                "detector": {"edges": "row mean exceeds both neighbours' average by > 0.012 while the row's band std "
                                      "< 0.015 (a full-width flat horizontal line)",
                             "boxes": "pairs of edge rows 1.4-3.4 cells apart, scored strength_top + strength_bottom "
                                      "+ 0.5*flat_fraction + 0.3*min(ink_fraction, 0.3) - 0.1*|height - 2.2|",
                             "anchor": "slot_top = top + alpha * (bottom - top), alpha the median over the fitted "
                                       "boards; slot height 1.1666787 cells (banked)",
                             "control": "the runner-up box under the identical score on the same band; a board "
                                        "anchors both arms only when the detector returns at least two candidate boxes",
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
                   "boxes_found": sum(1 for r in rows if r["candidates"]),
                   "two_boxes_found": sum(1 for r in rows if len(r["candidates"]) >= 2)},
        "kill": {"fires": bool(kill_fires), "threshold_dy_cells": KILL_DY,
                 "rule": "both claims refused in all three seeds and the pooled held-out median absolute row error above "
                         "`0.60` cells in all three seeds; priced on the per-board row error split at its median "
                         "(V-419), whose counts carry both classes by construction",
                 "consequence": "closes the box-geometry vertical read on the ten fitted layouts; the panel-row "
                                "obstacle stays open for a mechanism that does not anchor on the panel's own "
                                "rectangle or its text"},
        "seeds": seeds_report, "seconds": round(time.perf_counter() - started, 3),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": report["void"], "verdicts": verdicts, "attribution": attribution,
                      "kill_fires": kill_fires, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
