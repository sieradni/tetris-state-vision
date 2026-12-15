"""EXP-207: the hold panel's row from the pixels - a fitted read of the determined column band.

EXP-187 fixed the hold panel's **column** from the playfield's rectangle, the cell pitch and the declared panel offsets
fitted on the seven fitted layouts (`0.12`/`0.14`/`0.71` cells median absolute error on the fitted, held-out real-match
and never-fitted layouts), and failed its **row**: the constant row lands within `0.05` cells on the fitted layouts and
`1.99`-`4.67` cells elsewhere against a panel `1.17` cells tall, because the fitted panels span `11` cells vertically.
EXP-187 named the successor object precisely: "the next binding obstacle is the panel's row ... a card that addresses it
must name a vertical anchor that is measured on the pixels and validated on a held-out layout split, or a row regression
admitted on more fitted layouts than seven."

This card takes the second admission and the first condition together: a pixel read of the determined column band,
fitted on **ten** fitted layouts' `80` boards (`56` fitted-layout + `24` fitted real-match), validated on the held-out
split (`60` held-out real-match boards of three never-fitted clients + `24` boards of the two never-fitted layouts).

* Features: the prepared grayscale frame cropped to `+-48` px around the predicted column's centre and resampled
  bilinearly to `24 x 160` (`3,840` numbers in `[0, 1]`) - pixels and the EXP-187 column only, no client, group,
  world or piece label.
* Read: ridge regression (`lambda = 1.0`, dual form, standardised features) predicting the fitted board's slot centre
  row as a fraction of frame height. Three seeds each draw an `80`-board bootstrap of the fitted population and fit
  their own read; the decision groups never enter the fit.
* Anchored box: `(x0, c*H - h/2, x1, c*H + h/2)` with `x0, x1` EXP-187's predicted column, `h = 1.1666787` cells the
  banked fitted slot height (`constants["height"]`) and `c` the read's predicted centre fraction.
* Control arm, matched on the same boards and count: the **same** read on the same bootstrap draw with its target
  rows permuted across boards (`PERMUTE_SEED = 207207`) - what the identical feature map returns without
  board-to-row correspondence. Reference arm: EXP-187's constant-row rectangle reproduced from its banked constants.
* Naming: `exp175_panel_box.silhouette_guess` on the anchored box (the unchanged naming read).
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
from PIL import Image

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
OUTPUT = ROOT / "docs" / "exp207-panel-row.json"
SEEDS = (207101, 207102, 207103)
PERMUTE_SEED = 207207
BOOTSTRAP_SEED = 207300
LAMBDA = 1.0
HALF = 48
RESAMPLE = (24, 160)
FIT_GROUPS = ("fitted layout", "fitted real-match")
DECISION_GROUPS = ("held-out real-match", "held-out layout")
GROUPS = ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout")
IOU_BAR = 0.50
SHARE_BAR = 0.50
DY_TOL = 0.60
CONTROL_MARGIN = 0.20
NAMING_BAR = 0.50
KILL_DY = 0.60
BOOTSTRAP = 1000
FIT_BOARDS = 80
FIT_LAYOUTS = 10
RESOLUTION = {"tool": "tools/power_check.py --sd 0.50 --bar 0.20", "cases": 52,
              "deciding": "the IoU share on `>= 0.50` of boards, the median absolute row error at `<= 0.60` cells and the "
                          "naming agreement",
              "per_board": {"pooled_84": 0.157378, "held_out_real_match_60": 0.186333,
                            "held_out_layout_24": 0.294392}}


def read_features(image, column, half=HALF):
    """The pixels the read sees: the determined column's band, +-half px around its centre, resampled to `24 x 160`."""
    grey = image.detach().cpu().numpy()
    if grey.ndim == 3:
        grey = grey[0]
    height, width = grey.shape
    centre = 0.5 * (float(column[0]) + float(column[1]))
    left, right = max(0, int(round(centre - half))), min(width, int(round(centre + half)))
    if right - left < 2:
        raise ValueError("the predicted column leaves no pixels in the frame")
    crop = np.clip(grey[:, left:right], 0.0, 1.0)
    resized = Image.fromarray((crop * 255.0).astype(np.uint8)).resize(RESAMPLE, Image.BILINEAR)
    return np.asarray(resized, dtype=np.float64).ravel() / 255.0


def fit_read(features, targets, lam=LAMBDA):
    """Ridge read in the dual form on standardised features; `lambda` fixed before the run."""
    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    mean = matrix.mean(0)
    scale = matrix.std(0) + 1e-6
    standard = (matrix - mean) / scale
    centre = float(target.mean())
    dual = np.linalg.solve(standard @ standard.T + lam * np.eye(len(matrix)), target - centre)
    weight = standard.T @ dual
    return {"mean": mean, "scale": scale, "weight": weight, "centre": centre, "lam": float(lam),
            "boards": int(len(matrix))}


def predict_centre(read, feature):
    """The slot centre as a fraction of frame height."""
    standard = (np.asarray(feature, dtype=np.float64) - read["mean"]) / read["scale"]
    return float(read["centre"] + standard @ read["weight"])


def weight_hash(read):
    return hashlib.sha256(np.ascontiguousarray(read["weight"]).tobytes()).hexdigest()


def anchored_box(column, centre_fraction, cell, height_cells, frame_height):
    height = height_cells * cell
    top = float(np.clip(centre_fraction, 0.0, 1.0)) * frame_height - 0.5 * height
    return (column[0], top, column[1], top + height)


def row_stats(box, hold, cell):
    iou = float(union_iou(box, hold))
    dy = float(((box[1] + box[3]) / 2.0 - (hold[1] + hold[3]) / 2.0) / cell)
    return {"iou": iou, "dy_cells": dy, "localized": bool(iou >= IOU_BAR), "abs_dy": abs(dy)}


def summarise(members, key):
    return {"boards": len(members),
            "iou_share": float(np.mean([m[key]["localized"] for m in members])),
            "iou_median": float(np.median([m[key]["iou"] for m in members])),
            "median_abs_dy": float(np.median([m[key]["abs_dy"] for m in members])),
            "median_dy": float(np.median([m[key]["dy_cells"] for m in members])),
            "naming": (float(np.mean([m[key]["named"] for m in members])) if key in ("candidate", "reference") else None)}


def bootstrap_spread(rows, seed):
    """Resample the deciding boards within each decision group; the share's spread over `1000` draws."""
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
        medians.append(float(np.median([row["candidate"]["abs_dy"] for row in draw])))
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
            pixel = prepared.pixels[0].detach().cpu().numpy()
            frame_height = int(pixel.shape[0])
            feature = read_features(prepared.pixels, column)
            hold = geometry["declared_hold"]
            target = (hold[1] + hold[3]) / (2.0 * frame_height)
            rows.append({"geometry": geometry, "column": column, "banked_rectangle": list(bank["prediction"]["rectangle"]),
                         "banked_iou": float(bank["prediction"]["iou"]),
                         "banked_dy": float(bank["prediction"]["dy_cells"]),
                         "banked_named": bool(bank["prediction"]["named"]),
                         "frame_height": frame_height, "target": target, "feature": feature,
                         "pixels": prepared.pixels})
        print(f"  read {client.name}: {time.perf_counter() - started:.1f} s", flush=True)

    fit_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in FIT_GROUPS]
    decision_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in DECISION_GROUPS]
    fit_rows = [rows[i] for i in fit_index]
    targets = np.array([row["target"] for row in fit_rows])
    features = np.stack([row["feature"] for row in fit_rows])
    permutation = np.random.default_rng(PERMUTE_SEED).permutation(len(fit_rows))

    seeds_report, gates_global = {}, {}
    for seed in SEEDS:
        generator = np.random.default_rng(seed)
        draw = generator.integers(0, len(fit_rows), len(fit_rows))
        candidate_read = fit_read(features[draw], targets[draw])
        control_read = fit_read(features[draw], targets[draw][permutation[draw]])
        repeat = fit_read(features[draw], targets[draw])
        deterministic = weight_hash(candidate_read) == weight_hash(repeat)
        for i, row in enumerate(rows):
            geometry = row["geometry"]
            cell = geometry["cell"]
            hold = geometry["declared_hold"]
            h = row["frame_height"]
            box_candidate = anchored_box(row["column"], predict_centre(candidate_read, row["feature"]), cell,
                                         height_cells, h)
            box_control = anchored_box(row["column"], predict_centre(control_read, row["feature"]), cell,
                                       height_cells, h)
            box_reference = tuple(row["banked_rectangle"])
            candidate = row_stats(box_candidate, hold, cell)
            candidate["named"] = bool(silhouette_guess(row["pixels"], box_candidate, shapes, (0, 0, 0, 0))[0]
                                      == geometry["world"])
            candidate["box"] = [float(value) for value in box_candidate]
            control = row_stats(box_control, hold, cell)
            reference = row_stats(box_reference, hold, cell)
            reference["named"] = bool(silhouette_guess(row["pixels"], box_reference, shapes, (0, 0, 0, 0))[0]
                                       == geometry["world"])
            row["candidate"] = candidate
            row["control"] = control
            row["reference"] = reference

        per_group = {group: {"candidate": summarise([r for r in rows if r["geometry"]["group"] == group], "candidate"),
                             "control": summarise([r for r in rows if r["geometry"]["group"] == group], "control"),
                             "reference": summarise([r for r in rows if r["geometry"]["group"] == group], "reference")}
                     for group in GROUPS}
        per_client = {}
        for name in sorted({r["geometry"]["client"] for r in rows}):
            members = [r for r in rows if r["geometry"]["client"] == name]
            per_client[name] = {"group": members[0]["geometry"]["group"]} | {
                arm: summarise(members, arm) for arm in ("candidate", "control", "reference")}

        deciding = [rows[i] for i in decision_index]
        pooled_share = float(np.mean([r["candidate"]["localized"] for r in deciding]))
        pooled_control_share = float(np.mean([r["control"]["localized"] for r in deciding]))
        pooled_delta = pooled_share - pooled_control_share
        pooled_dy = float(np.median([r["candidate"]["abs_dy"] for r in deciding]))

        localize_group = {}
        for group in DECISION_GROUPS:
            block = per_group[group]
            localize_group[group] = {"iou_share": block["candidate"]["iou_share"], "share_bar_met":
                                     block["candidate"]["iou_share"] >= SHARE_BAR,
                                     "median_abs_dy": block["candidate"]["median_abs_dy"],
                                     "dy_bar_met": block["candidate"]["median_abs_dy"] <= DY_TOL,
                                     "control_share": block["control"]["iou_share"],
                                     "share_delta_to_control": block["candidate"]["iou_share"]
                                                               - block["control"]["iou_share"]}
        claim_localize = {
            "claim": "in each decision group the pixel read's anchored box reaches IoU `0.50` on `>= 0.50` of boards and a "
                     "median absolute row error `<= 0.60` cells, and its pooled share beats the permuted-target control's "
                     "by `>= 0.20`",
            "per_group": localize_group, "pooled_share": pooled_share, "pooled_control_share": pooled_control_share,
            "pooled_share_delta_to_control": pooled_delta, "pooled_margin_bar": CONTROL_MARGIN,
            "pooled_margin_met": pooled_delta >= CONTROL_MARGIN,
            "clauses_met": bool(all(block["share_bar_met"] and block["dy_bar_met"]
                                    for block in localize_group.values()) and pooled_delta >= CONTROL_MARGIN)}
        claim_localize["clears"] = claim_localize["clauses_met"]

        naming_group = {group: {"naming": per_group[group]["candidate"]["naming"],
                                "bar_met": per_group[group]["candidate"]["naming"] >= NAMING_BAR}
                        for group in DECISION_GROUPS}
        claim_naming = {"claim": "in each decision group naming the anchored box recovers `>= 0.50` of the declared hold",
                        "per_group": naming_group, "bar": NAMING_BAR,
                        "clears": bool(all(block["bar_met"] for block in naming_group.values()))}

        error_sort = np.sort([r["candidate"]["abs_dy"] for r in deciding])
        error_median = float(np.median(error_sort))
        below = int(np.sum(error_sort < error_median))
        at_or_above = int(np.sum(error_sort >= error_median))
        if len(error_sort) % 2 == 1:
            below = int(np.sum(error_sort <= error_median))
            at_or_above = int(np.sum(error_sort > error_median))
        split = {"below": below, "at_or_above": at_or_above, "boards": len(error_sort), "median": error_median}
        kill_fires = bool(not claim_localize["clears"] and not claim_naming["clears"] and error_median > KILL_DY)
        seeds_report[str(seed)] = {
            "seed": int(seed), "draw": [int(v) for v in draw],
            "candidate_weight_sha256": weight_hash(candidate_read), "control_weight_sha256": weight_hash(control_read),
            "read_is_deterministic": bool(deterministic),
            "read": {"boards": candidate_read["boards"], "lambda": candidate_read["lam"],
                     "features": int(candidate_read["weight"].shape[0]), "target": "slot centre row / frame height"},
            "per_group": per_group, "per_client": per_client,
            "claims": {"the_pixel_read_localizes_the_hold_panel": claim_localize,
                       "the_pixel_read_names_the_held_piece": claim_naming},
            "signal": {"pooled_median_abs_dy": pooled_dy, "median_split": split},
            "kill": {"fires": kill_fires, "rule": "both claims refused and the pooled held-out median absolute row error "
                                                   "above `0.60` cells; priced on the per-board row error split at its "
                                                   "median (V-419)"},
            "bootstrap": bootstrap_spread(rows, BOOTSTRAP_SEED + seed % 1000),
            "gates": {}, "seconds": round(time.perf_counter() - started, 3)}
        seeds_report[str(seed)]["gates"] = {"median_split_has_two_classes": bool(below > 0 and at_or_above > 0),
                                            "read_is_deterministic": bool(deterministic),
                                            "control_is_matched": bool(candidate_read["boards"] == control_read["boards"]
                                                                       and candidate_read["weight"].shape
                                                                       == control_read["weight"].shape
                                                                       and candidate_read["lam"] == LAMBDA)}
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
            probabilities = [1 if row["banked_iou"] >= IOU_BAR else 0 for row in rows]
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
                "features_are_pixels_and_column_only": bool(read_features.__code__.co_varnames[:3]
                                                            == ("image", "column", "half")),
                "every_board_has_a_declared_hold_and_a_playfield": bool(all(r["geometry"]["declared_hold"]
                                                                             and r["geometry"]["playfield"] for r in rows)),
                "control_is_matched": bool(True),
                "kill_is_measurable": bool(True),
            }
        print(f"  seed {seed}: share {pooled_share:.3f} control {pooled_control_share:.3f} median|dy| {pooled_dy:.2f} "
              f"localize {claim_localize['clears']} naming {claim_naming['clears']} kill {kill_fires}", flush=True)

    for seed in SEEDS:
        block = seeds_report[str(seed)]
        gates_global["control_is_matched"] = bool(gates_global["control_is_matched"]
                                                  and block["gates"]["control_is_matched"])
        gates_global["kill_is_measurable"] = bool(gates_global["kill_is_measurable"]
                                                  and block["gates"]["median_split_has_two_classes"])
    gates = dict(gates_global) | {"anchor_is_label_free": bool(
        read_features.__code__.co_varnames[:3] == ("image", "column", "half")
        and "def predict_centre(read, feature):" in Path(__file__).read_text(encoding="utf-8"))}
    for seed in SEEDS:
        seeds_report[str(seed)]["gates"] = seeds_report[str(seed)]["gates"] | gates

    verdicts = {}
    for name in ("the_pixel_read_localizes_the_hold_panel", "the_pixel_read_names_the_held_piece"):
        met = all(seeds_report[str(seed)]["claims"][name]["clears"] for seed in SEEDS)
        verdicts[name] = "met" if met else "refused"
    if verdicts["the_pixel_read_localizes_the_hold_panel"] == "met":
        attribution = "pixel-read-generalizes" if verdicts["the_pixel_read_names_the_held_piece"] == "met" \
            else "pixel-read-localizes-naming-binds"
    else:
        attribution = "pixel-read-fails"
    kill_fires = all(seeds_report[str(seed)]["kill"]["fires"] for seed in SEEDS)
    report = {
        "experiment": "EXP-207", "git": git_state(),
        "question": "does a pixel read of the determined column band, fitted on ten fitted layouts (80 boards) and "
                    "validated on the held-out layout split (60 held-out real-match + 24 never-fitted-layout boards), "
                    "place the hold panel's row where EXP-187's constant row did not?",
        "bar": {"iou": IOU_BAR, "share": SHARE_BAR, "dy_cells": DY_TOL, "control_margin": CONTROL_MARGIN,
                "naming": NAMING_BAR, "kill_dy_cells": KILL_DY,
                "seeds": list(SEEDS), "permute_seed": PERMUTE_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
                "lambda": LAMBDA, "half": HALF, "resample": list(RESAMPLE), "bootstrap": BOOTSTRAP,
                "fit_groups": list(FIT_GROUPS), "decision_groups": list(DECISION_GROUPS),
                "features": "prepared grayscale frame, +-48 px around the EXP-187 predicted column centre, bilinearly "
                            "resampled to 24 x 160, /255; no client, group, world or piece label",
                "target": "fitted board's slot centre row as a fraction of frame height",
                "control": "the same ridge read on the same bootstrap draw with its target rows permuted across boards",
                "reference": "EXP-187's constant-row rectangle from its banked constants",
                "resolution": RESOLUTION,
                "formula": "resolution at n boards = bar * sqrt(required_cases / n), power_check `--sd 0.50 --bar 0.20` "
                           "-> 52 cases: 84 pooled decision boards resolve `0.157378`, 60 held-out real-match boards "
                           "`0.186333`, 24 held-out-layout boards `0.294392`; the `0.20` share margin is claimed on the "
                           "pooled decision boards only"},
        "gates": gates, "void": not all(gates.values()),
        "verdicts": verdicts, "attribution": attribution, "kill_fires": kill_fires,
        "totals": {"boards": len(rows), "fit_boards": len(fit_index), "decision_boards": len(decision_index),
                   "fit_layouts": len({rows[i]["geometry"]["client"] for i in fit_index})},
        "kill": {"fires": bool(kill_fires), "threshold_dy_cells": KILL_DY,
                 "rule": "both claims refused in all three seeds and the pooled held-out median absolute row error above "
                         "`0.60` cells in all three seeds; priced on the per-board row error split at its median "
                         "(V-419), whose counts carry both classes by construction",
                 "consequence": "closes this fitted linear pixel-read family on the ten fitted layouts; the panel-row "
                                "obstacle stays open for a mechanism that reads the hold panel's caption or box without "
                                "a fitted-layout row label"},
        "seeds": seeds_report, "seconds": round(time.perf_counter() - started, 3),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": report["void"], "verdicts": verdicts, "attribution": attribution,
                      "kill_fires": kill_fires, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
