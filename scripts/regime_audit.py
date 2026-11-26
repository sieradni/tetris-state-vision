"""The 23 px residual audit: the strict floor-snap fixed read's seven surviving errors.

`runs/stage-basis-audit-r3.json` left the strict read at `7` locked errors / `25/28` exact: `2` FN
on `training-20261030-v1`, `2` FP on `-v2` and `3` FP on `training-20261035-v2`. The narrative said
those counts persist at the true basis; this instrument measures the cells, not the counts. It
replays the same twenty-eight boards and `2,986` anchored cells, gates every r3 number it reuses,
and reports for each strict fixed error: the anchored label, the four-class layer, the fixed logits
at the stage/strict/true bases, the head's class, the cell's signed basis offset, the patch bounds
and edge distance, the patch colour statistics and the appearance.

The candidate is `regime_threshold`, the only repair that can touch an error present at the true
basis: one decision threshold for the fixed read's logits on the 23 px group, chosen
leave-one-board-out on the other three 23 px boards and applied to the held-out board; all other
boards keep threshold `0`. The head is not refit. The card (EXP-059) fixes the pass and kill rules
before the run.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from probe_model import require_bounded_job  # noqa: E402
from joint_layer_read import Lattice, joint_predictions  # noqa: E402
from floor_snap import floor_snap  # noqa: E402
from stage_basis_audit import basis, displacement, errors, exact_boards, lock_errors  # noqa: E402

NONEMPTY_CASES = 28
FIXED_CELLS = 2986
OCCUPIED_CELLS = 309
FALSE_POSITIVES = 16
FALSE_NEGATIVES = 0
ANCESTRY_GROUPS = 12
EXPECTED_CELLS = 200
STAGE_MEAN_DISPLACEMENT = 0.329292
BEFORE_FIXED_ERRORS, BEFORE_FIXED_EXACT = 32, 24
BEFORE_HEAD_ERRORS, BEFORE_HEAD_EXACT, BEFORE_HEAD_JOINT = 28, 25, 17
STRICT_FIXED_ERRORS, STRICT_FIXED_EXACT = 7, 25
STRICT_FALSE_POSITIVES, STRICT_FALSE_NEGATIVES = 5, 2
STRICT_HEAD_ERRORS, STRICT_HEAD_EXACT, STRICT_HEAD_JOINT = 8, 23, 21
TRUE_FIXED_ERRORS, TRUE_FIXED_EXACT = 16, 19
TRUE_HEAD_ERRORS, TRUE_HEAD_EXACT, TRUE_HEAD_JOINT = 11, 19, 15
GROUP = ("training-20261030-v0", "training-20261030-v1", "training-20261030-v2",
         "training-20261035-v2")
GROUP_CELLS = {"training-20261030-v0": 180, "training-20261030-v1": 180,
               "training-20261030-v2": 180, "training-20261035-v2": 171}
GROUP_FIXED = {"training-20261030-v0": 0, "training-20261030-v1": 2,
               "training-20261030-v2": 2, "training-20261035-v2": 3}
GROUP_HEAD = {"training-20261030-v0": 2, "training-20261030-v1": 2,
              "training-20261030-v2": 2, "training-20261035-v2": 1}
GROUP_TRUE_FIXED = {"training-20261030-v0": 2, "training-20261030-v1": 2,
                    "training-20261030-v2": 2, "training-20261035-v2": 3}
GROUP_TRUE_HEAD = {"training-20261030-v0": 0, "training-20261030-v1": 0,
                   "training-20261030-v2": 0, "training-20261035-v2": 1}
THRESHOLD_STEP = 0.05
CLASS_NAMES = {0: "empty", 1: "locked", 2: "active", 3: "ghost"}
SOURCES = ("scripts/regime_audit.py", "scripts/floor_snap.py", "scripts/stage_basis_audit.py",
           "scripts/joint_layer_read.py", "scripts/pixel_ceiling.py",
           "scripts/column_consensus.py", "scripts/m48_geometry_read.py",
           "scripts/pixel_query_deciding_read.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patch_bounds(centre, extent, width, height):
    raw = (int(np.floor(centre[0]-extent)), int(np.floor(centre[1]-extent)),
           int(np.ceil(centre[0]+extent)), int(np.ceil(centre[1]+extent)))
    clipped = (max(0, raw[0]), max(0, raw[1]), min(width, raw[2]), min(height, raw[3]))
    clamped = clipped != raw
    return {"raw": list(raw), "clipped": list(clipped), "clamped": bool(clamped),
            "size": [max(0, clipped[2]-clipped[0]), max(0, clipped[3]-clipped[1])]}


def cell_centre(lattice, target):
    column, row = target % 10, target//10
    origin = lattice.origin if hasattr(lattice, "origin") else lattice["origin"]
    u = lattice.u if hasattr(lattice, "u") else lattice["u"]
    v = lattice.v if hasattr(lattice, "v") else lattice["v"]
    return (np.asarray(origin, dtype=float) + (column+.5)*np.asarray(u, dtype=float)
            + (row+.5)*np.asarray(v, dtype=float))


def main():
    require_bounded_job()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", default="m3-occstack-lever-r2-sweep-r1")
    parser.add_argument("--pixel-ceiling", default="m3-occpix-ceiling-r1-r2")
    parser.add_argument("--reference", default="m3-occscale-registration-r2")
    parser.add_argument("--stage", default="m55-column-consensus-read")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()

    ceiling = read(ROOT/"runs"/args.pixel_ceiling/"result.json")
    sweep = read(ROOT/"runs"/args.sweep/"result.json")
    run = ROOT/"runs"/sweep["run"]
    summary = read(run/"summary.json")
    stage_scope = read(ROOT/"docs/evidence"/args.stage/"scope.json")
    reference = read(ROOT/"runs"/args.reference/"result.json")
    if (sweep["weights_sha256"] != summary["checkpoint_sha256"]
            or ceiling["weights_sha256"] != sweep["weights_sha256"]):
        raise ValueError("the committed read-out, sweep and run disagree about the measured weights")
    if digest(ROOT/"scripts/pixel_ceiling.py") != ceiling["sources"]["scripts/pixel_ceiling.py"]:
        raise ValueError("the current pixel-ceiling source is not the committed one")
    if digest(ROOT/"scripts/column_consensus.py") != stage_scope["sources"]["scripts/column_consensus.py"]:
        raise ValueError("the current column-consensus source is not the committed one")

    cases = ceiling["cases"]
    if len(cases) != NONEMPTY_CASES or any(row["known_cells"] != EXPECTED_CELLS for row in cases):
        raise ValueError("the committed read-out is not the twenty-eight nonempty boards")
    sweep_cases = {row["sample_id"]: row for row in sweep["cases"] if row["split"] == "training"}
    nonempty = {row["sample_id"] for row in sweep_cases.values() if any(row["occupied"])}
    if {row["sample_id"] for row in cases} != nonempty:
        raise ValueError("the sweep and the ceiling read-out are not one population")
    boards = {row["sample_id"]: row["detected"] for row in stage_scope["geometry"]["detection"]["boards"]}
    refined = {row["sample_id"]: row.get("refined") for row in stage_scope["geometry"]["detection"]["boards"]}
    if set(boards) != nonempty:
        raise ValueError("the committed stage geometry is not the same population")

    # --- replay through the committed sweep's frozen code -------------------------------------
    frozen = [str(run/"code"/"scripts"), str(run/"code")]
    sys.path[:0] = frozen
    sys.dont_write_bytecode = True
    from m2_curriculum import replay_case, sample_for
    from probe_population import RECORDED_TRAINING_GROUPS, training_extension_specs
    from tetris_vision.preprocess import prepare_image

    base_seed = summary["arguments"]["seed"]
    capacity, max_side = summary["component_capacity"], summary["max_side"]
    curriculum = summary["curriculum"]
    recipes = {row["sample_id"]: row for row in
               (json.loads(line) for line in (run/"training-probe.jsonl").read_text().splitlines())}
    for spec in training_extension_specs(base_seed, RECORDED_TRAINING_GROUPS, ANCESTRY_GROUPS):
        case = sample_for(spec["group_index"], spec["view"], "training", spec["base_seed"],
                          curriculum=curriculum, component_capacity=capacity, max_side=max_side)
        recipes[case.record["sample_id"]] = json.loads(json.dumps(case.record))
    if set(recipes) != set(sweep_cases):
        raise ValueError("the replayed recipes and the sweep boards are not one population")

    images, states, labels, targets, groups = {}, {}, {}, {}, {}
    for row in cases:
        sample_id = row["sample_id"]
        case = replay_case(recipes[sample_id], split="training", curriculum=curriculum,
                           component_capacity=capacity, max_side=max_side)
        state = case.frame.state
        replayed = [int(bool(cell.occupied)) for rows in state.board.rows for cell in rows]
        if replayed != [int(value) for value in sweep_cases[sample_id]["occupied"]]:
            raise ValueError(f"{sample_id}: replayed labels differ from the committed ones")
        prepared = prepare_image(case.frame.image, max_side=max_side)
        lattice = state.board.lattice.transformed(prepared.scale_x, prepared.scale_y)
        images[sample_id] = case.frame.image
        states[sample_id] = state
        labels[sample_id] = replayed
        targets[sample_id] = (tuple(map(float, lattice.origin)), tuple(map(float, lattice.u)),
                              tuple(map(float, lattice.v)))
        groups[sample_id] = row["group_id"]

    for name in [module for module in list(sys.modules) if module.split(".")[0] == "tetris_vision"]:
        del sys.modules[name]
    sys.path = [path for path in sys.path if path not in frozen]
    sys.path.insert(0, str(ROOT/"scripts"))

    from pixel_ceiling import cell_features, raster
    from column_consensus import anchor_lattice
    from pixel_query_deciding_read import population
    from m48_geometry_read import fit_folds, apply_folds

    order = [row["sample_id"] for row in cases]
    cursor = {sample: index*EXPECTED_CELLS for index, sample in enumerate(order)}

    # --- true lattice: features, hashes and the fixed read's reproduction ---------------------
    matrices, flat_labels, flat_groups = [], [], []
    hashes = {}
    for sample in order:
        origin, u, v = targets[sample]
        matrix = cell_features(raster(images[sample]), Lattice(origin, u, v))
        value = hashlib.sha256(matrix.astype("<f8").tobytes()).hexdigest()
        hashes[sample] = value == next(row["features_sha256"] for row in cases if row["sample_id"] == sample)
        matrices.append(matrix)
        flat_labels.extend(labels[sample])
        flat_groups.extend([groups[sample]]*EXPECTED_CELLS)
    if not all(hashes.values()):
        raise ValueError("a replayed true-lattice feature matrix differs from the committed artifact")
    true_features = {sample: matrices[index] for index, sample in enumerate(order)}
    features = np.vstack(matrices)
    flat_labels, flat_groups = np.array(flat_labels), np.array(flat_groups)
    folds, target_logits = fit_folds(features, flat_labels, flat_groups)
    committed_logits = np.concatenate([np.array(next(row["pixel_logits"] for row in cases
                                                    if row["sample_id"] == sample)) for sample in order])
    reproduction = float(np.abs(target_logits-committed_logits).max())
    if reproduction > 1e-6:
        raise ValueError(f"the fixed read does not reproduce the committed logits ({reproduction})")

    # --- the committed M55 stage basis, gated on r8's published mean ---------------------------
    stage_lattices, stage_features, displacements = {}, {}, {}
    for sample in order:
        origin, u, v = targets[sample]
        anchored = anchor_lattice(raster(images[sample]), boards[sample])
        stage_lattices[sample] = anchored
        displacements[sample] = displacement(anchored, Lattice(origin, u, v))
        stage_features[sample] = cell_features(raster(images[sample]),
                                               Lattice(anchored["origin"], anchored["u"], anchored["v"]))
    stage_mean = round(float(np.mean([displacements[sample] for sample in order])), 6)
    if stage_mean != STAGE_MEAN_DISPLACEMENT:
        raise ValueError(f"the stage lattice does not reproduce the published mean ({stage_mean})")

    fixed = population(reference)
    if len(fixed) != FIXED_CELLS:
        raise ValueError("the fixed population is not the declared 2,986 cells")
    rows = []
    for sample, model_cell, target, identity, anchored in fixed:
        if sample not in cursor:
            continue
        rows.append({"sample_id": sample, "group_id": groups[sample], "target": target,
                     "locked": int(bool(anchored)), "feature": stage_features[sample][target]})
    if len(rows) != FIXED_CELLS:
        raise ValueError("the fixed population did not close")
    fixed_features = np.vstack([row["feature"] for row in rows])
    fixed_groups = np.array([row["group_id"] for row in rows])
    fixed_stage_logits = list(apply_folds(folds, fixed_features, fixed_groups))
    fixed_true = errors([value > 0 for value in committed_logits[[cursor[row["sample_id"]]+row["target"]
                                                                  for row in rows]]],
                        [row["locked"] for row in rows])
    if (fixed_true["true_positive"], fixed_true["false_positive"], fixed_true["false_negative"]) != (
            OCCUPIED_CELLS, FALSE_POSITIVES, FALSE_NEGATIVES):
        raise ValueError("the fixed read does not reproduce 309/16/0 on the fixed population")
    fixed_stage = lock_errors(fixed_stage_logits, rows)
    if fixed_stage["false_positive"]+fixed_stage["false_negative"] != BEFORE_FIXED_ERRORS:
        raise ValueError("the fixed read does not reproduce r8's 32 stage errors")

    # --- the declared joint primary: one 4-class softmax, uniform weights ---------------------
    active_cells = {sample: (set(states[sample].active.cells) if states[sample].active.status == "observed"
                             else set()) for sample in order}
    ghost_cells = {sample: (set(states[sample].ghost.cells) if states[sample].ghost.status == "observed"
                            else set()) for sample in order}
    active_flags, ghost_flags = [], []
    for row in rows:
        column, index = row["target"] % 10, row["target"]//10
        point = (column, index)
        active_flags.append(point in active_cells[row["sample_id"]])
        ghost_flags.append(point in ghost_cells[row["sample_id"]])
    active_flags, ghost_flags = np.array(active_flags), np.array(ghost_flags)
    locked_flags = np.array([bool(row["locked"]) for row in rows])
    if np.any(active_flags & locked_flags) or np.any(ghost_flags & locked_flags):
        raise ValueError("a component cell carries a locked label: the classes are ambiguous")
    ghost_layer = ghost_flags & ~active_flags
    y4 = np.where(active_flags, 2, np.where(locked_flags, 1, np.where(ghost_layer, 3, 0)))

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    board_indices = {sample: [index for index, row in enumerate(rows) if row["sample_id"] == sample]
                     for sample in order}

    # --- strict basis, features and fixed read -------------------------------------------------
    strict_lattices, strict_features, strict_reports = {}, {}, {}
    for sample in order:
        strict, report = floor_snap(stage_lattices[sample], strict=True)
        strict_lattices[sample] = strict
        strict_reports[sample] = report
        strict_features[sample] = cell_features(raster(images[sample]),
                                                Lattice(strict["origin"], strict["u"], strict["v"]))

    def matrix_for(feature_map):
        return np.vstack([feature_map[row["sample_id"]][row["target"]] for row in rows])

    fixed_logits = {
        "stage": list(fixed_stage_logits),
        "strict": list(apply_folds(folds, matrix_for(strict_features), fixed_groups)),
        "true": list(apply_folds(folds, matrix_for(true_features), fixed_groups)),
    }
    if lock_errors(fixed_logits["true"], rows) != fixed_true:
        raise ValueError("the true-basis fixed read does not reproduce 309/16/0")
    if lock_errors(fixed_logits["strict"], rows) != {
            "true_positive": OCCUPIED_CELLS-STRICT_FALSE_NEGATIVES,
            "false_positive": STRICT_FALSE_POSITIVES,
            "false_negative": STRICT_FALSE_NEGATIVES}:
        raise ValueError("the strict fixed read does not reproduce 5 FP / 2 FN")

    fixed_summary = {}
    for name, logits in fixed_logits.items():
        block = lock_errors(logits, rows)
        fixed_summary[name] = {
            "errors": block["false_positive"]+block["false_negative"],
            "false_positive": block["false_positive"], "false_negative": block["false_negative"],
            "exact": exact_boards(rows, [value > 0 for value in logits]),
            "per_board": {sample: int(sum((float(logits[index]) > 0) != bool(rows[index]["locked"])
                                          for index in indices))
                          for sample, indices in board_indices.items()},
        }
    if fixed_summary["stage"]["errors"] != BEFORE_FIXED_ERRORS or fixed_summary["stage"]["exact"] != BEFORE_FIXED_EXACT:
        raise ValueError("the stage fixed read does not reproduce 32 / 24")
    if fixed_summary["strict"]["errors"] != STRICT_FIXED_ERRORS or fixed_summary["strict"]["exact"] != STRICT_FIXED_EXACT:
        raise ValueError("the strict fixed read does not reproduce 7 / 25")
    if (fixed_summary["strict"]["false_positive"], fixed_summary["strict"]["false_negative"]) != (
            STRICT_FALSE_POSITIVES, STRICT_FALSE_NEGATIVES):
        raise ValueError("the strict fixed read does not reproduce 5 / 2")
    if fixed_summary["true"]["errors"] != TRUE_FIXED_ERRORS or fixed_summary["true"]["exact"] != TRUE_FIXED_EXACT:
        raise ValueError("the true fixed read does not reproduce 16 / 19")
    for sample in GROUP:
        if fixed_summary["strict"]["per_board"][sample] != GROUP_FIXED[sample]:
            raise ValueError(f"{sample}: strict fixed per-board differs from r3")

    heads = {}
    for name, feature_map in (("stage", stage_features), ("strict", strict_features),
                              ("true", true_features)):
        prediction, fold_records = joint_predictions(torch, matrix_for(feature_map), y4,
                                                     fixed_groups, 4, "uniform")
        block = errors([value == 1 for value in prediction], [row["locked"] for row in rows])
        heads[name] = {
            "locked_errors": block["false_positive"]+block["false_negative"],
            "false_positive": block["false_positive"], "false_negative": block["false_negative"],
            "exact": exact_boards(rows, [value == 1 for value in prediction]),
            "joint_exact": int(sum(all(prediction[index] == y4[index] for index in indices)
                                   for indices in board_indices.values())),
            "per_board": {sample: int(sum((prediction[index] == 1) != bool(rows[index]["locked"])
                                          for index in indices))
                          for sample, indices in board_indices.items()},
            "prediction": prediction,
        }
    gates = {
        "stage": (BEFORE_HEAD_ERRORS, BEFORE_HEAD_EXACT, BEFORE_HEAD_JOINT),
        "strict": (STRICT_HEAD_ERRORS, STRICT_HEAD_EXACT, STRICT_HEAD_JOINT),
        "true": (TRUE_HEAD_ERRORS, TRUE_HEAD_EXACT, TRUE_HEAD_JOINT),
    }
    for name, expected in gates.items():
        got = (heads[name]["locked_errors"], heads[name]["exact"], heads[name]["joint_exact"])
        if got != expected:
            raise ValueError(f"the {name} head does not reproduce {expected}: {got}")
    for sample in GROUP:
        if heads["strict"]["per_board"][sample] != GROUP_HEAD[sample]:
            raise ValueError(f"{sample}: strict head per-board differs from r3")
        if heads["true"]["per_board"][sample] != GROUP_TRUE_HEAD[sample]:
            raise ValueError(f"{sample}: true head per-board differs from r3")

    # --- the 23 px group and its controls ------------------------------------------------------
    group = [sample for sample in order if (recipes[sample].get("layout") or {}).get("cell_size") == 23]
    if set(group) != set(GROUP):
        raise ValueError(f"the 23 px group is not the four registered boards: {group}")
    group_cells = sum(len(board_indices[sample]) for sample in group)
    group_locked = sum(int(locked_flags[index]) for sample in group for index in board_indices[sample])
    if group_cells != sum(GROUP_CELLS.values()) or group_locked != 5:
        raise ValueError(f"the 23 px group is not 711 cells / 5 locked: {group_cells}/{group_locked}")
    group_stage_features_equal = {
        sample: bool(np.array_equal(stage_features[sample], strict_features[sample])) for sample in group}
    if not all(group_stage_features_equal.values()):
        raise ValueError("a 23 px board's strict snap changed its features; the group is not unchanged")

    truth_lattices = {sample: Lattice(*targets[sample]) for sample in order}
    board_rows = []
    for sample in group:
        stage, strict, true = stage_lattices[sample], strict_lattices[sample], truth_lattices[sample]
        u_t, v_t = np.asarray(true.u, dtype=float), np.asarray(true.v, dtype=float)
        u_s, v_s = np.asarray(stage["u"], dtype=float), np.asarray(stage["v"], dtype=float)
        fit = stage.get("fit", {})
        board_rows.append({
            "sample_id": sample, "group_id": groups[sample],
            "cells": len(board_indices[sample]), "locked": int(sum(locked_flags[i] for i in board_indices[sample])),
            "active": int(sum(active_flags[i] for i in board_indices[sample])),
            "ghost": int(sum(ghost_flags[i] for i in board_indices[sample])),
            "recipe_cell_size": (recipes[sample].get("layout") or {}).get("cell_size"),
            "detected": {"origin": boards[sample].get("origin"), "u": boards[sample].get("u"),
                         "v": boards[sample].get("v"), "frame": boards[sample].get("frame"),
                         "source": boards[sample].get("source")},
            "refined": ({"origin": refined[sample].get("origin"), "u": refined[sample].get("u"),
                         "v": refined[sample].get("v")} if refined.get(sample) else None),
            "anchored": {"origin": stage.get("origin"), "u": stage.get("u"), "v": stage.get("v"),
                         "frame": stage.get("frame")},
            "stage_lattice": {"origin": stage.get("origin"), "u": stage.get("u"), "v": stage.get("v")},
            "true_lattice": {"origin": list(true.origin), "u": list(true.u), "v": list(true.v)},
            "true_pitch": [round(float(np.linalg.norm(u_t)), 6), round(float(np.linalg.norm(v_t)), 6)],
            "stage_pitch": [round(float(np.linalg.norm(u_s)), 6), round(float(np.linalg.norm(v_s)), 6)],
            "stage_basis": basis(stage, true),
            "snap": strict_reports[sample],
            "fit": {"box": fit.get("box"), "x": {k: fit.get("x", {}).get(k) for k in
                                                  ("origin", "pitch", "kept", "shift_pixels")},
                    "y": {k: fit.get("y", {}).get(k) for k in
                          ("origin", "pitch", "kept", "rows_corrected", "shift_pixels")},
                    "floor": fit.get("y", {}).get("floor")},
            "appearance": recipes[sample].get("appearance"),
            "skin": recipes[sample].get("skin"), "density": recipes[sample].get("density"),
            "output_size": (recipes[sample].get("appearance") or {}).get("output_size"),
            "fixed": {name: fixed_summary[name]["per_board"][sample] for name in fixed_summary},
            "head": {name: heads[name]["per_board"][sample] for name in heads},
        })

    # --- per-cell rows -------------------------------------------------------------------------
    true_fp_by_board = {sample: 0 for sample in order}
    for row, index in zip(rows, range(len(rows))):
        if float(fixed_logits["true"][index]) > 0 and not row["locked"]:
            true_fp_by_board[row["sample_id"]] += 1
    cell_rows = []
    for sample in group:
        stage, true = stage_lattices[sample], truth_lattices[sample]
        stage_offsets = basis(stage, true)["per_cell"]
        image_width, image_height = raster(images[sample]).shape[1], raster(images[sample]).shape[0]
        extent = .3*(abs(float(true.u[0]))+abs(float(true.v[1])))
        for index in board_indices[sample]:
            row = rows[index]
            locked = bool(row["locked"])
            strict_pred = float(fixed_logits["strict"][index]) > 0
            true_pred = float(fixed_logits["true"][index]) > 0
            if strict_pred == locked and true_pred == locked:
                continue
            target = row["target"]
            column, line = target % 10, target//10
            centre_true = cell_centre(true, target)
            centre_stage = cell_centre(stage, target)
            feature = true_features[sample][target]
            means = feature[:27].reshape(9, 3).mean(0)
            cell_rows.append({
                "sample_id": sample, "target": target, "column": column, "row": line,
                "locked": locked, "class": CLASS_NAMES[int(y4[index])],
                "active": bool(active_flags[index]), "ghost": bool(ghost_flags[index]),
                "stage_logit": round(float(fixed_logits["stage"][index]), 6),
                "strict_logit": round(float(fixed_logits["strict"][index]), 6),
                "true_logit": round(float(fixed_logits["true"][index]), 6),
                "strict_pred": int(strict_pred), "true_pred": int(true_pred),
                "strict_error": ("FP" if strict_pred and not locked else "FN" if locked and not strict_pred else None),
                "true_error": ("FP" if true_pred and not locked else "FN" if locked and not true_pred else None),
                "head_stage": int(heads["stage"]["prediction"][index]),
                "head_strict": int(heads["strict"]["prediction"][index]),
                "head_true": int(heads["true"]["prediction"][index]),
                "stage_offset_cells": stage_offsets[target],
                "centre_true": [round(float(value), 6) for value in centre_true],
                "centre_stage": [round(float(value), 6) for value in centre_stage],
                "patch_true": patch_bounds(centre_true, extent, image_width, image_height),
                "patch_stage": patch_bounds(centre_stage, extent, image_width, image_height),
                "edge_distance_px": round(float(min(centre_true[0], centre_true[1],
                                                     image_width-1-centre_true[0],
                                                     image_height-1-centre_true[1])), 6),
                "feature_mean_rgb": [round(float(value), 6) for value in means],
                "feature_std_rgb": [round(float(value), 6) for value in feature[27:]],
                "appearance": recipes[sample].get("appearance"),
                "skin": recipes[sample].get("skin"), "density": recipes[sample].get("density"),
            })
    strict_rows = [row for row in cell_rows if row["strict_error"]]
    true_rows = [row for row in cell_rows if row["true_error"]]
    if len(strict_rows) != STRICT_FIXED_ERRORS or len(true_rows) != sum(GROUP_TRUE_FIXED.values()):
        raise ValueError(f"the per-cell rows are not 7 strict / 9 true: {len(strict_rows)}/{len(true_rows)}")
    strict_fp_classes = Counter(row["class"] for row in strict_rows if row["strict_error"] == "FP")
    strict_fn_classes = Counter(row["class"] for row in strict_rows if row["strict_error"] == "FN")
    same_cells = sum(1 for row in strict_rows if row["true_error"])
    true_fp_group = sum(true_fp_by_board[sample] for sample in group)

    # --- the candidate threshold ---------------------------------------------------------------
    per_board_logits = {sample: [float(fixed_logits["strict"][index]) for index in board_indices[sample]]
                        for sample in group}
    per_board_labels = {sample: [bool(rows[index]["locked"]) for index in board_indices[sample]]
                        for sample in group}
    all_group_logits = np.concatenate([per_board_logits[sample] for sample in group])
    low = float(np.floor((all_group_logits.min()-0.1)/THRESHOLD_STEP)*THRESHOLD_STEP)
    high = float(np.ceil((all_group_logits.max()+0.1)/THRESHOLD_STEP)*THRESHOLD_STEP)
    grid = tuple(round(low+THRESHOLD_STEP*k, 6) for k in range(int(round((high-low)/THRESHOLD_STEP))+1))

    def errors_at(sample, threshold):
        return int(sum((logit > threshold) != label
                       for logit, label in zip(per_board_logits[sample], per_board_labels[sample])))

    targets = [sample for sample in group if GROUP_FIXED[sample] > 0]
    thresholds = {}
    for target in targets:
        others = [sample for sample in group if sample != target]
        scored = sorted((sum(errors_at(sample, threshold) for sample in others), abs(threshold), threshold)
                        for threshold in grid)
        fit_errors, _, threshold = scored[0]
        thresholds[target] = {
            "threshold": threshold, "fit_errors": fit_errors, "fit_boards": others,
            "target_errors_at_new": errors_at(target, threshold),
            "target_errors_at_zero": errors_at(target, 0.0),
            "fit_tie_count": sum(1 for entry in scored if entry[0] == fit_errors),
        }
    candidate_thresholds = {sample: 0.0 for sample in order}
    candidate_thresholds.update({target: thresholds[target]["threshold"] for target in targets})
    candidate_pred = [float(fixed_logits["strict"][index]) > candidate_thresholds[row["sample_id"]]
                      for index, row in enumerate(rows)]
    candidate_per_board = {sample: int(sum(candidate_pred[index] != bool(rows[index]["locked"])
                                           for index in indices))
                           for sample, indices in board_indices.items()}
    candidate_fp = int(sum(1 for index, row in enumerate(rows)
                           if candidate_pred[index] and not row["locked"]))
    candidate_fn = int(sum(1 for index, row in enumerate(rows)
                           if not candidate_pred[index] and row["locked"]))
    candidate_errors = candidate_fp+candidate_fn
    candidate_exact = exact_boards(rows, candidate_pred)
    no_regress = all(candidate_per_board[sample] <= fixed_summary["strict"]["per_board"][sample]
                     for sample in order)
    head_ok = heads["strict"]["locked_errors"] <= STRICT_HEAD_ERRORS
    joint_ok = heads["strict"]["joint_exact"] >= STRICT_HEAD_JOINT
    accepted = bool(candidate_errors < STRICT_FIXED_ERRORS and candidate_exact >= STRICT_FIXED_EXACT
                    and no_regress and head_ok and joint_ok)

    oracle = {}
    for target in targets:
        scored = sorted((errors_at(target, threshold), abs(threshold), threshold) for threshold in grid)
        count, _, threshold = scored[0]
        oracle[target] = {"threshold": threshold, "errors": count,
                          "errors_at_zero": errors_at(target, 0.0),
                          "per_board": {sample: errors_at(sample, threshold) for sample in group}}
    oracle_group = sorted((sum(errors_at(sample, threshold) for sample in group), abs(threshold), threshold)
                          for threshold in grid)[0]
    oracle_group_spec = {"threshold": oracle_group[2], "errors": oracle_group[0],
                         "per_board": {sample: errors_at(sample, oracle_group[2]) for sample in group},
                         "no_regress": all(errors_at(sample, oracle_group[2]) <= GROUP_FIXED[sample]
                                           for sample in group)}
    oracle_all = sorted((sum(errors_at(sample, threshold) for sample in group)
                         + sum(1 for index, row in enumerate(rows) if row["sample_id"] not in group
                               and (float(fixed_logits["strict"][index]) > threshold) != bool(row["locked"])),
                         abs(threshold), threshold) for threshold in grid)[0]
    oracle_all_spec = {"threshold": oracle_all[2], "errors": oracle_all[0],
                       "no_regress": all(errors_at(sample, oracle_all[2]) <= GROUP_FIXED[sample]
                                         for sample in group)}

    # --- the report ----------------------------------------------------------------------------
    group_pitch = {
        sample: {"true_pitch": next(row["true_pitch"] for row in board_rows if row["sample_id"] == sample),
                 "stage_pitch": next(row["stage_pitch"] for row in board_rows if row["sample_id"] == sample),
                 "stage_basis_ratio": next(row["stage_basis"]["pitch_ratio"] for row in board_rows
                                           if row["sample_id"] == sample),
                 "detected_spacing": (boards[sample].get("frame") or {}).get("spacing"),
                 "stage_offset": next(row["stage_basis"]["origin_offset_cells"] for row in board_rows
                                      if row["sample_id"] == sample)}
        for sample in group
    }
    v0, v2 = "training-20261030-v0", "training-20261030-v2"
    v0v2_same_detected = all(boards[v0].get(key) == boards[v2].get(key) for key in ("u", "v"))
    v0v2_same_appearance = (recipes[v0].get("appearance") == recipes[v2].get("appearance"))
    verdict = {
        "candidate": "regime_threshold",
        "before": {"fixed_errors": STRICT_FIXED_ERRORS, "fixed_false_positive": STRICT_FALSE_POSITIVES,
                    "fixed_false_negative": STRICT_FALSE_NEGATIVES, "fixed_exact": STRICT_FIXED_EXACT,
                    "head_errors": STRICT_HEAD_ERRORS, "head_exact": STRICT_HEAD_EXACT,
                    "head_joint": STRICT_HEAD_JOINT},
        "after": {"fixed_errors": candidate_errors, "fixed_false_positive": candidate_fp,
                   "fixed_false_negative": candidate_fn, "fixed_exact": candidate_exact,
                   "head_errors": heads["strict"]["locked_errors"],
                   "head_exact": heads["strict"]["exact"],
                   "head_joint": heads["strict"]["joint_exact"]},
        "thresholds": thresholds, "per_board_delta": {
            sample: candidate_per_board[sample]-fixed_summary["strict"]["per_board"][sample]
            for sample in order if candidate_per_board[sample] != fixed_summary["strict"]["per_board"][sample]},
        "no_regress": no_regress, "accepted": accepted, "kill": not accepted,
        "fp_classes": dict(strict_fp_classes), "fn_classes": dict(strict_fn_classes),
        "same_cells": same_cells, "strict_errors": len(strict_rows), "true_errors": len(true_rows),
        "true_fp_group": true_fp_group, "true_fp_total": FALSE_POSITIVES,
        "group_true_fixed": GROUP_TRUE_FIXED, "group_true_head": GROUP_TRUE_HEAD,
        "v0v2_same_detected": v0v2_same_detected, "v0v2_same_appearance": v0v2_same_appearance,
        "group_stage_features_equal": group_stage_features_equal,
        "head_stage_group": {sample: heads["stage"]["per_board"][sample] for sample in group},
        "head_strict_group": {sample: heads["strict"]["per_board"][sample] for sample in group},
        "head_true_group": {sample: heads["true"]["per_board"][sample] for sample in group},
        "fixed_stage_group": {sample: fixed_summary["stage"]["per_board"][sample] for sample in group},
        "fixed_strict_group": {sample: fixed_summary["strict"]["per_board"][sample] for sample in group},
        "fixed_true_group": {sample: fixed_summary["true"]["per_board"][sample] for sample in group},
        "rule": ("accepted iff fixed < 7, exact >= 25/28, head <= 8, joint >= 21/28 and no board's "
                 "fixed errors increase"),
        "plain": (f"threshold candidate: fixed {STRICT_FIXED_ERRORS} -> {candidate_errors}, "
                  f"exact {STRICT_FIXED_EXACT} -> {candidate_exact}, head "
                  f"{STRICT_HEAD_ERRORS}/{STRICT_HEAD_EXACT}/{STRICT_HEAD_JOINT} unchanged; "
                  f"{'accepted' if accepted else 'killed'}"),
    }
    report = {
        "status": "passed",
        "instrument": "regime-audit",
        "question": ("What are the strict floor-snap fixed read's seven residual errors on the 23 px "
                     "boards, do they persist as the same cells at the true basis, and can a "
                     "leave-one-board-out threshold reduce them without a regression?"),
        "scope": ("Read-only. The r3 population, folds, ancestry groups, fixed read and declared "
                  "4-class uniform head; the 23 px group and all 28 boards for the regression rule. "
                  "The threshold candidate is an instrument calibration, not a new head or feature."),
        "provenance": {"pixel_ceiling": args.pixel_ceiling, "sweep": args.sweep, "run": sweep["run"],
                       "reference_population": args.reference, "stage_geometry": args.stage,
                       "weights_sha256": ceiling["weights_sha256"],
                       "sources": {name: digest(ROOT/name) for name in SOURCES}},
        "population": {"fixed_cells": len(rows), "boards": len(order), "groups": groups,
                       "active_cells": int(active_flags.sum()), "ghost_cells": int(ghost_layer.sum()),
                       "locked_cells": int(locked_flags.sum()), "group": list(group),
                       "group_cells": group_cells, "group_locked": group_locked},
        "reproduction": {"features_match": int(sum(hashes.values())),
                         "fixed_logit_max_abs_difference": reproduction,
                         "fixed_true_operating": fixed_true, "stage_mean_displacement": stage_mean,
                         "fixed_stage": {"errors": fixed_summary["stage"]["errors"],
                                         "exact": fixed_summary["stage"]["exact"]},
                         "fixed_strict": {"errors": fixed_summary["strict"]["errors"],
                                          "exact": fixed_summary["strict"]["exact"]},
                         "fixed_true": {"errors": fixed_summary["true"]["errors"],
                                        "exact": fixed_summary["true"]["exact"]},
                         "head_stage": {k: heads["stage"][k] for k in
                                        ("locked_errors", "exact", "joint_exact")},
                         "head_strict": {k: heads["strict"][k] for k in
                                         ("locked_errors", "exact", "joint_exact")},
                         "head_true": {k: heads["true"][k] for k in
                                       ("locked_errors", "exact", "joint_exact")}},
        "pitch": group_pitch, "v0v2_same_detected": v0v2_same_detected,
        "v0v2_same_appearance": v0v2_same_appearance,
        "boards": board_rows, "cells": cell_rows,
        "candidate": {"thresholds": thresholds, "per_board": candidate_per_board,
                      "fixed_errors": candidate_errors, "fixed_exact": candidate_exact,
                      "false_positive": candidate_fp, "false_negative": candidate_fn,
                      "no_regress": no_regress, "accepted": accepted, "kill": not accepted,
                      "oracle": oracle, "oracle_group": oracle_group_spec,
                      "oracle_all": oracle_all_spec},
        "verdict": verdict,
        "limits": ["the threshold candidate is one calibration; no new head, feature or label",
                   "the 23 px group is four boards / 711 anchored cells; the exact control is one board",
                   "the true basis is the board's own lattice, not a shipped reader",
                   "the fixed read and the head are the r3 versions; the head is not refit",
                   "the 23 px recipe cell is 23; the prepared raster's true cell is 17.42 or 16.52 px"],
        "elapsed_seconds": time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"population": report["population"], "reproduction": report["reproduction"],
                      "pitch": group_pitch, "boards": board_rows, "cells": cell_rows,
                      "candidate": report["candidate"], "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()
