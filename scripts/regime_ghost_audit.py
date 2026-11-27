"""EXP-068: per-cell frame admission from the combined ghost-shadow and ink head.

The three mechanisms already refused for the residual cells all read the cell's own patch. This
instrument tests a genuinely new statistic: the column below the cell, where the corpus draws the
active piece's hard-drop ghost as a reduced-alpha tint of the piece's colour beyond a paper gap.
The statistics are `scripts/regime_ghost_shadow.py`'s eight column features, and the head is the
same committed family (one linear 3-class softmax over `empty / locked / active`, ghost scored as
empty, uniform weights, leave-one-ancestry-group out), so the new arm sits beside the old ones.

EXP-066 ran this instrument with the column read *upward*: the board lattice is bottom-first
(`v` points up the image), so its `row+1` profile and its `ghost_row > line` supply test both
looked above the cell (V-301). This run reads the rows strictly below (`row-1 .. 0`) and counts a
ghost at `ghost_row < line`, which is the side the corpus draws the ghost on: the active piece
spawns at the top and its hard-drop ghost sits at the landing, below it.

Every earlier number is gated before this arm's verdict: the r3/r4 fixed read (`3` / `26`), the
EXP-064 ink control (`5` admitted, fixed `2`, exact `27`) and the EXP-065 layer arms
(`4` / `4` / `25` for `layer_only`, `3` / `3` / `26` for `layer_and_ink`, `11` / `22` for the
`board_both` head). The run also counts what the population could supply - how many anchored
active cells have a ghost strictly below them and a paper gap under them - because a mechanism
whose precondition is absent is a different finding from one that reads and fails.

The admission rule is the pre-registered one in `scripts/regime_ghost_shadow.py`: strict patch
background, granted patch filled (EXP-064's committed ink bounds), and the held-out ghost head's
granted-frame class `locked`.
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
from joint_layer_read import Lattice, fit_head, joint_predictions  # noqa: E402
from floor_snap import floor_snap  # noqa: E402
from stage_basis_audit import basis, displacement, errors, exact_boards, lock_errors  # noqa: E402
from regime_threshold import (apply_thresholds, errors_at, oracle_threshold,  # noqa: E402
                              select_thresholds, threshold_grid)
from regime_tie_threshold import select_thresholds_far  # noqa: E402
from box_search import score_box  # noqa: E402
from regime_cell_admission import admit, evidence, ink_evidence, paper_colour  # noqa: E402
from regime_layer_head import CLASSES, admit_row, board_vector  # noqa: E402
from regime_ghost_shadow import (FEATURES, column_profile, feature_vector,  # noqa: E402
                                 shadow_features)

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
R4_FIXED_ERRORS, R4_FIXED_EXACT = 3, 26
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
CLASS_NAMES = {0: "empty", 1: "locked", 2: "active", 3: "ghost"}
PRIMARY_ARM = "board_both"
#: EXP-068 promotes the combined arm to primary; the ghost-only arm is reported beside it.
GHOST_PRIMARY_ARM = "ghost_ink"
LAYER_ARMS = ("raw_both", "board_both", "board_granted")
SOURCES = ("scripts/regime_ghost_audit.py", "scripts/regime_ghost_shadow.py",
           "scripts/regime_layer_audit.py", "scripts/regime_layer_head.py",
           "scripts/regime_cell_admission.py",
           "scripts/regime_threshold.py",
           "scripts/regime_tie_threshold.py", "scripts/box_search.py", "scripts/floor_snap.py",
           "scripts/stage_basis_audit.py",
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

    # --- the candidate threshold (committed module) -------------------------------------------
    all_board_logits = {sample: [float(fixed_logits["strict"][index]) for index in board_indices[sample]]
                        for sample in order}
    all_board_labels = {sample: [bool(rows[index]["locked"]) for index in board_indices[sample]]
                        for sample in order}
    per_board_logits = {sample: all_board_logits[sample] for sample in group}
    per_board_labels = {sample: all_board_labels[sample] for sample in group}
    all_group_logits = np.concatenate([per_board_logits[sample] for sample in group])
    targets = [sample for sample in group if GROUP_FIXED[sample] > 0]
    # the r3 baseline: the committed closest-to-zero tie-break, retained as the before-read
    thresholds = select_thresholds(per_board_logits, per_board_labels, targets)
    candidate_thresholds = {sample: 0.0 for sample in order}
    candidate_thresholds.update({target: thresholds[target]["threshold"] for target in targets})
    candidate_block = apply_thresholds(candidate_thresholds, all_board_logits, all_board_labels)
    candidate_per_board = candidate_block["per_board"]
    candidate_fp = candidate_block["false_positive"]
    candidate_fn = candidate_block["false_negative"]
    candidate_errors = candidate_block["errors"]
    candidate_exact = candidate_block["exact"]
    if (candidate_errors, candidate_exact) != (STRICT_FIXED_ERRORS-2, STRICT_FIXED_EXACT):
        raise ValueError(f"the r3 candidate does not reproduce 5 / 25: {candidate_errors} / {candidate_exact}")
    r3_thresholds, r3_per_board = thresholds, candidate_per_board
    # the EXP-060 candidate: the same leave-one-board-out fit, tie-broken to the largest threshold
    tie_thresholds = select_thresholds_far(per_board_logits, per_board_labels, targets)
    tie_all = {sample: 0.0 for sample in order}
    tie_all.update({target: tie_thresholds[target]["threshold"] for target in targets})
    tie_block = apply_thresholds(tie_all, all_board_logits, all_board_labels)
    tie_per_board = tie_block["per_board"]
    tie_no_regress = all(tie_per_board[sample] <= candidate_per_board[sample] for sample in order)
    head_ok = heads["strict"]["locked_errors"] <= STRICT_HEAD_ERRORS
    joint_ok = heads["strict"]["joint_exact"] >= STRICT_HEAD_JOINT
    tie_accepted = bool(tie_block["errors"] < candidate_errors
                        and tie_block["exact"] >= STRICT_FIXED_EXACT
                        and tie_no_regress and head_ok and joint_ok)
    no_regress, accepted = tie_no_regress, tie_accepted
    if (tie_block["errors"], tie_block["exact"]) != (R4_FIXED_ERRORS, R4_FIXED_EXACT):
        raise ValueError(f"the far tie-break does not reproduce r4's 3 / 26: "
                         f"{tie_block['errors']} / {tie_block['exact']}")
    r4_delta = {sample: tie_per_board[sample]-candidate_per_board[sample]
                for sample in order if tie_per_board[sample] != candidate_per_board[sample]}
    if sum(r4_delta.values()) != tie_block["errors"]-candidate_errors:
        raise ValueError("the r4 per-board delta does not sum to its own before/after totals")

    # --- EXP-063: per-cell admission from local evidence ------------------------------------------
    admission_rows, differing = [], []
    for sample in order:
        pixels = np.asarray(raster(images[sample]), dtype=np.float64)
        scale = float(pixels.mean(2).std())
        paper = paper_colour(strict_features[sample])
        for index in board_indices[sample]:
            target = rows[index]["target"]
            strict_pred = float(fixed_logits["strict"][index]) > 0
            granted_pred = float(fixed_logits["true"][index]) > 0
            spread = evidence(strict_features[sample][target], true_features[sample][target], scale)
            row = ink_evidence(strict_features[sample][target], true_features[sample][target],
                               paper, scale)
            row["strict_interior_std"] = spread["strict_interior_std"]
            row["granted_interior_std"] = spread["granted_interior_std"]
            row["strict_share"] = spread["strict_share"]
            row["granted_share"] = spread["granted_share"]
            row.update({"sample_id": sample, "target": target,
                        "strict_logit": round(float(fixed_logits["strict"][index]), 6),
                        "granted_logit": round(float(fixed_logits["true"][index]), 6),
                        "locked": int(bool(rows[index]["locked"])),
                        "strict_pred": int(strict_pred), "granted_pred": int(granted_pred)})
            admission_rows.append(row)
            if strict_pred != granted_pred:
                row["outcome"] = ("gain" if (granted_pred == bool(rows[index]["locked"]))
                                  else "loss")
                differing.append(row)
    use_granted = {(row["sample_id"], row["target"]) for row in admission_rows
                   if row["admitted"] and row["strict_pred"] != row["granted_pred"]}
    admission_logits = {sample: [float(fixed_logits["true" if (sample, rows[index]["target"]) in use_granted
                                                     else "strict"][index]) for index in board_indices[sample]]
                        for sample in order}
    admission_block = apply_thresholds(tie_all, admission_logits, all_board_labels)
    admission_per_board = admission_block["per_board"]
    admission_delta = {sample: admission_per_board[sample]-tie_per_board[sample]
                       for sample in order if admission_per_board[sample] != tie_per_board[sample]}
    if sum(admission_delta.values()) != admission_block["errors"]-tie_block["errors"]:
        raise ValueError("the admission per-board delta does not sum to its own totals")
    admission_no_regress = all(admission_per_board[sample] <= tie_per_board[sample] for sample in order)
    admission_accepted = bool(admission_block["errors"] < tie_block["errors"]
                              and admission_per_board["training-20261030-v1"] == 0
                              and admission_block["exact"] >= tie_block["exact"]
                              and admission_no_regress and head_ok and joint_ok)
    admission_counts = {"cells": len(admission_rows), "differing": len(differing),
                        "admitted": len(use_granted),
                        "gain": sum(1 for row in differing if row["outcome"] == "gain"),
                        "loss": sum(1 for row in differing if row["outcome"] == "loss")}

    def separability(values, labels):
        """Best single-threshold accuracy for one feature over the gain/loss cells."""
        pairs = sorted(zip(values, labels))
        best = 0.0
        for cut in range(len(pairs)+1):
            correct = (sum(1 for _, flag in pairs[:cut] if flag == "loss")
                       + sum(1 for _, flag in pairs[cut:] if flag == "gain"))
            best = max(best, correct/len(pairs))
        gains = [value for value, flag in pairs if flag == "gain"]
        losses = [value for value, flag in pairs if flag == "loss"]
        overlap = max(0.0, min(max(gains), max(losses))-max(min(gains), min(losses)))
        return {"gain_min": round(min(gains), 6), "gain_max": round(max(gains), 6),
                "loss_min": round(min(losses), 6), "loss_max": round(max(losses), 6),
                "best_accuracy": round(best, 6),
                "range_overlap": round(float(overlap), 6),
                "separated": bool(best == 1.0)}

    features = {
        "strict_interior_std": [row["strict_interior_std"] for row in differing],
        "granted_interior_std": [row["granted_interior_std"] for row in differing],
        "strict_share": [row["strict_share"] for row in differing],
        "granted_share": [row["granted_share"] for row in differing],
        "strict_ink": [row["strict_ink"] for row in differing],
        "granted_ink": [row["granted_ink"] for row in differing],
        "board_scale": [row["board_scale"] for row in differing],
        "strict_logit": [row["strict_logit"] for row in differing],
        "granted_logit": [row["granted_logit"] for row in differing],
    }
    outcomes = [row["outcome"] for row in differing]
    separability_table = {name: separability(values, outcomes) for name, values in features.items()}
    admission_summary = {
        "rule": ("admit the granted-frame read for a cell iff its strict patch is background "
                 "(ink <= 0.15 board std) and its granted patch is filled (ink >= 0.35 board std); "
                 "accepted iff fixed < 3, -v1 at 0, exact >= 26, no board regresses, head <= 8, joint >= 21"),
        "thresholds": {"empty_ink_share": 0.15, "filled_ink_share": 0.35},
        "counts": admission_counts,
        "errors": admission_block["errors"], "exact": admission_block["exact"],
        "false_positive": admission_block["false_positive"],
        "false_negative": admission_block["false_negative"],
        "per_board": admission_per_board, "delta": admission_delta,
        "no_regress": admission_no_regress, "accepted": admission_accepted,
        "kill": not admission_accepted,
        "prediction": {
            "registered": {"fixed_errors": 1, "v1": 0, "v0": 0, "v2": 0, "v35": 1,
                           "exact": 27, "no_regress": True},
            "measured": {"fixed_errors": admission_block["errors"],
                         "v1": admission_per_board["training-20261030-v1"],
                         "v0": admission_per_board["training-20261030-v0"],
                         "v2": admission_per_board["training-20261030-v2"],
                         "v35": admission_per_board["training-20261035-v2"],
                         "exact": admission_block["exact"],
                         "no_regress": admission_no_regress},
            "misses": [name for name, hit in
                       (("fixed_errors", admission_block["errors"] == 1),
                        ("v1", admission_per_board["training-20261030-v1"] == 0),
                        ("v0", admission_per_board["training-20261030-v0"] == 0),
                        ("v2", admission_per_board["training-20261030-v2"] == 0),
                        ("v35", admission_per_board["training-20261035-v2"] == 1),
                        ("exact", admission_block["exact"] == 27),
                        ("no_regress", admission_no_regress))
                       if not hit]},
        "group": {sample: admission_per_board[sample] for sample in group},
        "separability": separability_table,
        "gain_cells": [{"sample_id": row["sample_id"], "target": row["target"],
                        "strict_ink": row["strict_ink"], "granted_ink": row["granted_ink"],
                        "strict_share": row["strict_share"], "admitted": row["admitted"],
                        "strict_logit": row["strict_logit"], "granted_logit": row["granted_logit"]}
                       for row in differing if row["outcome"] == "gain"],
        "loss_cells": [{"sample_id": row["sample_id"], "target": row["target"],
                        "strict_ink": row["strict_ink"], "granted_ink": row["granted_ink"],
                        "strict_share": row["strict_share"], "admitted": row["admitted"],
                        "strict_logit": row["strict_logit"], "granted_logit": row["granted_logit"]}
                      for row in differing if row["outcome"] == "loss"],
    }

    # --- EXP-065: the learned locked-vs-active head, and the admission it licenses ----------------
    control_ink = {"errors": admission_block["errors"], "exact": admission_block["exact"],
                   "per_board": admission_per_board, "no_regress": admission_no_regress}
    if (control_ink["errors"], control_ink["exact"]) != (2, 27):
        raise ValueError("the EXP-064 ink control does not reproduce r11's 2 / 27: "
                         f"{control_ink['errors']} / {control_ink['exact']}")
    if admission_per_board["training-20261035-v2"] != 2:
        raise ValueError("the EXP-064 ink control does not reproduce r11's v35 regression")

    papers = {sample: paper_colour(strict_features[sample]) for sample in order}
    scales = {sample: float(np.asarray(raster(images[sample]), dtype=np.float64).mean(2).std())
              for sample in order}
    y3 = np.where(active_flags, 2, np.where(locked_flags, 1, 0))
    raw_both, board_both, board_granted = [], [], []
    for row in rows:
        sample, target = row["sample_id"], row["target"]
        strict_value = np.asarray(strict_features[sample][target], dtype=float)
        granted_value = np.asarray(true_features[sample][target], dtype=float)
        raw_both.append(np.concatenate([strict_value, granted_value]))
        board_both.append(np.concatenate([
            board_vector(strict_value, papers[sample], scales[sample])[0],
            board_vector(granted_value, papers[sample], scales[sample])[0]]))
        board_granted.append(board_vector(granted_value, papers[sample], scales[sample])[0])
    layer_arms = {"raw_both": np.vstack(raw_both), "board_both": np.vstack(board_both),
                  "board_granted": np.vstack(board_granted)}

    def layer_logits(matrix):
        """Leave-one-ancestry-group-out class logits from the committed head family."""
        values = np.zeros((len(matrix), len(CLASSES)))
        for group_name in sorted(set(fixed_groups.tolist())):
            train, test = fixed_groups != group_name, fixed_groups == group_name
            mean, spread = matrix[train].mean(0), matrix[train].std(0)
            spread[spread < 1e-9] = 1.
            train_x = np.clip((matrix[train]-mean)/spread, -8., 8.)
            test_x = np.clip((matrix[test]-mean)/spread, -8., 8.)
            model, _ = fit_head(torch, train_x, y3[train], np.ones(len(CLASSES)), len(CLASSES))
            with torch.no_grad():
                values[test] = model(torch.tensor(test_x, dtype=torch.float32)).numpy()
        return values

    def softmax(values):
        shifted = np.exp(np.asarray(values, dtype=float)-np.max(values))
        return shifted/shifted.sum()

    layer = {}
    for arm_name, matrix in layer_arms.items():
        values = layer_logits(matrix)
        prediction = values.argmax(1)
        block = errors([value == 1 for value in prediction], [row["locked"] for row in rows])
        layer[arm_name] = {
            "locked_errors": block["false_positive"]+block["false_negative"],
            "false_positive": block["false_positive"], "false_negative": block["false_negative"],
            "exact": exact_boards(rows, [value == 1 for value in prediction]),
            "recall": {name: {"cells": int((y3 == position).sum()),
                              "recall": (round(float((prediction[y3 == position] == position).mean()), 6)
                                         if (y3 == position).any() else None)}
                       for position, name in enumerate(CLASSES)},
            "prediction": prediction, "logits": values}
    primary = layer[PRIMARY_ARM]

    admission_rows, differing = [], []
    for sample in order:
        for index in board_indices[sample]:
            target = rows[index]["target"]
            strict_pred = float(fixed_logits["strict"][index]) > 0
            granted_pred = float(fixed_logits["true"][index]) > 0
            spread = evidence(strict_features[sample][target], true_features[sample][target],
                              scales[sample])
            row = ink_evidence(strict_features[sample][target], true_features[sample][target],
                               papers[sample], scales[sample])
            row["strict_interior_std"] = spread["strict_interior_std"]
            row["granted_interior_std"] = spread["granted_interior_std"]
            row["strict_share"] = spread["strict_share"]
            row["granted_share"] = spread["granted_share"]
            probabilities = softmax(primary["logits"][index])
            policy = {name: CLASSES[int(value["prediction"][index])] for name, value in layer.items()}
            row.update({"sample_id": sample, "target": target,
                        "strict_logit": round(float(fixed_logits["strict"][index]), 6),
                        "granted_logit": round(float(fixed_logits["true"][index]), 6),
                        "locked": int(bool(rows[index]["locked"])),
                        "class": CLASS_NAMES[int(y3[index])],
                        "strict_pred": int(strict_pred), "granted_pred": int(granted_pred),
                        "layer": policy[PRIMARY_ARM],
                        "layer_probability": {name: round(float(probabilities[position]), 6)
                                              for position, name in enumerate(CLASSES)},
                        "layer_policy": policy, "ink_admitted": bool(row["admitted"])})
            row["admitted"] = admit_row(row)
            admission_rows.append(row)
            if strict_pred != granted_pred:
                row["outcome"] = ("gain" if (granted_pred == bool(rows[index]["locked"]))
                                  else "loss")
                differing.append(row)

    def granted_keys(predicate):
        return {(row["sample_id"], row["target"]) for row in admission_rows
                if row["strict_pred"] != row["granted_pred"] and predicate(row)}

    def read_with(keys, frame="true"):
        logits = {sample: [float(fixed_logits[frame if (sample, rows[index]["target"]) in keys
                                         else "strict"][index]) for index in board_indices[sample]]
                  for sample in order}
        return logits, apply_thresholds(tie_all, logits, all_board_labels)

    controls = {}
    for name, predicate in (
            ("ink_only", lambda row: bool(row["ink_admitted"])),
            ("layer_only", lambda row: row["layer"] == "locked"),
            ("layer_and_ink", lambda row: bool(row["ink_admitted"]) and row["layer"] == "locked")):
        keys = granted_keys(predicate)
        _, block = read_with(keys)
        controls[name] = {"admitted": len(keys), "errors": block["errors"], "exact": block["exact"],
                          "false_positive": block["false_positive"],
                          "false_negative": block["false_negative"],
                          "per_board": block["per_board"]}

    sensitivity = {}
    for arm_name in layer:
        keys = granted_keys(lambda row, name=arm_name: bool(row["ink_admitted"])
                            and row["layer_policy"][name] == "locked")
        _, block = read_with(keys)
        sensitivity[arm_name] = {"admitted": len(keys), "errors": block["errors"],
                                 "exact": block["exact"],
                                 "v1": block["per_board"]["training-20261030-v1"],
                                 "v35": block["per_board"]["training-20261035-v2"]}

    use_granted = granted_keys(lambda row: bool(row["admitted"]))
    admission_logits, admission_block = read_with(use_granted)
    admission_per_board = admission_block["per_board"]
    admission_delta = {sample: admission_per_board[sample]-tie_per_board[sample]
                       for sample in order if admission_per_board[sample] != tie_per_board[sample]}
    if sum(admission_delta.values()) != admission_block["errors"]-tie_block["errors"]:
        raise ValueError("the layer admission per-board delta does not sum to its own totals")
    admission_no_regress = all(admission_per_board[sample] <= tie_per_board[sample] for sample in order)
    admission_accepted = bool(admission_block["errors"] < tie_block["errors"]
                              and admission_per_board["training-20261030-v1"] == 0
                              and admission_block["exact"] >= tie_block["exact"]
                              and admission_no_regress and head_ok and joint_ok)
    admission_counts = {"cells": len(admission_rows), "differing": len(differing),
                        "admitted": len(use_granted),
                        "gain": sum(1 for row in differing if row["outcome"] == "gain"),
                        "loss": sum(1 for row in differing if row["outcome"] == "loss")}

    disputed = {(row["sample_id"], row["target"]) for row in differing}
    board_layer = {}
    for sample in order:
        indices = board_indices[sample]
        truth = np.asarray([int(y3[index]) for index in indices])
        if not (truth == 1).any() or not (truth == 2).any():
            board_layer[sample] = {"cells": len(indices),
                                   "occupied": int(((truth == 1) | (truth == 2)).sum()),
                                   "locked": int((truth == 1).sum()),
                                   "active": int((truth == 2).sum()), "scored": 0,
                                   "accuracy": None, "active_recall": None,
                                   "locked_recall": None, "disputed_calls": [],
                                   "reason": "one class absent on this board"}
            continue
        values = layer_arms[PRIMARY_ARM][indices]
        mean, spread = values.mean(0), values.std(0)
        spread[spread < 1e-9] = 1.
        z = (values-mean)/spread
        occupied = (truth == 1) | (truth == 2)
        calls, correct, scored, active_correct, locked_correct = [], 0, 0, 0, 0
        for position, index in enumerate(indices):
            if not occupied[position]:
                continue
            other = np.delete(z, position, axis=0)
            other_truth = np.delete(truth, position)
            if not (other_truth == 1).any() or not (other_truth == 2).any():
                continue
            locked_centre = other[other_truth == 1].mean(0)
            active_centre = other[other_truth == 2].mean(0)
            call = 2 if (np.linalg.norm(z[position]-active_centre)
                         < np.linalg.norm(z[position]-locked_centre)) else 1
            scored += 1
            correct += int(call == truth[position])
            active_correct += int(call == 2 and truth[position] == 2)
            locked_correct += int(call == 1 and truth[position] == 1)
            if (sample, rows[index]["target"]) in disputed:
                calls.append({"target": rows[index]["target"],
                              "truth": CLASSES[int(truth[position])], "call": CLASSES[int(call)]})
        too_small = scored < 2 or not (truth == 1).any() or not (truth == 2).any()
        board_layer[sample] = {
            "cells": len(indices), "occupied": int(occupied.sum()),
            "locked": int((truth == 1).sum()), "active": int((truth == 2).sum()),
            "scored": scored,
            "accuracy": (None if too_small else round(correct/scored, 6)),
            "active_recall": (None if too_small else round(active_correct/int((truth == 2).sum()), 6)),
            "locked_recall": (None if too_small else round(locked_correct/int((truth == 1).sum()), 6)),
            "disputed_calls": calls}

    features = {
        "strict_ink": [row["strict_ink"] for row in differing],
        "granted_ink": [row["granted_ink"] for row in differing],
        "strict_interior_std": [row["strict_interior_std"] for row in differing],
        "granted_interior_std": [row["granted_interior_std"] for row in differing],
        "strict_share": [row["strict_share"] for row in differing],
        "granted_share": [row["granted_share"] for row in differing],
        "board_scale": [row["board_scale"] for row in differing],
        "strict_logit": [row["strict_logit"] for row in differing],
        "granted_logit": [row["granted_logit"] for row in differing],
        "layer_locked_probability": [row["layer_probability"]["locked"] for row in differing],
        "layer_active_probability": [row["layer_probability"]["active"] for row in differing],
    }
    outcomes = [row["outcome"] for row in differing]
    separability_table = {name: separability(values, outcomes) for name, values in features.items()}
    admission_summary = {
        "rule": ("admit the granted-frame read for a cell iff its strict patch is background "
                 "(ink <= 0.15 board std), its granted patch is filled (ink >= 0.35), and the "
                 "leave-one-group-out 3-class layer head's granted-frame argmax is locked; "
                 "accepted iff fixed < 3, -v1 at 0, exact >= 26, no board regresses, head <= 8 "
                 "and joint >= 21"),
        "thresholds": {"empty_ink_share": 0.15, "filled_ink_share": 0.35,
                       "primary_arm": PRIMARY_ARM, "class_crossing": 0.0},
        "counts": admission_counts,
        "errors": admission_block["errors"], "exact": admission_block["exact"],
        "false_positive": admission_block["false_positive"],
        "false_negative": admission_block["false_negative"],
        "per_board": admission_per_board, "delta": admission_delta,
        "no_regress": admission_no_regress, "accepted": admission_accepted,
        "kill": not admission_accepted,
        "prediction": {
            "registered": {"fixed_errors": 1, "v1": 0, "v0": 0, "v2": 0, "v35": 1,
                           "exact": 27, "no_regress": True},
            "measured": {"fixed_errors": admission_block["errors"],
                         "v1": admission_per_board["training-20261030-v1"],
                         "v0": admission_per_board["training-20261030-v0"],
                         "v2": admission_per_board["training-20261030-v2"],
                         "v35": admission_per_board["training-20261035-v2"],
                         "exact": admission_block["exact"],
                         "no_regress": admission_no_regress},
            "misses": [name for name, hit in
                       (("fixed_errors", admission_block["errors"] == 1),
                        ("v1", admission_per_board["training-20261030-v1"] == 0),
                        ("v0", admission_per_board["training-20261030-v0"] == 0),
                        ("v2", admission_per_board["training-20261030-v2"] == 0),
                        ("v35", admission_per_board["training-20261035-v2"] == 1),
                        ("exact", admission_block["exact"] == 27),
                        ("no_regress", admission_no_regress))
                       if not hit]},
        "group": {sample: admission_per_board[sample] for sample in group},
        "arms": {name: {key: value[key] for key in ("locked_errors", "false_positive",
                                                   "false_negative", "exact", "recall")}
                 for name, value in layer.items()},
        "controls": controls, "sensitivity": sensitivity, "board_layer": board_layer,
        "ink_control": control_ink,
        "separability": separability_table,
        "gain_cells": [{"sample_id": row["sample_id"], "target": row["target"],
                        "strict_ink": row["strict_ink"], "granted_ink": row["granted_ink"],
                        "layer": row["layer"], "layer_probability": row["layer_probability"],
                        "layer_policy": row["layer_policy"], "ink_admitted": row["ink_admitted"],
                        "admitted": row["admitted"]}
                       for row in differing if row["outcome"] == "gain"],
        "loss_cells": [{"sample_id": row["sample_id"], "target": row["target"],
                        "strict_ink": row["strict_ink"], "granted_ink": row["granted_ink"],
                        "layer": row["layer"], "layer_probability": row["layer_probability"],
                        "layer_policy": row["layer_policy"], "ink_admitted": row["ink_admitted"],
                        "admitted": row["admitted"]}
                       for row in differing if row["outcome"] == "loss"],
    }
    # --- EXP-066: the ghost shadow under the active piece, a new column statistic ----------------
    r14_gates = {"ink_only": (5, 2, 27), "layer_only": (4, 4, 25),
                 "layer_and_ink": (3, 3, 26)}
    for gate_name, expected in r14_gates.items():
        control = controls[gate_name]
        if (control["admitted"], control["errors"], control["exact"]) != expected:
            raise ValueError(f"the {gate_name} control does not reproduce r14's {expected}: "
                             f"{(control['admitted'], control['errors'], control['exact'])}")
    if (layer[PRIMARY_ARM]["locked_errors"], layer[PRIMARY_ARM]["exact"]) != (11, 22):
        raise ValueError("the primary layer head does not reproduce r14's 11 / 22")

    rasters = {sample: np.asarray(raster(images[sample]), dtype=np.float64) for sample in order}
    profiles = {}

    def profile(sample, column):
        key = (sample, column)
        if key not in profiles:
            lattice = truth_lattices[sample]
            profiles[key] = column_profile(rasters[sample], papers[sample], scales[sample],
                                           lattice.origin, lattice.u, lattice.v, column)
        return profiles[key]

    ghost_records, ghost_matrix = [], []
    for row in rows:
        sample, target = row["sample_id"], row["target"]
        column, line = target % 10, target//10
        means, inks = profile(sample, column)
        record = shadow_features(means[line], inks[line], means, inks, line, papers[sample])
        ghost_records.append(record)
        ghost_matrix.append(feature_vector(record))
    ghost_matrix = np.vstack(ghost_matrix)
    ghost_arms = {
        "ghost": ghost_matrix,
        "ghost_ink": np.column_stack([
            ghost_matrix,
            np.array([row["strict_ink"] for row in admission_rows]),
            np.array([row["granted_ink"] for row in admission_rows])]),
    }

    ghost_head = {}
    for arm_name, matrix in ghost_arms.items():
        values = layer_logits(matrix)
        prediction = values.argmax(1)
        block = errors([value == 1 for value in prediction], [row["locked"] for row in rows])
        ghost_head[arm_name] = {
            "locked_errors": block["false_positive"]+block["false_negative"],
            "false_positive": block["false_positive"], "false_negative": block["false_negative"],
            "exact": exact_boards(rows, [value == 1 for value in prediction]),
            "recall": {name: {"cells": int((y3 == position).sum()),
                              "recall": (round(float((prediction[y3 == position] == position).mean()), 6)
                                         if (y3 == position).any() else None)}
                       for position, name in enumerate(CLASSES)},
            "prediction": prediction, "logits": values}
    ghost_primary = ghost_head[GHOST_PRIMARY_ARM]

    for index, row in enumerate(admission_rows):
        if row["sample_id"] != rows[index]["sample_id"] or row["target"] != rows[index]["target"]:
            raise ValueError("the admission rows and the fixed population are out of step")
        probabilities = softmax(ghost_primary["logits"][index])
        row["ghost"] = CLASSES[int(ghost_primary["prediction"][index])]
        row["ghost_policy"] = {name: CLASSES[int(value["prediction"][index])]
                               for name, value in ghost_head.items()}
        row["ghost_probability"] = {name: round(float(probabilities[position]), 6)
                                    for position, name in enumerate(CLASSES)}
        row["ghost_admitted"] = admit_row({"strict_empty": row["strict_empty"],
                                           "granted_filled": row["granted_filled"],
                                           "layer": row["ghost"]})

    ghost_controls = {}
    for name, predicate in (
            ("ghost_only", lambda row: row["ghost"] == "locked"),
            ("ghost_and_ink", lambda row: bool(row["ink_admitted"]) and row["ghost"] == "locked")):
        keys = granted_keys(predicate)
        _, block = read_with(keys)
        ghost_controls[name] = {"admitted": len(keys), "errors": block["errors"],
                                "exact": block["exact"],
                                "false_positive": block["false_positive"],
                                "false_negative": block["false_negative"],
                                "per_board": block["per_board"]}
    ghost_sensitivity = {}
    for arm_name in ghost_head:
        keys = granted_keys(lambda row, name=arm_name: bool(row["ink_admitted"])
                            and row["ghost_policy"][name] == "locked")
        _, block = read_with(keys)
        ghost_sensitivity[arm_name] = {
            "admitted": len(keys), "errors": block["errors"], "exact": block["exact"],
            "v1": block["per_board"]["training-20261030-v1"],
            "v35": block["per_board"]["training-20261035-v2"]}

    ghost_use = granted_keys(lambda row: bool(row["ghost_admitted"]))
    _, ghost_block = read_with(ghost_use)
    ghost_per_board = ghost_block["per_board"]
    ghost_delta = {sample: ghost_per_board[sample]-tie_per_board[sample]
                   for sample in order if ghost_per_board[sample] != tie_per_board[sample]}
    if sum(ghost_delta.values()) != ghost_block["errors"]-tie_block["errors"]:
        raise ValueError("the ghost admission per-board delta does not sum to its own totals")
    ghost_no_regress = all(ghost_per_board[sample] <= tie_per_board[sample] for sample in order)
    ghost_accepted = bool(ghost_block["errors"] < tie_block["errors"]
                          and ghost_per_board["training-20261030-v1"] == 0
                          and ghost_block["exact"] >= tie_block["exact"]
                          and ghost_no_regress and head_ok and joint_ok)

    supply_rows = []
    for sample in order:
        for index in board_indices[sample]:
            if not active_flags[index]:
                continue
            target = rows[index]["target"]
            column, line = target % 10, target//10
            heights = sorted(line-ghost_row for ghost_column, ghost_row in ghost_cells[sample]
                             if ghost_column == column and ghost_row < line)
            record = ghost_records[index]
            supply_rows.append({
                "sample_id": sample, "target": target, "column": column, "row": line,
                "ghost_in_column_below": heights,
                "ghost_board": bool(states[sample].ghost.status == "observed"),
                "fall_distance": heights[0] if heights else None,
                "own_ink": record["own_ink"], "paper_gap": record["paper_gap"],
                "shadow_gap": record["shadow_gap"], "faint_ratio": record["faint_ratio"],
                "shadow_peak": record["shadow_peak"],
                "pixel_paper_below": bool(record["paper_gap"] > 0)})
    with_fall = [row for row in supply_rows if row["fall_distance"]]

    ghost_cell_rows = []
    for row in differing:
        index = next(position for position, candidate in enumerate(admission_rows)
                     if candidate is row)
        record = ghost_records[index]
        ghost_cell_rows.append({
            "sample_id": row["sample_id"], "target": row["target"],
            "class": row["class"], "outcome": row["outcome"],
            "ghost_features": {name: record[name] for name in FEATURES},
            "ghost": row["ghost"], "ghost_policy": row["ghost_policy"],
            "ghost_probability": row["ghost_probability"],
            "ink_admitted": row["ink_admitted"], "ghost_admitted": row["ghost_admitted"]})
    ghost_features_table = {
        name: separability([row["ghost_features"][name] for row in ghost_cell_rows],
                           [row["outcome"] for row in ghost_cell_rows])
        for name in FEATURES}
    def recall_split(drawn):
        """The ghost head's active recall on boards that do or do not draw a ghost."""
        hits = total = 0
        for index, row in enumerate(rows):
            if not active_flags[index]:
                continue
            if (states[row["sample_id"]].ghost.status == "observed") != drawn:
                continue
            total += 1
            hits += int(ghost_primary["prediction"][index] == 2)
        return {"cells": total, "recall": (round(hits/total, 6) if total else None)}

    ghost_summary = {
                "rule": ("admit the granted-frame read for a cell iff its strict patch is background "
                 "(ink <= 0.15), its granted patch is filled (ink >= 0.35) and the held-out "
                 "3-class head over the eight column ghost-shadow statistics plus the two "
                 "committed ink readings reads locked; the ghost-only arm is reported beside "
                 "it; accepted iff fixed < 3, -v1 at 0, exact >= 26, no board regresses, head "
                 "<= 8 and joint >= 21"),
        "features": list(FEATURES),
        "arms": {name: {key: value[key] for key in ("locked_errors", "false_positive",
                                                   "false_negative", "exact", "recall")}
                 for name, value in ghost_head.items()},
        "counts": {"cells": len(admission_rows), "differing": len(differing),
                   "admitted": len(ghost_use),
                   "gain": sum(1 for row in differing if row["outcome"] == "gain"),
                   "loss": sum(1 for row in differing if row["outcome"] == "loss")},
        "errors": ghost_block["errors"], "exact": ghost_block["exact"],
        "false_positive": ghost_block["false_positive"],
        "false_negative": ghost_block["false_negative"],
        "per_board": ghost_per_board, "delta": ghost_delta,
        "no_regress": ghost_no_regress, "accepted": ghost_accepted,
        "kill": not ghost_accepted,
        "prediction": {
            "registered": {"fixed_errors": 1, "v1": 0, "v0": 0, "v2": 0, "v35": 1,
                           "exact": 27, "no_regress": True},
            "measured": {"fixed_errors": ghost_block["errors"],
                         "v1": ghost_per_board["training-20261030-v1"],
                         "v0": ghost_per_board["training-20261030-v0"],
                         "v2": ghost_per_board["training-20261030-v2"],
                         "v35": ghost_per_board["training-20261035-v2"],
                         "exact": ghost_block["exact"],
                         "no_regress": ghost_no_regress},
            "misses": [name for name, hit in
                       (("fixed_errors", ghost_block["errors"] == 1),
                        ("v1", ghost_per_board["training-20261030-v1"] == 0),
                        ("v0", ghost_per_board["training-20261030-v0"] == 0),
                        ("v2", ghost_per_board["training-20261030-v2"] == 0),
                        ("v35", ghost_per_board["training-20261035-v2"] == 1),
                        ("exact", ghost_block["exact"] == 27),
                        ("no_regress", ghost_no_regress))
                       if not hit]},
        "group": {sample: ghost_per_board[sample] for sample in group},
        "controls": ghost_controls, "sensitivity": ghost_sensitivity,
        "supply": {"anchored_active_cells": len(supply_rows),
                   "with_ghost_below": len(with_fall),
                   "with_paper_below": sum(1 for row in supply_rows if row["pixel_paper_below"]),
                   "with_fall_and_paper": sum(1 for row in with_fall if row["pixel_paper_below"]),
                   "boards_with_ghost": sum(1 for sample in order
                                            if states[sample].ghost.status == "observed"),
                   "boards_without_ghost": sum(1 for sample in order
                                               if states[sample].ghost.status != "observed"),
                   "active_cells_on_ghost_boards": sum(1 for row in supply_rows if row["ghost_board"]),
                   "cells": supply_rows},
        "ghost_board_split": {"active_recall": {"with_ghost": recall_split(True),
                                                "without_ghost": recall_split(False)}},
        "cells": ghost_cell_rows, "separability": ghost_features_table,
    }
    # --- EXP-069: the mirrored frame admission, stage filled and granted background --------------
    # EXP-064's committed ink bounds with their roles swapped. The accepted rule admits a cell only
    # when the stage patch looks empty and the granted patch looks filled; this arm is the mirror,
    # for a cell whose stage patch samples an occupied neighbour while the cell itself is paper.
    INK_EMPTY, INK_FILLED = 0.15, 0.35  # noqa: N806

    def mirror_predicate(row):
        return (float(row["strict_ink"]) >= INK_FILLED
                and float(row["granted_ink"]) <= INK_EMPTY)

    mirror_use = granted_keys(mirror_predicate)
    _, mirror_block = read_with(mirror_use)
    combined_use = set(ghost_use) | mirror_use
    combined_logits, combined_block = read_with(combined_use)

    def frame_block(block, base):
        delta = {sample: block["per_board"][sample]-base[sample]
                 for sample in order if block["per_board"][sample] != base[sample]}
        return {"errors": block["errors"], "exact": block["exact"],
                "false_positive": block["false_positive"],
                "false_negative": block["false_negative"],
                "per_board": block["per_board"], "delta": delta,
                "no_regress": all(block["per_board"][sample] <= base[sample]
                                  for sample in order)}

    mirror_by_key = {(row["sample_id"], row["target"]): row for row in admission_rows}
    mirror_cells = []
    for sample in order:
        for index in board_indices[sample]:
            target = rows[index]["target"]
            if (sample, target) not in mirror_use:
                continue
            row = mirror_by_key[(sample, target)]
            mirror_cells.append({"sample_id": sample, "target": target,
                                 "class": row["class"], "outcome": row["outcome"],
                                 "strict_ink": row["strict_ink"],
                                 "granted_ink": row["granted_ink"],
                                 "strict_logit": row["strict_logit"],
                                 "granted_logit": row["granted_logit"],
                                 "strict_pred": row["strict_pred"],
                                 "granted_pred": row["granted_pred"],
                                 "in_ghost_admission": (sample, target) in ghost_use})
    mirror_read = frame_block(mirror_block, tie_per_board)
    combined_read = frame_block(combined_block, ghost_per_board)
    if (ghost_block["errors"], ghost_block["exact"]) != (1, 27):
        raise ValueError("the accepted EXP-068 read does not reproduce its 1 / 27")
    mirror_summary = {
        "rule": ("admit the granted-frame read for a cell iff its strict patch is filled "
                 "(ink >= 0.35) and its granted patch is background (ink <= 0.15) - EXP-064's "
                 "committed bounds with their roles swapped, no head and no new constant; "
                 "accepted iff the combined read reaches fixed 0 with exact 28/28 and no board rising"),
        "admitted": len(mirror_use),
        "cells": mirror_cells,
        "overlap_with_ghost": len(mirror_use & ghost_use),
        "mirror_read": mirror_read,
        "combined_read": combined_read,
        "accepted": bool(combined_block["errors"] == 0 and combined_block["exact"] == len(order)
                         and combined_read["no_regress"]),
        "kill": bool(combined_block["errors"] >= ghost_block["errors"]
                     or not combined_read["no_regress"]
                     or combined_block["exact"] < ghost_block["exact"]),
        "prediction": {
            "registered": {"mirror_admitted": 3, "fixed_errors": 0, "exact": 28,
                           "no_regress": True},
            "measured": {"mirror_admitted": len(mirror_use),
                         "fixed_errors": combined_block["errors"],
                         "exact": combined_block["exact"],
                         "no_regress": combined_read["no_regress"]},
            "misses": [name for name, hit in
                       (("mirror_admitted", len(mirror_use) == 3),
                        ("fixed_errors", combined_block["errors"] == 0),
                        ("exact", combined_block["exact"] == len(order)),
                        ("no_regress", combined_read["no_regress"]))
                       if not hit]},
    }
    # --- EXP-070: the accepted read stratified by the client's ghost axis ------------------------
    stratum_of = {sample: ("ghost" if states[sample].ghost.status == "observed" else "ghost_free")
                  for sample in order}
    if sum(1 for value in stratum_of.values() if value == "ghost") != 11:
        raise ValueError("the ghost stratum does not reproduce r20's 11 boards")
    stratum_rows = {}
    for name in ("ghost", "ghost_free"):
        members = [sample for sample in order if stratum_of[sample] == name]
        cells = sum(len(board_indices[sample]) for sample in members)
        locked = sum(int(locked_flags[index]) for sample in members for index in board_indices[sample])
        active = sum(int(active_flags[index]) for sample in members for index in board_indices[sample])
        ghost_cells = sum(int(ghost_flags[index]) for sample in members for index in board_indices[sample])
        stratum_errors = sum(combined_block["per_board"][sample] for sample in members)
        false_positive = false_negative = 0
        for sample in members:
            threshold = tie_all.get(sample, 0.0)
            for index, logit in zip(board_indices[sample], combined_logits[sample]):
                prediction = float(logit) > threshold
                label = bool(rows[index]["locked"])
                false_positive += int(prediction and not label)
                false_negative += int(label and not prediction)
        exact = sum(1 for sample in members if combined_block["per_board"][sample] == 0)
        admitted = sum(1 for sample, _ in combined_use if stratum_of[sample] == name)
        ghost_admitted = sum(1 for sample, _ in ghost_use if stratum_of[sample] == name)
        mirror_admitted = sum(1 for sample, _ in mirror_use if stratum_of[sample] == name)
        if false_positive+false_negative != stratum_errors:
            raise ValueError(f"the {name} stratum's cell errors do not sum to its board errors")
        drawn = sum(1 for sample in members if states[sample].ghost.cells)
        if name == "ghost" and drawn != len(members):
            raise ValueError("a ghost-stratum board draws no ghost")
        if name == "ghost_free" and (drawn != 0 or ghost_cells != 0):
            raise ValueError("a ghost-free board draws a ghost")
        stratum_rows[name] = {
            "boards": len(members), "cells": cells, "locked": locked, "active": active,
            "drawn_ghost_cells": ghost_cells,
            "errors": stratum_errors, "false_positive": false_positive,
            "false_negative": false_negative, "exact": exact,
            "r4_errors": sum(tie_per_board[sample] for sample in members),
            "admitted": admitted, "ghost_admitted": ghost_admitted,
            "mirror_admitted": mirror_admitted,
            "certifying": bool(len(members) >= 3 and locked >= 20),
            "members": members}
    if (sum(value["errors"] for value in stratum_rows.values()) != combined_block["errors"]
            or sum(value["false_positive"] for value in stratum_rows.values())
            != combined_block["false_positive"]
            or sum(value["exact"] for value in stratum_rows.values()) != combined_block["exact"]):
        raise ValueError("the strata do not sum to the accepted read")
    if (combined_block["errors"], combined_block["exact"]) != (0, len(order)):
        raise ValueError("the accepted EXP-069 read does not reproduce 0 / 28")
    stratum_summary = {
        "rule": ("the accepted read (EXP-068 combined arm plus EXP-069 mirrored admission) split by "
                 "whether the client draws a ghost; no constant, head or threshold is added and the "
                 "read itself is unchanged"),
        "strata": stratum_rows,
        "aggregate": {"errors": combined_block["errors"], "exact": combined_block["exact"],
                      "fixed_cells": len(rows), "boards": len(order),
                      "false_positive": combined_block["false_positive"],
                      "false_negative": combined_block["false_negative"]},
        "accepted": bool(combined_block["errors"] == 0 and combined_block["exact"] == len(order)
                         and all(value["errors"] == 0 and value["exact"] == value["boards"]
                                 for value in stratum_rows.values())),
        "kill": bool(any(value["errors"] > 0 or value["exact"] < value["boards"]
                         for value in stratum_rows.values())
                     or combined_block["errors"] != 0
                     or combined_block["exact"] != len(order)),
        "underpowered": [name for name, value in stratum_rows.items() if not value["certifying"]],
        "prediction": {
            "registered": {"ghost_boards": 11, "ghost_errors": 0, "ghost_exact": 11,
                           "ghost_admitted": 0, "free_boards": 17, "free_errors": 0,
                           "free_exact": 17, "free_admitted": 5,
                           "aggregate_errors": 0, "aggregate_exact": 28},
            "measured": {"ghost_boards": stratum_rows["ghost"]["boards"],
                         "ghost_errors": stratum_rows["ghost"]["errors"],
                         "ghost_exact": stratum_rows["ghost"]["exact"],
                         "ghost_admitted": stratum_rows["ghost"]["admitted"],
                         "free_boards": stratum_rows["ghost_free"]["boards"],
                         "free_errors": stratum_rows["ghost_free"]["errors"],
                         "free_exact": stratum_rows["ghost_free"]["exact"],
                         "free_admitted": stratum_rows["ghost_free"]["admitted"],
                         "aggregate_errors": combined_block["errors"],
                         "aggregate_exact": combined_block["exact"]},
            "misses": [name for name, hit in
                       (("ghost_boards", stratum_rows["ghost"]["boards"] == 11),
                        ("ghost_errors", stratum_rows["ghost"]["errors"] == 0),
                        ("ghost_exact", stratum_rows["ghost"]["exact"] == 11),
                        ("ghost_admitted", stratum_rows["ghost"]["admitted"] == 0),
                        ("free_boards", stratum_rows["ghost_free"]["boards"] == 17),
                        ("free_errors", stratum_rows["ghost_free"]["errors"] == 0),
                        ("free_exact", stratum_rows["ghost_free"]["exact"] == 17),
                        ("free_admitted", stratum_rows["ghost_free"]["admitted"] == 5),
                        ("aggregate_errors", combined_block["errors"] == 0),
                        ("aggregate_exact", combined_block["exact"] == len(order)))
                       if not hit]},
    }
    # --- EXP-071: a dense origin generator, and the read on a recovered frame --------------------
    from box_search import score_box
    SWEEP_X = tuple(round(index*0.5, 3) for index in range(-4, 5))
    SWEEP_Y = tuple(round(index*0.5, 3) for index in range(-12, 13))
    SWEEP_FINE = tuple(round(index*0.1, 3) for index in range(-4, 5))

    def moved_box(base, u, v, dx, dy):
        move = (dx*u[0]+dy*v[0], dx*u[1]+dy*v[1])
        frame = {key: float(base["frame"][key]) + (move[0] if key in ("left", "right") else move[1])
                 for key in ("left", "right", "top", "bottom")}
        return {"frame": frame, "u": tuple(u), "v": tuple(v)}

    def search_box(pixels, grey, base, u, v, xs, ys):
        best = None
        for dx in xs:
            for dy in ys:
                value = score_box(pixels, grey, moved_box(base, u, v, dx, dy))["score"]
                key = (value, -(abs(dx)+abs(dy)), -dx, -dy)
                if best is None or key > best[0]:
                    best = (key, dx, dy)
        return best[1], best[2], best[0][0]

    def cell_offset(origin, granted):
        delta = np.asarray(origin, dtype=np.float64) - np.asarray(granted.origin, dtype=np.float64)
        u, v = np.asarray(granted.u, dtype=np.float64), np.asarray(granted.v, dtype=np.float64)
        return [round(float(delta @ u/(u @ u)), 6), round(float(delta @ v/(v @ v)), 6)]

    registration_rows, recovered_lattices, control_lattices = [], {}, {}
    for sample in order:
        pixels, grey = rasters[sample], rasters[sample].mean(axis=2)
        granted = truth_lattices[sample]
        stage = stage_lattices[sample]
        u, v = tuple(boards[sample]["u"]), tuple(boards[sample]["v"])
        base = {"frame": {key: float(boards[sample]["frame"][key])
                          for key in ("left", "right", "top", "bottom")},
                "u": u, "v": v}
        base_score = score_box(pixels, grey, base)["score"]
        if abs(base_score - float(boards[sample]["objective"]["score"])) > 1e-6:
            raise ValueError(f"{sample}: the sweep's base box is not the detector's own box")
        coarse_x, coarse_y, coarse_score = search_box(pixels, grey, base, u, v, SWEEP_X, SWEEP_Y)
        fine_x = tuple(round(coarse_x+step, 3) for step in SWEEP_FINE)
        fine_y = tuple(round(coarse_y+step, 3) for step in SWEEP_FINE)
        best_x, best_y, best_score = search_box(pixels, grey, base, u, v, fine_x, fine_y)
        origin = [float(boards[sample]["origin"][0])+best_x*u[0]+best_y*v[0],
                  float(boards[sample]["origin"][1])+best_x*u[1]+best_y*v[1]]
        recovered_lattices[sample] = {"origin": origin, "u": u, "v": v}

        # the wrong-convention control: the same coarse sweep on a swapped basis (EXP-031's control)
        swap_u, swap_v = (abs(float(v[1])), 0.0), (0.0, -abs(float(u[0])))
        swapped = {"frame": {"left": float(boards[sample]["origin"][0]),
                             "right": float(boards[sample]["origin"][0])+10*swap_u[0],
                             "top": float(boards[sample]["origin"][1])-20*abs(swap_v[1]),
                             "bottom": float(boards[sample]["origin"][1])},
                   "u": swap_u, "v": swap_v}
        control_x, control_y, _ = search_box(pixels, grey, swapped, swap_u, swap_v, SWEEP_X, SWEEP_Y)
        control_lattices[sample] = {
            "origin": [float(boards[sample]["origin"][0])+control_x*swap_u[0]+control_y*swap_v[0],
                       float(boards[sample]["origin"][1])+control_x*swap_u[1]+control_y*swap_v[1]],
            "u": swap_u, "v": swap_v}
        registration_rows.append({
            "sample_id": sample, "stratum": stratum_of[sample],
            "stage_offset": cell_offset(stage["origin"], granted),
            "recovered_offset": cell_offset(origin, granted),
            "stage_displacement": displacements[sample],
            "recovered_displacement": displacement(recovered_lattices[sample], granted),
            "control_displacement": displacement(control_lattices[sample], granted),
            "base_score": base_score, "coarse": [coarse_x, coarse_y, coarse_score],
            "fine": [best_x, best_y, best_score]})

    recovered_features = {sample: cell_features(rasters[sample],
                                                Lattice(recovered_lattices[sample]["origin"],
                                                        recovered_lattices[sample]["u"],
                                                        recovered_lattices[sample]["v"]))
                          for sample in order}
    fixed_logits["recovered"] = list(apply_folds(folds, matrix_for(recovered_features), fixed_groups))
    recovered_logits, recovered_frame_read = read_with(combined_use, "recovered")
    recovered_bare = lock_errors(fixed_logits["recovered"], rows)
    recovered_bare_per_board = {sample: int(sum((float(fixed_logits["recovered"][index]) > 0)
                                                != bool(rows[index]["locked"])
                                                for index in board_indices[sample])) for sample in order}

    stage_displacement = {sample: displacements[sample] for sample in order}
    recovered_displacement = {row["sample_id"]: row["recovered_displacement"] for row in registration_rows}
    control_displacement = {row["sample_id"]: row["control_displacement"] for row in registration_rows}
    worsened = sorted(sample for sample in order
                      if recovered_displacement[sample]-stage_displacement[sample] > 0.25)
    strata_registration = {}
    for name in ("ghost", "ghost_free"):
        members = [sample for sample in order if stratum_of[sample] == name]
        strata_registration[name] = {
            "boards": len(members),
            "stage_mean": round(float(np.mean([stage_displacement[s] for s in members])), 6),
            "recovered_mean": round(float(np.mean([recovered_displacement[s] for s in members])), 6),
            "errors_at_recovered_frame": sum(recovered_frame_read["per_board"][s] for s in members),
            "bare_errors_at_recovered_frame": sum(recovered_bare_per_board[s] for s in members)}
    registration_summary = {
        "stage_mean": round(float(np.mean([stage_displacement[s] for s in order])), 6),
        "recovered_mean": round(float(np.mean([recovered_displacement[s] for s in order])), 6),
        "control_mean": round(float(np.mean([control_displacement[s] for s in order])), 6),
        "recovered_within_quarter": int(sum(1 for s in order if recovered_displacement[s] <= 0.25)),
        "worsened_by_more_than_quarter": worsened,
        "v1": {"stage": stage_displacement["training-20261030-v1"],
               "recovered": recovered_displacement["training-20261030-v1"],
               "offset": next(row["recovered_offset"] for row in registration_rows
                              if row["sample_id"] == "training-20261030-v1")},
        "v35": {"stage": stage_displacement["training-20261035-v2"],
                "recovered": recovered_displacement["training-20261035-v2"],
                "offset": next(row["recovered_offset"] for row in registration_rows
                               if row["sample_id"] == "training-20261035-v2")},
        "strata": strata_registration}
    registration_read = {
        "errors": recovered_frame_read["errors"], "exact": recovered_frame_read["exact"],
        "false_positive": recovered_frame_read["false_positive"],
        "false_negative": recovered_frame_read["false_negative"],
        "per_board": recovered_frame_read["per_board"],
        "bare_errors": recovered_bare["false_positive"]+recovered_bare["false_negative"],
        "bare_false_positive": recovered_bare["false_positive"],
        "bare_false_negative": recovered_bare["false_negative"],
        "bare_per_board": recovered_bare_per_board,
        "strict_bare_errors": fixed_summary["strict"]["errors"],
        "true_bare_errors": fixed_summary["true"]["errors"]}
    registration_checks = {
        "mean_below_015": registration_summary["recovered_mean"] < 0.15,
        "big_boards_within_050": (registration_summary["v1"]["recovered"] <= 0.50
                                  and registration_summary["v35"]["recovered"] <= 0.50),
        "no_board_worse": not worsened,
        "control_at_least_050": registration_summary["control_mean"] >= 0.50,
        "read_at_recovered_frame": (recovered_frame_read["errors"] == 0
                                    and recovered_frame_read["exact"] == len(order)),
        "prior_gates": bool(stratum_summary["accepted"] and mirror_summary["accepted"]
                            and ghost_summary["accepted"])}
    registration = {
        "rule": ("emit candidate frames by translating the committed detector's own box over a declared "
                 "origin grid (coarse -2.0..2.0 cells in x and -6.0..6.0 in y at 0.5, then fine +-0.4 at "
                 "0.1), score each with the unchanged box_search.score_box, take the argmax with the "
                 "declared tie rule, and score the accepted read with the recovered frame in the granted "
                 "frame's role; the wrong-convention control repeats the coarse sweep on a swapped basis"),
        "grid": {"x": list(SWEEP_X), "y": list(SWEEP_Y), "fine": list(SWEEP_FINE),
                 "tie": "largest score, then smaller |dx|+|dy|, then smaller dx, then smaller dy"},
        "boards": registration_rows, "summary": registration_summary, "read": registration_read,
        "checks": registration_checks,
        "accepted": bool(all(registration_checks.values())),
        "kill": bool(not all(registration_checks.values())),
        "prediction": {
            "registered": {"mean_at_most": 0.15, "v35_at_most": 0.25, "v1_at_most": 0.50,
                           "control_at_least": 0.50, "read_errors": 0, "read_exact": 28,
                           "bare_between": [7, 16]},
            "measured": {"mean": registration_summary["recovered_mean"],
                         "v35": registration_summary["v35"]["recovered"],
                         "v1": registration_summary["v1"]["recovered"],
                         "control": registration_summary["control_mean"],
                         "read_errors": recovered_frame_read["errors"],
                         "read_exact": recovered_frame_read["exact"],
                         "bare": registration_read["bare_errors"]},
            "misses": [name for name, hit in
                       (("mean", registration_summary["recovered_mean"] <= 0.15),
                        ("v35", registration_summary["v35"]["recovered"] <= 0.25),
                        ("v1", registration_summary["v1"]["recovered"] <= 0.50),
                        ("control", registration_summary["control_mean"] >= 0.50),
                        ("read_errors", recovered_frame_read["errors"] == 0),
                        ("read_exact", recovered_frame_read["exact"] == len(order)),
                        ("bare", 7 <= registration_read["bare_errors"] <= 16))
                       if not hit]},
    }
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
        "candidate": "regime_tie_far",
        "baseline": {"candidate": "regime_threshold", "fixed_errors": candidate_errors,
                     "fixed_exact": candidate_exact, "thresholds": r3_thresholds,
                     "per_board": r3_per_board},
        "before": {"fixed_errors": candidate_errors, "fixed_false_positive": candidate_fp,
                    "fixed_false_negative": candidate_fn, "fixed_exact": candidate_exact,
                    "head_errors": STRICT_HEAD_ERRORS, "head_exact": STRICT_HEAD_EXACT,
                    "head_joint": STRICT_HEAD_JOINT},
        "after": {"fixed_errors": tie_block["errors"], "fixed_false_positive": tie_block["false_positive"],
                   "fixed_false_negative": tie_block["false_negative"], "fixed_exact": tie_block["exact"],
                   "head_errors": heads["strict"]["locked_errors"],
                   "head_exact": heads["strict"]["exact"],
                   "head_joint": heads["strict"]["joint_exact"]},
        "thresholds": tie_thresholds, "per_board_delta": r4_delta,
        "no_regress": tie_no_regress, "accepted": tie_accepted, "kill": not tie_accepted,
        "admission": admission_summary,
        "ghost": ghost_summary,
        "mirror": mirror_summary,
        "stratum": stratum_summary,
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
        "rule": ("admit the granted-frame read for a cell iff its strict patch is background "
                 "(ink <= 0.15 board std), its granted patch is filled (ink >= 0.35) and the "
                 "held-out 3-class layer head's granted-frame argmax is locked; accepted iff fixed "
                 "< 3, -v1 at 0, exact >= 26, no board regresses, head <= 8, joint >= 21"),
        "layer_arms": {name: {key: value[key] for key in ("locked_errors", "exact")}
                       for name, value in layer.items()},
        "plain": (f"admission: fixed {tie_block['errors']} -> {admission_block['errors']}, "
                  f"exact {tie_block['exact']} -> {admission_block['exact']}, "
                  f"admitted {admission_counts['admitted']}/{admission_counts['differing']}; "
                  f"{'accepted' if admission_accepted else 'falsified'}"),
    }
    report = {
        "status": "passed",
        "instrument": "regime-ghost-audit",
        "question": ("Does the ghost shadow under the active piece - a column statistic none of the thirty "
                     "per-cell features can express - admit the two 20261030-v1 locked cells at the granted "
                     "frame while refusing the three real active cells of 20261035-v2, collecting the fixed "
                     "read below three errors with no board regressing, or is the information bound "
                     "reinforced? EXP-069 adds the mirrored frame admission: does a filled stage patch on a "
                     "background granted patch clear the last 20261035-v2 false positive to zero errors? "
                     "EXP-070 asks whether that zero is uniform across the client's ghost axis: the "
                     "accepted read is reported per ghost-bearing and ghost-free stratum, with the same "
                     "instrument and no new constant, head or threshold."),
        "scope": ("Read-only. The r3 population, folds, ancestry groups and fixed read; the committed "
                  "EXP-064 ink rule and the EXP-065 layer arms recomputed in the same run as controls; the "
                  "committed head family (`joint_layer_read.fit_head`, one linear softmax, "
                  "leave-one-ancestry-group out, uniform weights) fitted on the eight new column "
                  "ghost-shadow statistics. The 23 px group and all 28 boards carry the regression rule. "
                  "The ghost state is read only to count supply. EXP-069's mirrored admission reuses "
                  "EXP-064's two ink bounds with their roles swapped and adds no constant. EXP-070 "
                  "splits the accepted read by the client's ghost axis and gates the strata against "
                  "the aggregate; the read itself is unchanged. No checkpoint, corpus or image is "
                  "changed and no model is run."),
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
        "candidate": {"rule": "regime_tie_far",
                      "baseline": {"rule": "regime_threshold", "thresholds": r3_thresholds,
                                   "per_board": r3_per_board, "fixed_errors": candidate_errors,
                                   "fixed_exact": candidate_exact, "false_positive": candidate_fp,
                                   "false_negative": candidate_fn},
                      "thresholds": tie_thresholds, "per_board": tie_per_board,
                      "fixed_errors": tie_block["errors"], "fixed_exact": tie_block["exact"],
                      "false_positive": tie_block["false_positive"], "false_negative": tie_block["false_negative"],
                      "no_regress": tie_no_regress, "accepted": tie_accepted, "kill": not tie_accepted,
                      },
        "verdict": verdict,
        "ghost": ghost_summary,
        "mirror": mirror_summary,
        "stratum": stratum_summary,
        "registration": registration,
        "limits": ["the ghost statistics read one column at the granted frame; the ghost of a "
                   "piece resting on its landing position is occluded and cannot be read",
                   "the ghost head is one linear family on eight column statistics; a nonlinear "
                   "or shape-aware head is not tested here",
                   "the ghost state is used to count supply only; no feature sees it",
                   "the layer head is one linear family on thirty local statistics; a nonlinear or "
                   "structural head is not tested here",
                   "the granted frame is the board's own lattice, so the admission arm is an instrument "
                   "and a teacher, never a shipped reader",
                   "the head is fitted on the same 28 boards it is scored on, leave-one-group out; the "
                   "population is the training mix, so every number here is a diagnostic",
                   "three feature arms, one fold protocol, one seed per fold; no seed spread",
                   "the threshold candidate is one calibration; no new head, feature or label",
                   "the 23 px group is four boards / 711 anchored cells; the exact control is one board",
                   "the true basis is the board's own lattice, not a shipped reader",
                   "the fixed read and the head are the r3 versions; the head is not refit",
                   "the 23 px recipe cell is 23; the prepared raster's true cell is 17.42 or 16.52 px",
                   "the registration diagnostics score the true-basis frame with the detector's own objective; the true lattice is granted, not found",
                   "the admission arm reads the granted basis: it is an instrument and a teacher, never a shipped reader",
                   "the false-grid frame is not in the detector's candidate set; no label-free raster-only candidate at it is generated"],
        "elapsed_seconds": time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({
        "population": {key: report["population"][key] for key in
                       ("fixed_cells", "boards", "active_cells", "ghost_cells", "locked_cells")},
        "reproduction": report["reproduction"],
        "admission": {key: admission_summary[key] for key in
                      ("counts", "errors", "exact", "false_positive", "false_negative",
                       "delta", "no_regress", "accepted", "prediction", "group", "arms",
                       "controls", "sensitivity")},
        "disputed": [{"sample_id": row["sample_id"], "target": row["target"],
                      "outcome": row["outcome"], "class": row["class"], "layer": row["layer"],
                      "layer_policy": row["layer_policy"], "ink_admitted": row["ink_admitted"],
                      "admitted": row["admitted"],
                      "locked_probability": row["layer_probability"]["locked"]}
                     for row in differing],
        "ghost": {key: ghost_summary[key] for key in
                  ("counts", "errors", "exact", "false_positive", "false_negative", "delta",
                   "group", "no_regress", "accepted", "prediction", "arms", "controls",
                   "sensitivity")},
        "ghost_supply": {key: ghost_summary["supply"][key] for key in
                         ("anchored_active_cells", "with_ghost_below", "with_paper_below",
                          "with_fall_and_paper")},
        "ghost_cells": [{"sample_id": row["sample_id"], "target": row["target"],
                        "class": row["class"], "outcome": row["outcome"],
                        "ghost": row["ghost"], "ghost_admitted": row["ghost_admitted"],
                        "shadow_peak": row["ghost_features"]["shadow_peak"],
                        "paper_gap": row["ghost_features"]["paper_gap"],
                        "faint_ratio": row["ghost_features"]["faint_ratio"]}
                       for row in ghost_cell_rows],
        "separability": {name: row["best_accuracy"] for name, row in separability_table.items()},
        "verdict": {"plain": verdict["plain"], "before": verdict["before"], "after": verdict["after"]}},
        indent=2))


if __name__ == "__main__":
    main()
