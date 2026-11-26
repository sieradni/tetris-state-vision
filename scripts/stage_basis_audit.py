"""Stage-basis audit: the sub-row floor offset on the r8 error-carrying boards.

r8 measured `32` locked errors for the committed fixed read at the M55 stage lattice, and `25` of
them sit on `training-20261031-v0` even though that board's mean displacement is `0.172` cells,
below the population's `0.329`. The committed M55 `row_correction` rounds the consensus-floor offset
to whole rows: the view's box bottom is `396`, the consensus floor's ink bottom is `397`, and the
true floor is `398`. v1/v2 of the same ancestry group have a `12` px shortfall and snap to `398`;
v0's `1` px shortfall rounds to `0` and the origin stays at `396`.

This instrument replays the exact r8 population, gates every r8 number it reuses, decomposes the
stage basis per board into signed origin offset and u/v components in the true basis, and reads the
declared population at three candidate bases:

- `stage`: the committed M55 basis (the before);
- `floor_snap`: when the consensus floor is kept and at or below the box bottom, the y origin is
  `floor.bottom + 1.0` px (the renderer's one-pixel mino inset), continuous rather than whole-row;
- `floor_snap_refined_x`: the same y snap with the committed refined detector's x origin, a
  diagnostic for the residual x offset (the M55 design does not place x from the blocks);
- `true`: the board's own basis, the upper bound.

The fixed read is the committed logistic read fitted on true-lattice features and applied unchanged,
as in r8. The head is the declared primary `stage_4_uniform` (one linear `30 -> 4` softmax with
uniform weights, leave-one-ancestry-group-out), re-read at each basis; it is not a new arm. Read-only
w.r.t. the corpus and model: no checkpoint, no label or threshold change, no new head shape.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from probe_model import require_bounded_job  # noqa: E402
from joint_layer_read import Lattice, joint_predictions  # noqa: E402

NONEMPTY_CASES = 28
FIXED_CELLS = 2986
OCCUPIED_CELLS = 309
FALSE_POSITIVES = 16
FALSE_NEGATIVES = 0
ANCESTRY_GROUPS = 12
EXPECTED_CELLS = 200
STAGE_MEAN_DISPLACEMENT = 0.329292
FLOOR_INSET = 1.0
BEFORE_FIXED_ERRORS = 32
BEFORE_FIXED_EXACT = 24
BEFORE_HEAD_ERRORS = 28
BEFORE_HEAD_EXACT = 25
BEFORE_HEAD_JOINT = 17
SOURCES = ("scripts/stage_basis_audit.py", "scripts/joint_layer_read.py",
           "scripts/pixel_ceiling.py", "scripts/column_consensus.py",
           "scripts/m48_geometry_read.py", "scripts/pixel_query_deciding_read.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def displacement(source, target):
    u = np.asarray(target.u, dtype=float)
    v = np.asarray(target.v, dtype=float)
    values = []
    for row in range(20):
        for column in range(10):
            index = np.array([column+.5, row+.5])
            centre = np.asarray(target.origin, dtype=float)+index[0]*u+index[1]*v
            moved = (np.asarray(source["origin"], dtype=float)+index[0]*np.asarray(source["u"], dtype=float)
                     + index[1]*np.asarray(source["v"], dtype=float))
            delta = moved-centre
            values.append(float(np.hypot(delta @ u/(u @ u), delta @ v/(v @ v))))
    return round(float(np.mean(values)), 6)


def basis(stage, truth):
    """The stage basis in the board's own cell units: origin, u, v and the signed per-cell offsets."""
    u_t = np.asarray(truth.u, dtype=float)
    v_t = np.asarray(truth.v, dtype=float)
    o_t = np.asarray(truth.origin, dtype=float)
    o_s = np.asarray(stage["origin"], dtype=float)
    u_s = np.asarray(stage["u"], dtype=float)
    v_s = np.asarray(stage["v"], dtype=float)
    delta = o_s-o_t
    offsets = []
    for row in range(20):
        for column in range(10):
            index = np.array([column+.5, row+.5])
            point = o_s+index[0]*u_s+index[1]*v_s-(o_t+index[0]*u_t+index[1]*v_t)
            offsets.append((float(point @ u_t/(u_t @ u_t)), float(point @ v_t/(v_t @ v_t))))
    values = np.asarray(offsets)
    magnitude = np.hypot(values[:, 0], values[:, 1])
    return {
        "origin_offset_cells": [round(float(delta @ u_t/(u_t @ u_t)), 6),
                                round(float(delta @ v_t/(v_t @ v_t)), 6)],
        "u_components": [round(float(u_s @ u_t/(u_t @ u_t)), 6),
                         round(float(u_s @ v_t/(v_t @ v_t)), 6)],
        "v_components": [round(float(v_s @ u_t/(u_t @ u_t)), 6),
                         round(float(v_s @ v_t/(v_t @ v_t)), 6)],
        "pitch_ratio": [round(float(np.linalg.norm(u_s)/np.linalg.norm(u_t)), 6),
                        round(float(np.linalg.norm(v_s)/np.linalg.norm(v_t)), 6)],
        "offset_cells": {"mean": round(float(magnitude.mean()), 6),
                         "median": round(float(np.median(magnitude)), 6),
                         "p95": round(float(np.percentile(magnitude, 95)), 6),
                         "max": round(float(magnitude.max()), 6),
                         "du_mean": round(float(values[:, 0].mean()), 6),
                         "du_sd": round(float(values[:, 0].std()), 6),
                         "dv_mean": round(float(values[:, 1].mean()), 6),
                         "dv_sd": round(float(values[:, 1].std()), 6)},
        "per_cell": [[round(float(a), 6), round(float(b), 6)] for a, b in offsets],
    }


def floor_snap(stage, strict=False):
    """The declared candidate: snap the y origin to the consensus floor's ink bottom plus one pixel.

    The committed M55 `row_correction` can only move the box by whole rows, so a sub-row shortfall
    against the floor is discarded. The one-sided rule is preserved: a pinned row above the box
    (the bottom row is empty) keeps the box. `strict` additionally excludes a floor that is exactly
    flush with the box bottom: the audit measured those as the frame's own bottom line, where the
    one-pixel mino inset does not apply.
    """
    fit = stage.get("fit", {})
    y = fit.get("y", {})
    floor = y.get("floor", {})
    report = {"applied": False, "reason": None, "floor_kept": bool(floor.get("kept")),
              "strict": strict, "box_bottom": None, "floor_bottom": floor.get("bottom"),
              "floor_gap_px": None, "target_y": None, "shift_px": None}
    if not y.get("kept") or not floor.get("kept"):
        report["reason"] = "no kept consensus floor"
        return stage, report
    pitch = float(y["pitch"])
    rows = int(y.get("rows_corrected", 0))
    box_bottom = float(y["origin"])-rows*pitch
    target = float(floor["bottom"])+FLOOR_INSET
    report.update({"box_bottom": round(box_bottom, 6), "target_y": round(target, 6),
                   "shift_px": round(target-float(y["origin"]), 6),
                   "floor_gap_px": round(float(floor["bottom"])-box_bottom, 6)})
    if strict and float(floor["bottom"]) <= box_bottom+1e-9:
        report["reason"] = "floor is flush with the box bottom: the frame line, not a mino inset"
        return stage, report
    if target < box_bottom-1e-9:
        report["reason"] = "pinned row is above the box bottom: the bottom row is empty"
        return stage, report
    corrected = copy.deepcopy(stage)
    corrected["origin"][1] = target
    corrected["frame"]["bottom"] = target
    corrected["frame"]["top"] = target-20*pitch
    report["applied"] = True
    return corrected, report


def errors(predicted, labels):
    predicted, labels = np.asarray(predicted).astype(bool), np.asarray(labels).astype(bool)
    return {"true_positive": int((predicted & labels).sum()),
            "false_positive": int((predicted & ~labels).sum()),
            "false_negative": int((~predicted & labels).sum())}


def lock_errors(logits, rows):
    predicted = [float(value) > 0 for value in logits]
    return errors(predicted, [row["locked"] for row in rows])


def exact_boards(rows, predicted):
    by_board = {}
    for index, row in enumerate(rows):
        by_board.setdefault(row["sample_id"], []).append(bool(predicted[index]) == bool(row["locked"]))
    return int(sum(all(values) for values in by_board.values()))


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
    group_names = sorted(set(row["group_id"] for row in rows))
    board_indices = [[index for index, row in enumerate(rows) if row["sample_id"] == sample]
                     for sample in order]

    # --- candidate bases per board -------------------------------------------------------------
    candidate_lattices, candidate_features, snap_reports = {}, {}, {}
    for sample in order:
        yes, report = floor_snap(stage_lattices[sample])
        strict, strict_report = floor_snap(stage_lattices[sample], strict=True)
        lifted = copy.deepcopy(yes)
        if refined.get(sample) and refined[sample].get("origin"):
            lifted["origin"][0] = float(refined[sample]["origin"][0])
        candidate_lattices[sample] = {"floor_snap": yes, "floor_snap_strict": strict,
                                      "floor_snap_refined_x": lifted}
        snap_reports[sample] = {"floor_snap": report, "floor_snap_strict": strict_report}
        candidate_features[sample] = {}
        for name, lattice in (("stage", stage_lattices[sample]), ("floor_snap", yes),
                              ("floor_snap_strict", strict),
                              ("floor_snap_refined_x", lifted)):
            candidate_features[sample][name] = cell_features(
                raster(images[sample]), Lattice(lattice["origin"], lattice["u"], lattice["v"]))
        candidate_features[sample]["true"] = true_features[sample]

    def matrix_for(name):
        return np.vstack([candidate_features[row["sample_id"]][name][row["target"]] for row in rows])

    fixed_logits = {"stage": list(fixed_stage_logits)}
    for name in ("floor_snap", "floor_snap_strict", "floor_snap_refined_x", "true"):
        fixed_logits[name] = list(apply_folds(folds, matrix_for(name), fixed_groups))
    if lock_errors(fixed_logits["true"], rows) != fixed_true:
        raise ValueError("the true-basis fixed read does not reproduce 309/16/0")

    fixed_summary = {}
    for name, logits in fixed_logits.items():
        block = lock_errors(logits, rows)
        fixed_summary[name] = {"errors": block["false_positive"]+block["false_negative"],
                               "false_positive": block["false_positive"],
                               "false_negative": block["false_negative"],
                               "exact": exact_boards(rows, [value > 0 for value in logits]),
                               "per_board": {sample: int(sum((float(logits[index]) > 0)
                                                             != bool(rows[index]["locked"])
                                                             for index in indices))
                                             for sample, indices in zip(order, board_indices)}}
    if fixed_summary["stage"]["errors"] != BEFORE_FIXED_ERRORS:
        raise ValueError("the stage fixed read does not reproduce 32")
    if fixed_summary["stage"]["exact"] != BEFORE_FIXED_EXACT:
        raise ValueError("the stage fixed read does not reproduce 24 exact boards")

    heads = {}
    for name in ("stage", "true", "floor_snap", "floor_snap_strict", "floor_snap_refined_x"):
        prediction, fold_records = joint_predictions(torch, matrix_for(name), y4, fixed_groups, 4,
                                                     "uniform")
        block = errors([value == 1 for value in prediction], [row["locked"] for row in rows])
        heads[name] = {
            "locked_errors": block["false_positive"]+block["false_negative"],
            "false_positive": block["false_positive"], "false_negative": block["false_negative"],
            "exact": exact_boards(rows, [value == 1 for value in prediction]),
            "joint_exact": int(sum(all(prediction[index] == y4[index] for index in indices)
                                   for indices in board_indices)),
            "per_board": {sample: int(sum((prediction[index] == 1) != bool(rows[index]["locked"])
                                          for index in indices))
                          for sample, indices in zip(order, board_indices)},
            "fold_loss_last": [fold["loss_last"] for fold in fold_records],
            "prediction": prediction,
        }
    if heads["stage"]["locked_errors"] != BEFORE_HEAD_ERRORS:
        raise ValueError("the stage primary head does not reproduce r8's 28")
    if heads["stage"]["exact"] != BEFORE_HEAD_EXACT or heads["stage"]["joint_exact"] != BEFORE_HEAD_JOINT:
        raise ValueError("the stage primary head does not reproduce r8's 25/17")
    before_true_head = read(ROOT/"runs"/"joint-layer-read-r8.json")["attribution"]["arms"]["true_4_uniform"]
    if (heads["true"]["locked_errors"] != before_true_head["locked"]["errors"]
            or heads["true"]["exact"] != before_true_head["exact_locked_boards"]):
        raise ValueError("the true-basis primary head does not reproduce r8's true_4_uniform")

    # --- per-board basis and the error distribution --------------------------------------------
    truth_lattices = {sample: Lattice(*targets[sample]) for sample in order}
    board_rows = []
    for sample in order:
        stage = stage_lattices[sample]
        snapped = candidate_lattices[sample]["floor_snap"]
        true = truth_lattices[sample]
        board_rows.append({
            "sample_id": sample, "group_id": groups[sample],
            "cells": len(board_indices[order.index(sample)]),
            "locked": int(sum(rows[index]["locked"] for index in board_indices[order.index(sample)])),
            "stage": basis(stage, true), "floor_snap": basis(snapped, true),
            "snap": snap_reports[sample],
            "refined_origin": refined.get(sample, {}).get("origin") if refined.get(sample) else None,
            "fixed_errors": {name: fixed_summary[name]["per_board"][sample] for name in fixed_summary},
            "head_errors": {name: heads[name]["per_board"][sample] for name in heads},
            "appearance": (recipes.get(sample) or {}).get("appearance"),
            "skin": (recipes.get(sample) or {}).get("skin"),
            "density": (recipes.get(sample) or {}).get("density"),
            "cell_size": ((recipes.get(sample) or {}).get("layout") or {}).get("cell_size"),
        })

    error_boards = [sample for sample in order if fixed_summary["stage"]["per_board"][sample] > 0]
    detail = {}
    for sample in error_boards:
        indices = board_indices[order.index(sample)]
        entry = {"cells": len(indices), "stage_basis": basis(stage_lattices[sample], truth_lattices[sample]),
                 "snap": snap_reports[sample], "fixed_errors": {name: fixed_summary[name]["per_board"][sample]
                                                               for name in fixed_summary},
                 "head_errors": {name: heads[name]["per_board"][sample] for name in heads},
                 "missed_locked": [], "missed_rows": {}, "missed_columns": {}}
        for index in indices:
            row = rows[index]
            if not row["locked"]:
                continue
            if float(fixed_logits["stage"][index]) > 0:
                continue
            column, line = row["target"] % 10, row["target"]//10
            entry["missed_locked"].append({
                "target": row["target"], "column": column, "row": line,
                "stage_logit": round(float(fixed_logits["stage"][index]), 6),
                "floor_snap_logit": round(float(fixed_logits["floor_snap"][index]), 6),
                "true_logit": round(float(fixed_logits["true"][index]), 6),
                "head_stage": int(heads["stage"]["prediction"][index]),
                "head_floor_snap": int(heads["floor_snap"]["prediction"][index]),
                "head_floor_snap_strict": int(heads["floor_snap_strict"]["prediction"][index]),
                "offset_cells": basis(stage_lattices[sample], truth_lattices[sample])["per_cell"][row["target"]],
            })
            entry["missed_rows"][line] = entry["missed_rows"].get(line, 0)+1
            entry["missed_columns"][column] = entry["missed_columns"].get(column, 0)+1
        detail[sample] = entry

    # --- the declared verdict ------------------------------------------------------------------
    after = fixed_summary["floor_snap_strict"]
    after_head = heads["floor_snap_strict"]
    stage_exact_board = {sample: fixed_summary["stage"]["per_board"][sample] == 0 for sample in order}
    after_exact_board = {sample: after["per_board"][sample] == 0 for sample in order}
    regressed = [sample for sample in order if stage_exact_board[sample] and not after_exact_board[sample]]
    v0 = "training-20261031-v0"
    v0_truth = truth_lattices[v0]
    v0_y_before = abs(float(stage_lattices[v0]["origin"][1])-float(v0_truth.origin[1]))/abs(float(v0_truth.v[1]))
    v0_y_after = abs(float(candidate_lattices[v0]["floor_snap_strict"]["origin"][1])
                     -float(v0_truth.origin[1]))/abs(float(v0_truth.v[1]))
    after_offset = displacement(candidate_lattices[v0]["floor_snap_strict"], v0_truth)
    verdict = {
        "candidate": "floor_snap_strict",
        "mechanism": "sub-row floor offset (strict floor gap only)",
        "after_fixed_errors": after["errors"], "after_fixed_exact": after["exact"],
        "after_head_errors": after_head["locked_errors"],
        "after_head_exact": after_head["exact"], "after_head_joint": after_head["joint_exact"],
        "v0_fixed_before": fixed_summary["stage"]["per_board"].get(v0),
        "v0_fixed_after": after["per_board"].get(v0),
        "v0_origin_before": stage_lattices[v0]["origin"][1],
        "v0_origin_after": candidate_lattices[v0]["floor_snap_strict"]["origin"][1],
        "v0_y_before": round(v0_y_before, 6), "v0_y_after": round(v0_y_after, 6),
        "v0_offset_before": displacements[v0], "v0_offset_after": after_offset,
        "regressed_exact_boards": regressed,
        "accepted": bool(after["errors"] < BEFORE_FIXED_ERRORS
                         and after["exact"] > 19
                         and after_head["locked_errors"] < BEFORE_HEAD_ERRORS
                         and len(regressed) == 0
                         and v0_y_after <= 0.05),
        "kill": bool(after["per_board"].get(v0, 99) >= 10
                     or after["errors"] >= BEFORE_FIXED_ERRORS),
        "rule": ("accepted iff fixed < 32, fixed exact > 19, head < 28, no exact-board regression, "
                 "and the v0 y-origin error <= 0.05 cells; killed if v0 remains >= 10 or the "
                 "population fixed read remains >= 32"),
    }
    verdict["plain"] = (
        f"fixed {fixed_summary['stage']['errors']} -> {after['errors']} locked errors "
        f"({fixed_summary['stage']['exact']} -> {after['exact']}/28 exact); "
        f"head {heads['stage']['locked_errors']} -> {after_head['locked_errors']} "
        f"({heads['stage']['exact']}/{heads['stage']['joint_exact']} -> "
        f"{after_head['exact']}/{after_head['joint_exact']}); "
        f"v0 {fixed_summary['stage']['per_board'].get(v0)} -> {after['per_board'].get(v0)} "
        f"at y {round(v0_y_before, 6)} -> {round(v0_y_after, 6)} cells (total {displacements[v0]} -> {after_offset})")

    report = {
        "status": "passed",
        "instrument": "stage-basis-audit",
        "question": ("Is the r8 stage-lattice loss the sub-row floor offset that the whole-row "
                     "correction discards, and does a continuous floor snap recover the declared read?"),
        "scope": ("Read-only. The committed r8 population, folds, ancestry groups, fixed read and "
                  "declared primary head; three candidate bases on the same detected boxes. The true "
                  "basis is an upper bound, not a shipped reader. Not a complete-state result."),
        "provenance": {"pixel_ceiling": args.pixel_ceiling, "sweep": args.sweep, "run": sweep["run"],
                       "reference_population": args.reference, "stage_geometry": args.stage,
                       "weights_sha256": ceiling["weights_sha256"],
                       "sources": {name: digest(ROOT/name) for name in SOURCES}},
        "population": {"fixed_cells": len(rows), "boards": len(order),
                       "active_cells": int(active_flags.sum()), "ghost_cells": int(ghost_layer.sum()),
                       "locked_cells": int(locked_flags.sum()), "groups": group_names},
        "reproduction": {"labels_match": True, "features_match": int(sum(hashes.values())),
                         "fixed_logit_max_abs_difference": reproduction,
                         "fixed_true_operating": fixed_true,
                         "stage_mean_displacement": stage_mean,
                         "r8_before": {"fixed_errors": BEFORE_FIXED_ERRORS,
                                       "fixed_exact": BEFORE_FIXED_EXACT,
                                       "head_errors": BEFORE_HEAD_ERRORS,
                                       "head_exact": BEFORE_HEAD_EXACT,
                                       "head_joint": BEFORE_HEAD_JOINT}},
        "before": {"fixed": fixed_summary["stage"], "head": {k: heads["stage"][k] for k in
                                                             ("locked_errors", "exact", "joint_exact")}},
        "candidate": "floor_snap_strict",
        "candidates": {"floor_snap": {"fixed": fixed_summary["floor_snap"],
                                      "head": {k: heads["floor_snap"][k] for k in
                                               ("locked_errors", "exact", "joint_exact")}},
                       "floor_snap_strict": {"fixed": fixed_summary["floor_snap_strict"],
                                             "head": {k: heads["floor_snap_strict"][k] for k in
                                                      ("locked_errors", "exact", "joint_exact")}},
                       "floor_snap_refined_x": {"fixed": fixed_summary["floor_snap_refined_x"],
                                                "head": {k: heads["floor_snap_refined_x"][k] for k in
                                                         ("locked_errors", "exact", "joint_exact")}},
                       "true": {"fixed": fixed_summary["true"],
                                "head": {k: heads["true"][k] for k in
                                         ("locked_errors", "exact", "joint_exact")}}},
        "verdict": verdict,
        "boards": board_rows,
        "error_boards": detail,
        "error_boards_order": error_boards,
        "limits": ["the strict snap excludes the flush-floor frame lines; the x origin is untouched (the M55 design)",
                   "the true basis is granted geometry and is an upper bound, not a shipped reader",
                   "the anchored subset is 2,986 of 5,600 cells, so a board's exactness is over its scored cells",
                   "the primary head is the declared stage_4_uniform re-read at each basis; no new arm",
                   "the floor inset is one pixel, the renderer's mino inset, not a fitted constant"],
        "elapsed_seconds": time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"population": report["population"], "reproduction": report["reproduction"],
                      "before": report["before"], "candidates": {
                          name: {"fixed_errors": block["fixed"]["errors"],
                                 "fixed_exact": block["fixed"]["exact"],
                                 "head_errors": block["head"]["locked_errors"],
                                 "head_exact": block["head"]["exact"],
                                 "head_joint": block["head"]["joint_exact"]}
                          for name, block in report["candidates"].items()},
                      "verdict": report["verdict"], "error_boards": {
                          sample: {"fixed": detail[sample]["fixed_errors"],
                                   "snap": detail[sample]["snap"],
                                   "missed": len(detail[sample]["missed_locked"]),
                                   "rows": detail[sample]["missed_rows"],
                                   "columns": detail[sample]["missed_columns"]}
                          for sample in error_boards}}, indent=2))


if __name__ == "__main__":
    main()
