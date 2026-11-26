"""Learned joint active/locked read at the deterministic stage lattice.

The M48/M55 read is a locked-occupancy statistic with no layer model, and V-290 measured that all
`16` of its false positives are active-piece cells. This instrument asks the next question on the
same fixed population: can a **single learned head** predict active and locked occupancy *together*
at the M55 stage lattice, and what locked error does that prediction induce?

The head is one linear `30 -> 3` softmax over the same thirty per-cell statistics, trained on the
three joint classes `empty / locked / active`. Locked and active are the argmax of the same
distribution; there is no second classifier and no post-hoc subtraction of a guessed active
footprint, which AGENTS forbids. Ghost cells are scored as empty for this read (the object is the
active/locked separation; the ghost's `28` scored cells are reported only as exposure).

Population and provenance are reused, not re-derived:

- the same `28` v3 training-mix boards and the same committed anchored `2,986`-cell subset
  (`pixel_query_deciding_read.population` on `m3-occscale-registration-r2`);
- the same replay through the committed sweep's frozen code, gated on label equality and on the
  fixed read reproducing `309/16/0`;
- the same true-lattice features, gated on all `28` committed `features_sha256`;
- the M55 committed detected boxes, with `column_consensus.anchor_lattice` recomputed and gated on
  the committed population mean displacement `0.329292` cells.

Held-out evaluation is leave-one-ancestry-group-out over the `12` groups: every cell's prediction
comes from a head that never saw its board's group. The optimizer is deterministic L-BFGS on a
convex weighted softmax, with a recorded seed per fold; no threshold is fitted on the deciding
cells. The fixed statistic is kept as the teacher/control: it is applied at the stage lattice with
the *same* folds fitted on the true-lattice features (no refit), which is the fair same-lattice
comparator.

Read-only w.r.t. the corpus and the model: no checkpoint, no corpus write, no image change.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from probe_model import require_bounded_job  # noqa: E402

NONEMPTY_CASES = 28
FIXED_CELLS = 2986
OCCUPIED_CELLS = 309
FALSE_POSITIVES = 16
FALSE_NEGATIVES = 0
ANCESTRY_GROUPS = 12
EXPECTED_CELLS = 200
STAGE_MEAN_DISPLACEMENT = 0.329292
RIDGE = 1.0
ITERATIONS = 40
CLIP = 8.0
SEED = 20261126
STEPS = 300
REFERENCE_RUN = "joint-layer-read-r6.json"
ARMS = (("stage_3_inverse", "stage", 3, "inverse"),
        ("stage_3_uniform", "stage", 3, "uniform"),
        ("stage_4_inverse", "stage", 4, "inverse"),
        ("stage_4_uniform", "stage", 4, "uniform"),
        ("true_3_inverse", "true", 3, "inverse"),
        ("true_3_uniform", "true", 3, "uniform"),
        ("true_4_inverse", "true", 4, "inverse"),
        ("true_4_uniform", "true", 4, "uniform"))
PRIMARY_ARM = "stage_4_uniform"
CLASS_NAMES = ("empty", "locked", "active", "ghost")
SOURCES = ("scripts/joint_layer_read.py", "scripts/pixel_ceiling.py", "scripts/column_consensus.py",
           "scripts/m48_geometry_read.py", "scripts/pixel_query_deciding_read.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Lattice:
    def __init__(self, origin, u, v):
        self.origin = origin
        self.u = u
        self.v = v


def displacement(source, target):
    """Mean per-cell centre displacement of `source` in `target`'s own cell units, 6 decimals."""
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


def fit_head(torch, x, y, weights, classes):
    torch.manual_seed(SEED)
    model = torch.nn.Linear(x.shape[1], classes)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y)
    weights = torch.tensor(weights, dtype=torch.float32)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=STEPS, history_size=10,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)
    history = []

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y, weight=weights)
        loss.backward()
        history.append(float(loss.detach()))
        return loss

    optimizer.step(closure)
    return model, history



def errors(predicted, labels):
    predicted, labels = np.asarray(predicted).astype(bool), np.asarray(labels).astype(bool)
    return {"true_positive": int((predicted & labels).sum()),
            "false_positive": int((predicted & ~labels).sum()),
            "false_negative": int((~predicted & labels).sum())}


def layer_metrics(prediction, active_flags, ghost_flags, locked_flags):
    """Active and ghost metrics by truth layer; empty is the residual of the three layers."""
    prediction = np.asarray(prediction, dtype=int)
    predicted_active, predicted_ghost = prediction == 2, prediction == 3
    active_flags = np.asarray(active_flags).astype(bool)
    ghost_layer = np.asarray(ghost_flags).astype(bool) & ~active_flags
    locked_flags = np.asarray(locked_flags).astype(bool)
    empty_layer = ~(active_flags | ghost_layer | locked_flags)

    def block(predicted, truth_flags):
        tp = int((predicted & truth_flags).sum())
        fp = int((predicted & ~truth_flags).sum())
        fn = int((~predicted & truth_flags).sum())
        return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
                "precision": tp/max(1, tp+fp), "recall": tp/max(1, tp+fn),
                "missed_as_empty": int((~predicted & truth_flags & (prediction == 0)).sum()),
                "missed_as_locked": int((~predicted & truth_flags & (prediction == 1)).sum()),
                "missed_as_active": int((~predicted & truth_flags & (prediction == 2)).sum()),
                "missed_as_ghost": int((~predicted & truth_flags & (prediction == 3)).sum()),
                "false_on_empty": int((predicted & empty_layer).sum()),
                "false_on_locked": int((predicted & locked_flags).sum()),
                "false_on_active": int((predicted & active_flags).sum()),
                "false_on_ghost": int((predicted & ghost_layer).sum())}

    return {"active": block(predicted_active, active_flags),
            "ghost": block(predicted_ghost, ghost_layer),
            "forbidden_active_on_locked": int((predicted_active & locked_flags).sum()),
            "layers": {"empty": int(empty_layer.sum()), "locked": int(locked_flags.sum()),
                       "active": int(active_flags.sum()), "ghost": int(ghost_layer.sum())}}


def confusion(prediction, y, classes):
    matrix = [[0]*classes for _ in range(classes)]
    for truth, guess in zip(np.asarray(y, dtype=int), np.asarray(prediction, dtype=int)):
        matrix[truth][guess] += 1
    return {"labels": list(CLASS_NAMES[:classes]), "rows_true_columns_pred": matrix}


def layer_table(prediction, active_flags, ghost_flags, locked_flags, classes):
    """Predictions cross-tabulated by truth layer, independent of the arm's class count."""
    prediction = np.asarray(prediction, dtype=int)
    active_flags = np.asarray(active_flags).astype(bool)
    ghost_layer = np.asarray(ghost_flags).astype(bool) & ~active_flags
    locked_flags = np.asarray(locked_flags).astype(bool)
    empty_layer = ~(active_flags | ghost_layer | locked_flags)
    rows = {}
    for name, mask in (("empty", empty_layer), ("ghost", ghost_layer), ("locked", locked_flags),
                       ("active", active_flags)):
        rows[name] = {"cells": int(mask.sum()),
                      "predicted": {CLASS_NAMES[index]: int((prediction[mask] == index).sum())
                                    for index in range(classes)}}
    return rows


def distances(indices, rows, active_cells):
    """Chebyshev distance from each selected cell to that board's nearest true active cell."""
    buckets = {"1": 0, "2": 0, "3+": 0}
    values = []
    for index in indices:
        row = rows[index]
        column, line = row["target"] % 10, row["target"]//10
        cells = active_cells[row["sample_id"]]
        if not cells:
            continue
        distance = min(max(abs(column-column_true), abs(line-line_true))
                       for column_true, line_true in cells)
        values.append(distance)
        buckets["1" if distance <= 1 else "2" if distance == 2 else "3+"] += 1
    return {"buckets": buckets, "median": float(np.median(values)) if values else None,
            "cells": len(values)}


def joint_predictions(torch, x, y, groups, classes, weighting):
    """One softmax per cell, leave-one-group-out; the weighting is the arm's declared objective."""
    prediction = np.zeros(len(x), dtype=int)
    folds = []
    for name in sorted(set(np.asarray(groups).tolist())):
        train, test = np.asarray(groups) != name, np.asarray(groups) == name
        mean = x[train].mean(0)
        scale = x[train].std(0)
        scale[scale < 1e-9] = 1.
        train_x = np.clip((x[train]-mean)/scale, -CLIP, CLIP)
        test_x = np.clip((x[test]-mean)/scale, -CLIP, CLIP)
        counts = np.bincount(y[train], minlength=classes)
        if weighting == "inverse":
            weights = np.where(counts > 0, len(y[train])/(classes*np.maximum(counts, 1)), 0.)
        elif weighting == "uniform":
            weights = np.ones(classes)
        else:
            raise ValueError(f"unknown weighting {weighting}")
        model, history = fit_head(torch, train_x, y[train], weights, classes)
        with torch.no_grad():
            prediction[test] = model(torch.tensor(test_x, dtype=torch.float32)).argmax(-1).numpy()
        folds.append({"group": name, "seed": SEED, "optimizer": "LBFGS strong_wolfe", "steps": STEPS,
                      "train_cells": int(train.sum()), "held_cells": int(test.sum()),
                      "train_class_counts": counts.tolist(),
                      "loss_first": history[0], "loss_last": history[-1],
                      "held_class_counts": np.bincount(y[test], minlength=classes).tolist()})
    return prediction, folds


def binary_probe(torch, x, labels, groups, name):
    """Active-vs-layer separability from the same thirty local features, leave-one-group-out.

    A diagnostic, not a shipped read: it measures whether the cell's own patch carries the class
    distinction at all. The ranking statistic is the mean per-fold AUC over folds that hold both
    classes (V-056/V-091), with the pooled AUC reported beside it as a diagnostic.
    """
    from pixel_ceiling import tie_aware_auc

    labels = np.asarray(labels).astype(bool)
    groups = np.asarray(groups)
    score = np.full(len(labels), np.nan)
    folds = []
    for value in sorted(set(groups.tolist())):
        train, test = groups != value, groups == value
        if len(set(labels[train].tolist())) < 2 or not test.any():
            continue
        mean = x[train].mean(0)
        scale = x[train].std(0)
        scale[scale < 1e-9] = 1.
        train_x = np.clip((x[train]-mean)/scale, -CLIP, CLIP)
        test_x = np.clip((x[test]-mean)/scale, -CLIP, CLIP)
        torch.manual_seed(SEED)
        model = torch.nn.Linear(x.shape[1], 1)
        optimizer = torch.optim.LBFGS(model.parameters(), max_iter=STEPS, history_size=10,
                                      line_search_fn="strong_wolfe", tolerance_grad=1e-10,
                                      tolerance_change=1e-12)
        target = torch.tensor(labels[train].astype(np.float32))

        def closure():
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(torch.tensor(train_x, dtype=torch.float32)).squeeze(-1), target)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            score[test] = torch.sigmoid(model(torch.tensor(test_x, dtype=torch.float32)).squeeze(-1)).numpy()
        held = labels[test]
        folds.append({"group": value, "held_cells": int(test.sum()),
                      "held_positive": int(held.sum()),
                      "auc": (tie_aware_auc(score[test], held)
                              if 0 < int(held.sum()) < int(test.sum()) else None)})
    scored = ~np.isnan(score)
    defined = [fold["auc"] for fold in folds if fold["auc"] is not None]
    return {"name": name, "positive_cells": int(labels.sum()), "negative_cells": int((~labels).sum()),
            "scored_cells": int(scored.sum()), "defined_folds": len(defined),
            "mean_fold_auc": float(np.mean(defined)) if defined else None,
            "pooled_auc": (tie_aware_auc(score[scored], labels[scored]) if scored.any() else None),
            "accuracy_at_half": (float(((score[scored] > .5) == labels[scored]).mean())
                                 if scored.any() else None),
            "folds": folds}


def exact_boards(rows, predicted_locked):
    by_board = {}
    for index, row in enumerate(rows):
        by_board.setdefault(row["sample_id"], []).append(predicted_locked[index] == row["locked"])
    return int(sum(all(values) for values in by_board.values()))


def main():
    require_bounded_job()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", default="m3-occstack-lever-r2-sweep-r1")
    parser.add_argument("--pixel-ceiling", default="m3-occpix-ceiling-r1-r2")
    parser.add_argument("--reference", default="m3-occscale-registration-r2")
    parser.add_argument("--stage", default="m55-column-consensus-read")
    parser.add_argument("--m48", default="m48-geometry-read-r2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()

    ceiling = read(ROOT/"runs"/args.pixel_ceiling/"result.json")
    sweep = read(ROOT/"runs"/args.sweep/"result.json")
    run = ROOT/"runs"/sweep["run"]
    summary = read(run/"summary.json")
    stage_scope = read(ROOT/"docs/evidence"/args.stage/"scope.json")
    reference = read(ROOT/"runs"/args.reference/"result.json")
    if sweep["weights_sha256"] != summary["checkpoint_sha256"] or ceiling["weights_sha256"] != sweep["weights_sha256"]:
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

    # --- stage lattice: committed boxes, recomputed anchors, gated on the published mean ------
    stage, stage_features, displacements = {}, {}, {}
    for sample in order:
        origin, u, v = targets[sample]
        anchored = anchor_lattice(raster(images[sample]), boards[sample])
        stage[sample] = anchored
        displacements[sample] = displacement(anchored, Lattice(origin, u, v))
        stage_features[sample] = cell_features(raster(images[sample]),
                                               Lattice(anchored["origin"], anchored["u"], anchored["v"]))
    stage_mean = round(float(np.mean([displacements[sample] for sample in order])), 6)
    if stage_mean != STAGE_MEAN_DISPLACEMENT:
        raise ValueError(f"the stage lattice does not reproduce the published mean ({stage_mean})")

    fixed = population(reference)
    if len(fixed) != FIXED_CELLS:
        raise ValueError("the fixed population is not the declared 2,986 cells")
    rows, fixed_true_logits = [], []
    for sample, model_cell, target, identity, anchored in fixed:
        if sample not in cursor:
            continue
        rows.append({"sample_id": sample, "group_id": groups[sample], "target": target,
                     "locked": int(bool(anchored)), "feature": stage_features[sample][target]})
        fixed_true_logits.append(float(committed_logits[cursor[sample]+target]))
    if len(rows) != FIXED_CELLS:
        raise ValueError("the fixed population did not close")
    fixed_features = np.vstack([row["feature"] for row in rows])
    fixed_groups = np.array([row["group_id"] for row in rows])
    fixed_stage_logits = list(apply_folds(folds, fixed_features, fixed_groups))
    fixed_true = errors([value > 0 for value in fixed_true_logits], [row["locked"] for row in rows])
    if (fixed_true["true_positive"], fixed_true["false_positive"], fixed_true["false_negative"]) != (
            OCCUPIED_CELLS, FALSE_POSITIVES, FALSE_NEGATIVES):
        raise ValueError("the fixed read does not reproduce 309/16/0 on the fixed population")
    fixed_stage = errors([value > 0 for value in fixed_stage_logits], [row["locked"] for row in rows])
    if exact_boards(rows, np.array([value > 0 for value in fixed_true_logits])) != 19:
        raise ValueError("the fixed read does not reproduce 19/28 raw exact boards")

    # --- the joint head: one softmax over empty / locked / active ------------------------------
    active_cells = {sample: (set(states[sample].active.cells) if states[sample].active.status == "observed"
                             else set()) for sample in order}
    ghost_cells = {sample: (set(states[sample].ghost.cells) if states[sample].ghost.status == "observed"
                            else set()) for sample in order}
    x = np.vstack([row["feature"] for row in rows])
    x_true = np.vstack([true_features[row["sample_id"]][row["target"]] for row in rows])
    y, active_flags, ghost_flags = [], [], []
    for row in rows:
        column, index = row["target"] % 10, row["target"]//10
        point = (column, index)
        is_active, is_ghost = point in active_cells[row["sample_id"]], point in ghost_cells[row["sample_id"]]
        active_flags.append(is_active)
        ghost_flags.append(is_ghost)
        y.append(2 if is_active else 1 if row["locked"] else 0)
    y, active_flags, ghost_flags = np.array(y), np.array(active_flags), np.array(ghost_flags)
    locked_flags = np.array([bool(row["locked"]) for row in rows])
    if np.any(active_flags & locked_flags):
        raise ValueError("an active cell is also a locked cell: the joint classes are ambiguous")
    if np.any(ghost_flags & locked_flags):
        raise ValueError("a ghost cell carries a locked label: the joint classes are ambiguous")
    ghost_layer = ghost_flags & ~active_flags
    y3 = np.where(active_flags, 2, np.where(locked_flags, 1, 0))
    y4 = np.where(active_flags, 2, np.where(locked_flags, 1, np.where(ghost_layer, 3, 0)))

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    group_names = sorted(set(row["group_id"] for row in rows))

    # --- the declared eight-arm grid: lattice x layer classes x weighting ----------------------
    board_indices = [[index for index, row in enumerate(rows) if row["sample_id"] == sample]
                     for sample in order]
    predictions, arms = {}, {}
    for name, lattice, classes, weighting in ARMS:
        matrix = x if lattice == "stage" else x_true
        target = y3 if classes == 3 else y4
        prediction, fold_records = joint_predictions(torch, matrix, target, fixed_groups, classes,
                                                     weighting)
        if not np.all(np.isin(prediction, tuple(range(classes)))):
            raise ValueError(f"{name}: the head did not predict every cell")
        predictions[name] = prediction
        predicted_locked = prediction == 1
        predicted_active = prediction == 2
        head_locked = errors(predicted_locked, [row["locked"] for row in rows])
        layers = layer_metrics(prediction, active_flags, ghost_flags, locked_flags)
        active_block = layers["active"]
        active_block["false_on_empty_distance"] = distances(
            np.where(predicted_active & (y3 == 0) & ~ghost_layer)[0], rows, active_cells)
        active_block["false_on_ghost_distance"] = distances(
            np.where(predicted_active & ghost_layer)[0], rows, active_cells)
        active_block["false_on_locked_distance"] = distances(
            np.where(predicted_active & locked_flags)[0], rows, active_cells)
        exact_head = exact_boards(rows, predicted_locked)
        joint_exact = int(sum(all(prediction[index] == target[index] for index in indices)
                              for indices in board_indices))
        arms[name] = {
            "lattice": lattice, "classes": classes, "weighting": weighting,
            "locked": {"false_positive": head_locked["false_positive"],
                       "false_negative": head_locked["false_negative"],
                       "errors": head_locked["false_positive"]+head_locked["false_negative"],
                       "per_cell_error": (head_locked["false_positive"]
                                          + head_locked["false_negative"])/len(rows)},
            "active": active_block, "ghost": layers["ghost"] if classes == 4 else None,
            "forbidden_active_on_locked": layers["forbidden_active_on_locked"],
            "layer_cells": layers["layers"],
            "exact_locked_boards": exact_head, "joint_exact_boards": joint_exact,
            "confusion": confusion(prediction, target, classes),
            "layer_table": layer_table(prediction, active_flags, ghost_flags, locked_flags, classes),
            "held_class_counts": np.bincount(target, minlength=classes).tolist(),
            "fold_loss_last": [fold["loss_last"] for fold in fold_records],
        }

    # --- the r6 arm must reproduce the committed r6 artifact before any new number is written -----
    reference_run = read(ROOT/"runs"/REFERENCE_RUN)
    r6 = arms["stage_3_inverse"]
    committed_head = reference_run["head"]
    committed_active = committed_head["active"]
    legacy_false_on_empty = int(np.sum((predictions["stage_3_inverse"] == 2) & ~active_flags
                                       & (y3 == 0)))
    legacy_false_on_locked = int(np.sum((predictions["stage_3_inverse"] == 2) & ~active_flags
                                        & (y3 == 1)))
    r6_gate = {
        "locked_errors": r6["locked"]["errors"] == committed_head["locked"]["errors"],
        "active_true_positive": r6["active"]["true_positive"] == committed_active["true_positive"],
        "active_false_positive": r6["active"]["false_positive"] == committed_active["false_positive"],
        "active_false_negative": r6["active"]["false_negative"] == committed_active["false_negative"],
        "legacy_false_on_empty": legacy_false_on_empty == committed_active["false_on_empty"],
        "legacy_false_on_locked": legacy_false_on_locked == committed_active["false_on_locked"],
        "exact_locked_boards": r6["exact_locked_boards"] == committed_head["exact_locked_boards"],
        "joint_exact_boards": r6["joint_exact_boards"] == committed_head["joint_exact_boards"],
        "confusion": r6["confusion"]["rows_true_columns_pred"]
                     == committed_head["confusion"]["rows_true_columns_pred"],
        "fixed_true_operating": fixed_true == reference_run["reproduction"]["fixed_true_operating"],
        "fixed_stage_errors": (fixed_stage["false_positive"]+fixed_stage["false_negative"])
                              == reference_run["fixed_stage"]["error_count"],
    }
    if not all(r6_gate.values()):
        raise ValueError(f"the stage 3-class arm does not reproduce r6: {r6_gate}")

    # --- is active separable from locked by the cell's own patch at all? -------------------------
    separability = {}
    for lattice_name, matrix in (("stage", x), ("true", x_true)):
        for probe, mask, labels_for_probe in (
                ("active_vs_locked", active_flags | locked_flags, active_flags),
                ("ghost_vs_locked", ghost_layer | locked_flags, ghost_layer),
                ("active_vs_ghost", active_flags | ghost_layer, active_flags)):
            if not mask.any():
                continue
            result = binary_probe(torch, matrix[mask], labels_for_probe[mask], fixed_groups[mask],
                                  f"{lattice_name}_{probe}")
            shuffled = np.random.default_rng(SEED).permutation(labels_for_probe[mask])
            result["shuffled_control"] = binary_probe(torch, matrix[mask], shuffled,
                                                      fixed_groups[mask],
                                                      f"{lattice_name}_{probe}_shuffled")
            separability[f"{lattice_name}_{probe}"] = result

    primary = arms[PRIMARY_ARM]
    primary_prediction = predictions[PRIMARY_ARM]
    primary_target = y4
    exact_fixed_stage = exact_boards(rows, np.array([value > 0 for value in fixed_stage_logits]))
    exact_fixed_true = exact_boards(rows, np.array([value > 0 for value in fixed_true_logits]))
    r6_active = r6["active"]
    false_active_layers = {"total": r6_active["false_positive"],
                           "on_empty": r6_active["false_on_empty"],
                           "on_ghost": r6_active["false_on_ghost"],
                           "on_locked": r6_active["false_on_locked"]}

    board_rows = []
    for sample, indices in zip(order, board_indices):
        own = [rows[index] for index in indices]
        board_rows.append({
            "sample_id": sample, "group_id": groups[sample], "cells": len(indices),
            "head_locked_errors": int(sum((primary_prediction[index] == 1) != bool(rows[index]["locked"])
                                          for index in indices)),
            "head_exact_locked": bool(all((primary_prediction[index] == 1) == bool(rows[index]["locked"])
                                          for index in indices)),
            "head_joint_exact": bool(all(primary_prediction[index] == primary_target[index]
                                         for index in indices)),
            "r6_locked_errors": int(sum((predictions["stage_3_inverse"][index] == 1)
                                        != bool(rows[index]["locked"]) for index in indices)),
            "fixed_stage_locked_errors": int(sum((bool(fixed_stage_logits[index] > 0) != bool(rows[index]["locked"]))
                                                 for index in indices)),
            "fixed_stage_exact_locked": bool(all(bool(fixed_stage_logits[index] > 0) == bool(rows[index]["locked"])
                                                 for index in indices)),
            "active_true": int(active_flags[indices].sum()),
            "ghost_true": int(ghost_layer[indices].sum()),
            "active_predicted": int((primary_prediction[indices] == 2).sum()),
            "ghost_predicted": int((primary_prediction[indices] == 3).sum()),
            "displacement_cells": displacements[sample],
            "cells_locked": int(sum(row["locked"] for row in own)),
        })

    report = {
        "status": "passed",
        "instrument": "joint-layer-read",
        "question": ("Which term makes the learned joint active/locked head lose the 16-error baseline "
                     "at the stage lattice - the lattice, the ghost layer it cannot express, its class "
                     "weighting, or the cell-local feature support - and does a ghost-aware head recover it?"),
        "scope": ("Read-only w.r.t. the corpus and the model. One linear 30->n softmax over the same 28 "
                  "v3 boards' anchored cells; leave-one-ancestry-group-out; an eight-arm attribution grid "
                  "(stage/true lattice x 3/4 classes x inverse/uniform weights) plus a cell-local "
                  "separability probe. The fixed statistic is teacher/control only. Not a deployable-"
                  "lattice claim, not a complete-state result, not a real-image result."),
        "provenance": {"pixel_ceiling": args.pixel_ceiling, "sweep": args.sweep, "run": sweep["run"],
                       "reference_population": args.reference, "stage_geometry": args.stage,
                       "weights_sha256": ceiling["weights_sha256"],
                       "sources": {name: digest(ROOT/name) for name in SOURCES}},
        "population": {"fixed_cells": len(rows), "boards": len(order),
                       "active_cells_total": int(sum(len(value) for value in active_cells.values())),
                       "active_cells_scored": int(active_flags.sum()),
                       "ghost_cells_total": int(sum(len(value) for value in ghost_cells.values())),
                       "ghost_cells_scored": int(ghost_flags.sum()),
                       "component_cells_with_locked_label": int((active_flags & locked_flags).sum())},
        "reproduction": {"labels_match": True, "features_match": int(sum(hashes.values())),
                         "fixed_logit_max_abs_difference": reproduction,
                         "fixed_true_operating": fixed_true,
                         "stage_mean_displacement": stage_mean,
                         "stage_mean_displacement_source": STAGE_MEAN_DISPLACEMENT},
        "stage_geometry": {"mean_magnitude": stage_mean,
                           "per_board": {sample: displacements[sample] for sample in order}},
        "head": {"definition": ("one linear 30->n softmax per cell; the primary arm is 4-class "
                                "empty/locked/active/ghost with uniform (maximum-likelihood) weights; "
                                "locked, active and ghost are the argmax of the same distribution, "
                                "never a post-hoc mask"),
                 "primary_arm": PRIMARY_ARM,
                 "optimizer": {"name": "LBFGS", "line_search": "strong_wolfe", "steps": STEPS, "seed": SEED},
                 "split": {"design": "leave-one-ancestry-group-out", "groups": group_names},
                 "arms": arms,
                 "active": primary["active"], "locked": primary["locked"],
                 "ghost": primary["ghost"], "confusion": primary["confusion"],
                 "layer_table": primary["layer_table"],
                 "exact_locked_boards": primary["exact_locked_boards"],
                 "joint_exact_boards": primary["joint_exact_boards"],
                 "r6_reproduction": {"run": REFERENCE_RUN, "gates": r6_gate}},
        "fixed_true": {"error_count": 16, "errors": fixed_true, "exact_locked_boards": exact_fixed_true,
                       "component_oracle_boards": 28},
        "fixed_stage": {"errors": fixed_stage,
                        "error_count": fixed_stage["false_positive"]+fixed_stage["false_negative"],
                        "per_cell_error": (fixed_stage["false_positive"]+fixed_stage["false_negative"])/len(rows),
                        "exact_locked_boards": exact_fixed_stage},
        "attribution": {
            "primary_arm": PRIMARY_ARM,
            "r6_false_active_layers": false_active_layers,
            "r6_false_active_share_on_ghost": (false_active_layers["on_ghost"]
                                               / max(1, false_active_layers["total"])),
            "separability": separability,
            "arms": arms,
        },
        "verdict": {"primary_arm": PRIMARY_ARM,
                    "head_locked_errors": primary["locked"]["errors"], "fixed_true_errors": 16,
                    "fixed_stage_errors": fixed_stage["false_positive"]+fixed_stage["false_negative"],
                    "r6_locked_errors": r6["locked"]["errors"],
                    "versus_fixed_true": ("beat" if primary["locked"]["errors"] < 16 else "tie"
                                          if primary["locked"]["errors"] == 16 else "lose"),
                    "versus_r6": ("beat" if primary["locked"]["errors"] < r6["locked"]["errors"] else "tie"
                                  if primary["locked"]["errors"] == r6["locked"]["errors"] else "lose"),
                    "versus_fixed_stage_cells": ("beat" if primary["locked"]["errors"] < fixed_stage["false_positive"]+fixed_stage["false_negative"]
                                                 else "tie" if primary["locked"]["errors"] == fixed_stage["false_positive"]+fixed_stage["false_negative"]
                                                 else "lose"),
                    "versus_fixed_stage_exact_boards": ("beat" if primary["exact_locked_boards"] > exact_fixed_stage else "tie"
                                                        if primary["exact_locked_boards"] == exact_fixed_stage else "lose"),
                    "versus_raw_exact_boards": ("beat" if primary["exact_locked_boards"] > 19 else "tie"
                                                if primary["exact_locked_boards"] == 19 else "lose"),
                    "versus_component_oracle_boards": ("beat" if primary["exact_locked_boards"] > 28 else "tie"
                                                       if primary["exact_locked_boards"] == 28 else "lose"),
                    "active_has_no_fixed_counterpart": True,
                    "plain": (f"primary {PRIMARY_ARM} reads {primary['locked']['errors']} locked errors vs the "
                              f"16-error fixed read and r6's {r6['locked']['errors']}; active precision "
                              f"{primary['active']['precision']:.3f}, recall {primary['active']['recall']:.3f}")},
        "boards": board_rows,
        "abandoned": [
            {"arm": "true-lattice head diagnostic, anchored-cell feature pairing", "run": "runs/joint-layer-read-r3.json",
             "measured": {"locked_errors": 34, "active_precision": 0.476, "active_recall": 0.571,
                          "false_on_locked": 22, "exact_locked_boards": 16},
             "reason": ("the registration mapping is a full permutation (0/200 identity), so the anchored-cell "
                        "feature pairing is not the fixed read's model-cell pairing; the number cannot be attributed "
                        "to geometry and is not used")},
            {"arm": "true-lattice head diagnostic, model-cell feature pairing", "run": "runs/joint-layer-read-r4.json",
             "measured": {"locked_errors": 352, "active_precision": 0.011, "active_recall": 0.029,
                          "loss_last": 0.873, "exact_locked_boards": 3},
             "reason": ("LBFGS did not fit this pairing (weighted loss 0.87 against 0.14 for the stage head); "
                        "the run is retained and not used")}],
        "limits": ["one linear head per arm, one seed per fold, 12 groups; no nonlinear or seed spread",
                   "the stage lattice is the M55 instrument, recomputed from committed boxes",
                   "the ghost class is declared by the active piece's drop projection; overlapping active cells take the active label",
                   "the anchored subset is 2,986 of 5,600 cells, so a board's exactness is over its scored cells",
                   "three of the twelve held-out groups contain no active cell; active recall is measured on the other nine groups",
                   "the separability probes are diagnostics over the same thirty local colour features; they are not a shipped read"],
        "elapsed_seconds": time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"population": report["population"], "reproduction": report["reproduction"],
                      "fixed_true": report["fixed_true"], "fixed_stage": report["fixed_stage"],
                      "r6_gate": r6_gate, "verdict": report["verdict"],
                      "arms": {name: {"locked_errors": block["locked"]["errors"],
                                      "active_precision": block["active"]["precision"],
                                      "active_recall": block["active"]["recall"],
                                      "forbidden": block["forbidden_active_on_locked"],
                                      "exact_boards": block["exact_locked_boards"],
                                      "joint_exact": block["joint_exact_boards"]}
                               for name, block in arms.items()},
                      "separability": {name: {"mean_fold_auc": block["mean_fold_auc"],
                                              "pooled_auc": block["pooled_auc"],
                                              "control": block["shuffled_control"]["mean_fold_auc"]}
                                       for name, block in separability.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
