"""EXP-141: does giving the refitted read-out its column's context lift the 0.685 imitation cap?

EXP-140 measured imitation flat over a `7x` fit ladder - `0.685569`, `0.684346`, `0.685966` - and read
the cap as the per-cell linear head's form: a cell's own `64` frozen features cannot carry a
whole-column constraint however much data they see.  This card changes only what the head may see per
cell, at one budget (`180` boards per training client, EXP-140's saturation rung), and asks two
questions that are judged separately: does the column's context lift imitation of the teacher materially
above the flat line, and if it does, does the lift move cross-client transfer at all?

The view: a cell's own `x(r, c)` plus its column's mean `m(c) = mean over the 20 rows of x(r, c)`.  A
*linear* read-out can only use a column feature as a per-column additive term, because the column
block's weights are shared by every cell of the column, so every head of this kind is "per-cell linear
read plus a learned per-column offset", and `m(c)` is that offset's basis.  The offset is fitted against
the same teacher on the same boards, with the cell weights held at EXP-140's own fit - reproduced
exactly as a gate - so the two arms differ only in whether the head can see its column at all.  A joint
refit that also lets the cell weights move is the same class with more freedom; it is not run here
(fitting `128` features at this penalty was unstable on the smoke sample), so a refusal this card
returns is a refusal of the offset given the cell-only fit.

Nothing in the view is derived from the projection, the exact constraint or any per-board adjustment:
`m(c)` is an average of the same board's frozen features, computable at inference from one board's own
pixels.  Inference is `logit > 0`: no threshold, no surface rule.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import constrained, json_ready
from exp139_surface_distillation import Features, fit_logistic
from tetris_vision.state import Lattice

RULED = ("own", "truth")
BOARDS = 40
BUDGET = 180          # boards per training client: EXP-140's saturation rung
COMMON = 60           # boards per client in the constant imitation population
VIEWS = ("cell", "column")
BAR = {"frame": "own",
       "base_pooled_f1": 0.4556379977009091,
       "base_pooled_f1_truth": 0.5224876680530032,
       "projection_pooled_f1": 0.5043896321070235,
       "projection_pooled_f1_truth": 0.5562048133108844,
       # Corrected by V-365/V-366: the earlier `0.684346`/`0.470887`/`0.295636` were measured through a
       # scrambled feature slice and an un-un-standardised install, so this card's reference is EXP-140's
       # corrected re-run at the same `540` boards. The rule is unchanged - `0.020` above the cell cap -
       # and it is stricter than the constant it replaces, not looser.
       "cell_imitation": 0.9396506146314406,
       "cell_pooled_f1": 0.4861244019138756,
       "cell_control_pooled_f1": 0.5400303927057506,
       "imitation_rise_min": 0.020,
       "imitation_client_rise_min": 0.020,
       "imitation_bar": 0.9596506146314406,     # cell cap 0.939651 + 0.020
       "transfer_margin": 0.020,
       "transfer_pooled_min": 0.475638,          # 0.455638 + 0.020
       "transfer_board_median_min": 0.418020,    # 0.398020 + 0.020
       "transfer_client_median_min": {"realmatch_fourtris": 0.460476,
                                      "realmatch_fourwide": 0.369613,
                                      "realmatch_blueprint": 0.523012},
       "transfer_truth_min": 0.542488,           # 0.522488 + 0.020
       "attribution_slack": 0.020,
       "note": ("every threshold is prior record plus this programme's `0.020` floor: the imitation bar"
                " is EXP-140's `0.684346` and the transfer bars are EXP-139's shipped-head numbers. A"
                " lift that does not move transfer is the representation answer; a transfer that moves"
                " without the lift would mean the two were never the same quantity")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def design(features):
    """The cell's own `64` frozen features, one row per cell, in the head's own cell order."""
    rows, columns, dimension = features.shape
    return features.reshape(rows*columns, dimension)


def column_means(features):
    """`m(c)`: the mean over the 20 rows of a cell's own column, one row per cell."""
    rows, columns, dimension = features.shape
    means = features.mean(axis=0)
    return np.tile(means[None, :, :], (rows, 1, 1)).reshape(rows*columns, dimension)


def fit_offset(mean_design, offset, labels, lam=1e-3, iterations=25, tolerance=1e-9):
    """Fit the per-column offset `g . m(c) + g0` on top of a fixed cell logit, by Newton steps.

    `offset` is the fixed part `w . x + b` for every cell, so this is the same penalised logistic fit
    EXP-139 used, with the cell read-out held rather than refitted.
    """
    rows = mean_design.shape[0]
    design = np.concatenate((mean_design, np.ones((rows, 1))), axis=1)
    penalty = np.full(design.shape[1], lam)
    penalty[-1] = 1e-9
    weights = np.zeros(design.shape[1])
    for step in range(iterations):
        scores = offset+design @ weights
        probabilities = 1.0/(1.0+np.exp(-scores))
        gradient = design.T @ (probabilities-labels)+penalty*weights
        curvature = probabilities*(1.0-probabilities)+1e-9
        hessian = (design*curvature[:, None]).T @ design+np.diag(penalty)
        update = np.linalg.solve(hessian, gradient)
        weights = weights-update
        if float(np.max(np.abs(update))) < tolerance:
            break
    return weights[:-1], float(weights[-1]), step+1


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp141-column-context.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)
    started = time.perf_counter()

    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    blocks = {client.name: [] for client in training}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            continue
        for index in range(arguments.budget):
            seed = 600000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            teacher = constrained(cells["logits"].numpy(), visible, visible)
            blocks[client.name].append({"features": features.astype(np.float64),
                                        "visible": visible, "teacher": teacher, "truth": truth})
        print(f"  fit corpus {client.name} {arguments.budget}/{arguments.budget}", flush=True)

    cells_all = np.concatenate([design(block["features"])[block["visible"].ravel()]
                                for name in blocks for block in blocks[name]])
    means_all = np.concatenate([column_means(block["features"])[block["visible"].ravel()]
                                for name in blocks for block in blocks[name]])
    labels_all = {"teacher": np.concatenate([block["teacher"][block["visible"]] for name in blocks
                                             for block in blocks[name]]).astype(np.float64),
                  "control": np.concatenate([block["truth"][block["visible"]] for name in blocks
                                             for block in blocks[name]]).astype(np.float64)}
    cell_mean, cell_deviation = cells_all.mean(0), cells_all.std(0)+1e-9
    mean_mean, mean_deviation = means_all.mean(0), means_all.std(0)+1e-9
    heads = {}
    fit_diagnostics = {"cells": int(cells_all.shape[0])}
    for target in ("teacher", "control"):
        # EXP-140's own fit, unchanged: this arm has to reproduce that run exactly.
        weight, bias, steps = fit_logistic((cells_all-cell_mean)/cell_deviation, labels_all[target])
        fixed = ((cells_all-cell_mean)/cell_deviation) @ weight+bias
        offset, offset_bias, offset_steps = fit_offset((means_all-mean_mean)/mean_deviation,
                                                       fixed, labels_all[target])
        heads[target] = {"cell": (weight, bias), "offset": (offset, offset_bias)}
        fit_diagnostics[target] = {
            "cell_iterations": steps,
            "cell_train_f1": float(f1(labels_all[target] > 0.5, fixed > 0)),
            "offset_iterations": offset_steps,
            "offset_norm": float(np.linalg.norm(offset)),
            "offset_train_f1": float(f1(labels_all[target] > 0.5,
                                        fixed+((means_all-mean_mean)/mean_deviation) @ offset
                                        + offset_bias > 0))}
        print(f"  fit {target}: cell {fit_diagnostics[target]['cell_train_f1']:.6f} / "
              f"offset {fit_diagnostics[target]['offset_train_f1']:.6f}", flush=True)

    def logits(target, view, features):
        """The read-out's logit grid on one board's captured features, for the given view."""
        weight, bias = heads[target]["cell"]
        flat = ((design(features)-cell_mean)/cell_deviation) @ weight+bias
        if view == "column":
            offset, offset_bias = heads[target]["offset"]
            flat = flat+((column_means(features)-mean_mean)/mean_deviation) @ offset+offset_bias
        return flat.reshape(features.shape[0], features.shape[1])

    # ---- imitation on the constant low-rung population, so only the view changes ----
    imitation = {}
    for view in VIEWS:
        per_client = {}
        for name in blocks:
            scores, labels = [], []
            for block in blocks[name][:COMMON]:
                predicted = (logits("teacher", view, block["features"]) > 0) & block["visible"]
                scores.append(predicted[block["visible"]])
                labels.append(block["teacher"][block["visible"]])
            per_client[name] = float(f1(np.concatenate(labels), np.concatenate(scores)))
        imitation[view] = {"per_client": per_client,
                           "mean": float(np.mean(list(per_client.values())))}

    # ---- decision population ----
    boards = []
    pooled = {frame: {"base": [], "projection": []} | {f"{view}_{target}": []
                                                       for view in VIEWS
                                                       for target in ("teacher", "control")}
              for frame in RULED}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            truth_frame = lattice_dict(drawn.state.board.lattice)
            granted = {"own": None,
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed, "arms": {}}
            for frame in RULED:
                cells, features = capture.read(read, drawn.image,
                                               None if frame == "own" else granted[frame])
                visible = cells["visible"].numpy()
                logit = cells["logits"].numpy()
                base = (logit > 0) & visible
                projection = constrained(logit, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                for view in VIEWS:
                    for target in ("teacher", "control"):
                        predicted = (logits(target, view, features) > 0) & visible
                        record["arms"][frame][f"f1_{view}_{target}"] = float(f1(truth, predicted))
                        pooled[frame][f"{view}_{target}"].append((truth[visible],
                                                                  predicted[visible]))
            boards.append(record)
        print(f"  read {client.name} {arguments.boards}/{arguments.boards}", flush=True)
    capture.close()

    totals = {}
    for frame in RULED:
        rows = [board["arms"][frame] for board in boards]
        totals[frame] = {name: pooled_f1(pairs) for name, pairs in pooled[frame].items()}
        totals[frame]["base_board_median"] = float(np.median([row["f1_base"] for row in rows]))
        for view in VIEWS:
            for target in ("teacher", "control"):
                key = f"f1_{view}_{target}"
                totals[frame][f"{view}_{target}_board_median"] = float(np.median([row[key]
                                                                                 for row in rows]))
                totals[frame][f"{view}_{target}_client_median"] = {
                    client.name: float(np.median([board["arms"][frame][key] for board in boards
                                                  if board["client"] == client.name]))
                    for client in REAL_MATCH_CLIENTS_V4 if client.held_out}
        totals[frame]["base_client_median"] = {
            client.name: float(np.median([board["arms"][frame]["f1_base"] for board in boards
                                          if board["client"] == client.name]))
            for client in REAL_MATCH_CLIENTS_V4 if client.held_out}

    gates = {"base_reproduced": bool(abs(totals["own"]["base"]-BAR["base_pooled_f1"]) <= 1e-12),
             "projection_reproduced": bool(abs(totals["own"]["projection"]
                                               - BAR["projection_pooled_f1"]) <= 1e-12),
             "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                     - BAR["projection_pooled_f1_truth"]) <= 1e-12),
             "base_truth_reproduced": bool(abs(totals["truth"]["base"]
                                               - BAR["base_pooled_f1_truth"]) <= 1e-12),
             "cell_view_reproduces_exp140": bool(
                 abs(imitation["cell"]["mean"]-BAR["cell_imitation"]) <= 1e-6
                 and abs(totals["own"]["cell_teacher"]-BAR["cell_pooled_f1"]) <= 1e-6
                 and abs(totals["own"]["cell_control"]-BAR["cell_control_pooled_f1"]) <= 1e-6)}

    rise = imitation["column"]["mean"]-imitation["cell"]["mean"]
    client_rises = {name: imitation["column"]["per_client"][name]-imitation["cell"]["per_client"][name]
                    for name in imitation["cell"]["per_client"]}
    cap_checks = {"imitation_cell": imitation["cell"]["mean"],
                  "imitation_column": imitation["column"]["mean"],
                  "rise": float(rise), "client_rises": client_rises,
                  "rise_clears_floor": bool(rise >= BAR["imitation_rise_min"]),
                  "client_rises_clear_floor": bool(all(value >= BAR["imitation_client_rise_min"]
                                                       for value in client_rises.values()))}
    transfer_checks = {
        "pooled": totals["own"]["column_teacher"],
        "pooled_clears_baseline": bool(totals["own"]["column_teacher"] >= BAR["transfer_pooled_min"]),
        "board_median": totals["own"]["column_teacher_board_median"],
        "board_median_clears": bool(totals["own"]["column_teacher_board_median"]
                                    >= BAR["transfer_board_median_min"]),
        "client_medians": totals["own"]["column_teacher_client_median"],
        "client_medians_clear": bool(all(
            totals["own"]["column_teacher_client_median"][name] >= threshold
            for name, threshold in BAR["transfer_client_median_min"].items())),
        "truth_frame": totals["truth"]["column_teacher"],
        "truth_frame_clears": bool(totals["truth"]["column_teacher"] >= BAR["transfer_truth_min"]),
        "attribution_gap": float(totals["own"]["column_teacher"]-totals["own"]["cell_teacher"]),
        "attribution_holds": bool(totals["own"]["column_teacher"]
                                  >= totals["own"]["cell_teacher"]-BAR["attribution_slack"]),
    }
    cap_claim = bool(cap_checks["rise_clears_floor"] and cap_checks["client_rises_clear_floor"])
    transfer_claim = bool(transfer_checks["pooled_clears_baseline"]
                          and transfer_checks["board_median_clears"]
                          and transfer_checks["client_medians_clear"]
                          and transfer_checks["truth_frame_clears"]
                          and transfer_checks["attribution_holds"])
    claims = {
        "imitation_cap": {"claim": ("the column's context lifts imitation of the teacher at least "
                                    "0.020 above the cell-only cap, on every training client"),
                          "verdict": "lifts" if cap_claim else "refused", "checks": cap_checks},
        "transfer": {"claim": ("the lifted cap clears the shipped baseline by 0.020 pooled, at the "
                               "board median, on every client's median and at the exact frame"),
                     "verdict": "clears" if transfer_claim else "refused",
                     "checks": transfer_checks},
        "reading": ("a lift that does not move transfer is the representation answer (the offset is "
                    "representable, its consequence is not recoverable across clients); no lift at all "
                    "means a per-column additive term is not enough to carry the surface, and the "
                    "distillation route is closed at this read-out for every context of this class"),
    }
    report = {"experiment": "EXP-141", "git": git_state(),
              "question": ("does the column's context lift the 0.685 imitation cap, and does a lift "
                           "move cross-client transfer?"),
              "bar": BAR, "gates": gates, "claims": claims,
              "imitation": imitation, "totals": totals, "fit": fit_diagnostics,
              "feature": {"view_cell": "x(r, c), the published head's 64-dim input at that cell",
                          "view_column": ("x(r, c) with a learned per-column offset g . m(c) + g0, "
                                          "m(c) = mean over the 20 rows of x(r, c) on that cell's own "
                                          "column, both from one forward pass on that board's pixels"),
                          "class_note": ("a linear read-out can only use column features as a "
                                         "per-column additive term, so the offset is the whole class; "
                                         "the cell weights are held at EXP-140's fit so the arms differ "
                                         "only in the view, and a joint refit is untested here"),
                          "deployability": ("no projection, no exact constraint, no per-board "
                                            "adjustment: the mean is an average of the same board's "
                                            "frozen features, computed at inference")},
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "imitation_population_boards_per_client": COMMON,
                             "held_out_boards": len(boards)},
              "boards_detail": boards, "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "claims": claims,
                      "totals": {frame: {key: value for key, value in totals[frame].items()
                                         if not isinstance(value, dict)}
                                 for frame in RULED}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
