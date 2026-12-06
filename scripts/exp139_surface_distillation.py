"""EXP-139: can a shipped read-out bank the surface projection's gain, or is it the teacher's alone?

EXP-138 measured a deterministic projection of the shipped read onto the boards' surface family (a
column is a bottom prefix of occupied cells) at `0.504390` pooled F1 - `+0.048752` over the shipped
`0.455638` - and refused it as a shipped rule because the prior is false on `71` of `120` boards.
Its next question is this card's claim: is that `0.504390` information a *learned* read-out can
extract, or is the gain only obtainable by applying the exact constraint?  The constraint is allowed
at *fit time* only.  At inference the student is a plain linear read-out, `logit > 0`, with no
surface rule, no per-board adjustment and no threshold of any kind.

Arms, on the same `120` held-out boards every prior card used:

* ``base``          - the shipped head at the shipped `0.0` crossing (gate: `0.4556379977` at `1e-12`);
* ``projection``    - EXP-138's deterministic surface constraint on the shipped logits, every cell
  (gate: `0.5043896321070235` at `1e-12`, `0.5562048133108844` at the exact frame);
* ``student``       - the card's claim: the frozen checkpoint's per-cell features with the published
  `Linear(64, 1)` head replaced by one fitted on the three *training* clients against the
  projection's own decisions;
* ``student_truth`` - declared attribution control: the same fit against the corpus truth, so a gain
  can be attributed to the structural targets rather than to the refit.

Nothing in `src/` changes: the read-out is the head module the checkpoint already has, and the fit is a
frozen-read refit of it.  The fit population is the three training clients and the decision population
is the three held-out ones - the fewer-data/stricter case the programme's own rule prefers, stated
rather than implied.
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
from tetris_vision.runtime import ImageParser, occupancy_at_frame
from tetris_vision.state import Lattice
from exp135_head_at_frame import (ARCHETYPE_ORDER, corrected, f1, lattice_dict,
                                  truth_grid)
from exp138_refusal_rule import constrained, json_ready

ROWS, COLUMNS = 20, 10
RULED = ("own", "truth")
BOARDS = 40
FIT_BOARDS = 60
LAMBDA = 1e-3
ITERATIONS = 25
TOLERANCE = 1e-9
BAR = {"frame": "own",
       "base_pooled_f1": 0.4556379977009091,
       "projection_pooled_f1": 0.5043896321070235,
                     "projection_pooled_f1_truth": 0.5562048133108844,
       "base_pooled_f1_truth": 0.5224876680530032,
       "gain_over_projection_min": 0.020,
       "board_median_gain_min": 0.020,
       "client_median_gain_min": 0.0,
       "client_share_max": 0.50,
       "truth_frame_gain_min": 0.020,
       "attribution_slack": 0.020,
       "note": ("the teacher can never ship, so a student that merely matches it is a tie and the"
                " projection stays the better comparison: the gain over `0.504390` must clear this"
                " programme's `0.020` F1 claim floor on the pooled figure, on the median board and at"
                " the exact frame, and no client may supply more than half of it. A refit without the"
                " structural targets may be at most `0.020` behind, or the fit rather than the surface"
                " family is what helped")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


class Features:
    """The frozen trunk's per-cell input to the published occupancy head, captured at the last stage."""

    def __init__(self, model):
        self.model = model
        self.captured = []
        self.handle = model.occupancy.register_forward_pre_hook(self._hook)

    def _hook(self, module, arguments):
        self.captured.append(arguments[0].detach().cpu())

    def read(self, parser, image, lattice=None):
        """The captured features with the frame's own cells, in the head's own cell order (V-366).

        The head's input is `(cells, dimension)` with the board's `20 x 10` cells first and its padding
        appended, so the grid is `reshape(-1, COLUMNS)[:ROWS]`.  Reshaping to `(ROWS, -1)[:, :COLUMNS]`
        instead takes a `13`-wide stride across a `10`-wide board and scrambles the cells: this module
        did that until the capture was checked against the shipped head's own logits, which it failed
        to reproduce (correlation `0.50`).  `tests/test_feature_capture.py` pins the identity.
        """
        self.captured.clear()
        cells = occupancy_at_frame(parser, image, lattice)
        flat = self.captured[-1].numpy()[0]
        if flat.shape[0] < ROWS*COLUMNS:
            raise RuntimeError(f"the head saw {flat.shape[0]} cells, fewer than the board's {ROWS*COLUMNS}")
        return cells, flat.reshape(-1, COLUMNS, self.dimension)[:ROWS]

    @property
    def dimension(self):
        return int(self.model.occupancy.in_features)

    def close(self):
        self.handle.remove()


def fit_logistic(features, targets, lam=LAMBDA, iterations=ITERATIONS, tolerance=TOLERANCE):
    """Plain L2 logistic regression by Newton steps, so the fit is reproducible without a library."""
    design = np.concatenate((features, np.ones((features.shape[0], 1))), axis=1)
    penalty = np.full(design.shape[1], lam)
    penalty[-1] = 1e-9
    weights = np.zeros(design.shape[1])
    for step in range(iterations):
        scores = design @ weights
        probabilities = 1.0/(1.0+np.exp(-scores))
        gradient = design.T @ (probabilities-targets)+penalty*weights
        curvature = probabilities*(1.0-probabilities)+1e-9
        hessian = (design*curvature[:, None]).T @ design+np.diag(penalty)
        update = np.linalg.solve(hessian, gradient)
        weights = weights-update
        if float(np.max(np.abs(update))) < tolerance:
            break
    return weights[:-1], float(weights[-1]), step+1


def install(model, weight, bias, mean=None, deviation=None):
    """Place a fitted head in the published module, un-standardising it first (V-365).

    `fit_logistic` returns weights in the design it was handed, and every card in this line hands it a
    standardised design, so installing those weights unchanged evaluates `w . (x - mean)/sd + b` as if
    it were `w . x + b`: a different function, whose held-out numbers are not the fitted read-out's.
    Passing the same `mean` and `deviation` used for the fit installs the raw map
    `(w/sd) . x + (b - mean . (w/sd))`, which is exactly what the offline `as_logits` computes.
    """
    if mean is not None and deviation is not None:
        raw = weight/deviation
        bias = bias-float(mean @ raw)
        weight = raw
    with torch.no_grad():
        model.occupancy.weight.copy_(torch.tensor(weight[None, :], dtype=model.occupancy.weight.dtype))
        model.occupancy.bias.fill_(bias)


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-boards", type=int, default=FIT_BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp139-surface-distillation.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the checkpoint's occupancy head is {type(model.occupancy).__name__}, "
                         "not the published Linear(dimension, 1) this card refits")
    capture = Features(model)
    published = (model.occupancy.weight.detach().clone(), model.occupancy.bias.detach().clone())

    def restore():
        with torch.no_grad():
            model.occupancy.weight.copy_(published[0])
            model.occupancy.bias.copy_(published[1])

    started = time.perf_counter()

    # ---- fit population: the three training clients, targets from the teacher and from truth ----
    fit_features, fit_projection, fit_truth, fit_diagnostics = [], [], [], {"boards": 0}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            continue
        for index in range(arguments.fit_boards):
            seed = 600000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            logits = cells["logits"].numpy()
            teacher = constrained(logits, visible, visible)
            fit_features.append(features[visible])
            fit_projection.append(teacher[visible].astype(np.float64))
            fit_truth.append(truth[visible].astype(np.float64))
            fit_diagnostics["boards"] += 1
        print(f"  fit {client.name} {arguments.fit_boards}/{arguments.fit_boards}", flush=True)
    features = np.concatenate(fit_features).astype(np.float64)
    projection_targets = np.concatenate(fit_projection)
    truth_targets = np.concatenate(fit_truth)
    mean, deviation = features.mean(0), features.std(0)+1e-9
    standardised = (features-mean)/deviation
    student_weight, student_bias, student_steps = fit_logistic(standardised, projection_targets)
    control_weight, control_bias, control_steps = fit_logistic(standardised, truth_targets)

    def as_logits(weight, bias, block):
        return ((block-mean)/deviation) @ weight+bias

    fit_diagnostics.update({
        "cells": int(features.shape[0]), "features": int(features.shape[1]),
        "lambda": LAMBDA, "iterations_student": student_steps, "iterations_control": control_steps,
        "train_f1_student_vs_projection": float(f1(projection_targets > 0.5,
                                                  as_logits(student_weight, student_bias, features) > 0)),
        "train_f1_student_vs_truth": float(f1(truth_targets > 0.5,
                                             as_logits(student_weight, student_bias, features) > 0)),
        "train_f1_control_vs_truth": float(f1(truth_targets > 0.5,
                                              as_logits(control_weight, control_bias, features) > 0)),
    })
    capture.close()

    # ---- decision population: the same `120` held-out boards, shipped head first, then the refits ----
    boards = []
    refit = {frame: {arm: [] for arm in ("student", "student_truth")} for frame in RULED}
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
            own_cells = occupancy_at_frame(read, drawn.image, None)
            granted = {"own": None,
                       "corrected": (None if own_cells["lattice"] is None
                                     else corrected(lattice_dict(own_cells["lattice"]))),
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed, "arms": {}}
            restore()
            for arm in RULED:
                cells = (own_cells if arm == "own"
                         else occupancy_at_frame(read, drawn.image, granted[arm]))
                visible = cells["visible"].numpy()
                logits = cells["logits"].numpy()
                base = (logits > 0) & visible
                projection = constrained(logits, visible, visible)
                record["arms"][arm] = {
                    "f1_base": float(f1(truth, base)),
                    "f1_projection": float(f1(truth, projection)),
                    "pooled_base": (truth[visible], base[visible]),
                    "pooled_projection": (truth[visible], projection[visible]),
                }
            # The refit reads: the same two frames, the learned head in place of the published one.
            for arm in RULED:
                targets = record["arms"][arm]
                for name, (weight, bias) in (("student", (student_weight, student_bias)),
                                             ("student_truth", (control_weight, control_bias))):
                    install(model, weight, bias, mean, deviation)
                    cells = (occupancy_at_frame(read, drawn.image, None) if arm == "own"
                             else occupancy_at_frame(read, drawn.image, granted[arm]))
                    visible = cells["visible"].numpy()
                    predicted = (cells["logits"].numpy() > 0) & visible
                    targets[f"f1_{name}"] = float(f1(truth, predicted))
                    refit[arm][name].append((truth[visible], predicted[visible]))
            restore()
            boards.append(record)
        print(f"  read {client.name} {arguments.boards}/{arguments.boards}", flush=True)

    totals = {"own": {}, "truth": {}}
    for frame in RULED:
        rows = [board["arms"][frame] for board in boards]
        totals[frame].update({
            "base": float(f1(np.concatenate([row["pooled_base"][0] for row in rows]),
                             np.concatenate([row["pooled_base"][1] for row in rows]))),
            "projection": pooled_f1([row["pooled_projection"] for row in rows]),
            "student": pooled_f1(refit[frame]["student"]),
            "student_truth": pooled_f1(refit[frame]["student_truth"]),
        })

    shipped_frame = totals[BAR["frame"]]
    gates = {"base_reproduced": bool(abs(shipped_frame["base"]-BAR["base_pooled_f1"]) <= 1e-12),
             "projection_reproduced": bool(abs(shipped_frame["projection"]-BAR["projection_pooled_f1"]) <= 1e-12),
             "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                     - BAR["projection_pooled_f1_truth"]) <= 1e-12),
             "base_truth_reproduced": bool(abs(totals["truth"]["base"]
                                               - BAR["base_pooled_f1_truth"]) <= 1e-12)}
    gain = shipped_frame["student"]-shipped_frame["projection"]
    board_gains = [board["arms"][BAR["frame"]]["f1_student"]-board["arms"][BAR["frame"]]["f1_projection"]
                   for board in boards]
    clients = {}
    for client in REAL_MATCH_CLIENTS_V4:
        if not client.held_out:
            continue
        rows = [board for board in boards if board["client"] == client.name]
        gains = [row["arms"][BAR["frame"]]["f1_student"]-row["arms"][BAR["frame"]]["f1_projection"]
                 for row in rows]
        students = np.concatenate([refit[BAR["frame"]]["student"][position][1]
                                   for position, board in enumerate(boards)
                                   if board["client"] == client.name])
        truths = np.concatenate([refit[BAR["frame"]]["student"][position][0]
                                 for position, board in enumerate(boards)
                                 if board["client"] == client.name])
        projections = np.concatenate([row["arms"][BAR["frame"]]["pooled_projection"][1] for row in rows])
        projections_truth = np.concatenate([row["arms"][BAR["frame"]]["pooled_projection"][0] for row in rows])
        clients[client.name] = {
            "boards": len(rows),
            "board_gain_median": float(np.median(gains)),
            "board_gain_mean": float(np.mean(gains)),
            "boards_improved": int(sum(1 for value in gains if value > 0)),
            "pooled_gain": float(f1(truths, students)-f1(projections_truth, projections)),
            "base_median": float(np.median([row["arms"][BAR["frame"]]["f1_base"] for row in rows])),
            "projection_median": float(np.median([row["arms"][BAR["frame"]]["f1_projection"]
                                                  for row in rows])),
            "student_median": float(np.median([row["arms"][BAR["frame"]]["f1_student"]
                                               for row in rows])),
        }
    gains_by_client = [entry["pooled_gain"] for entry in clients.values()]
    total_gain = float(sum(gains_by_client))
    checks = {
        "pooled_gain_over_projection": float(gain),
        "board_median_gain": float(np.median(board_gains)),
        "boards_improved": int(sum(1 for value in board_gains if value > 0)),
        "client_median_gain_min": float(min(entry["board_gain_median"] for entry in clients.values())),
        "client_share_max": (float(max(gains_by_client)/total_gain) if total_gain > 0 else 1.0),
        "truth_frame_gain": float(totals["truth"]["student"]-totals["truth"]["projection"]),
        "attribution_gap": float(shipped_frame["student"]-shipped_frame["student_truth"]),
    }
    clears = bool(all(gates.values())
                  and checks["pooled_gain_over_projection"] >= BAR["gain_over_projection_min"]
                  and checks["board_median_gain"] >= BAR["board_median_gain_min"]
                  and checks["client_median_gain_min"] >= BAR["client_median_gain_min"]
                  and checks["client_share_max"] <= BAR["client_share_max"]
                  and checks["truth_frame_gain"] >= BAR["truth_frame_gain_min"]
                  and checks["attribution_gap"] >= -BAR["attribution_slack"])
    report = {"experiment": "EXP-139", "git": git_state(),
              "question": ("can a learned read-out, constrained to the boards' surface family only at "
                           "fit time, beat the deterministic projection's 0.504390 pooled F1?"),
              "bar": BAR, "gates": gates, "checks": checks,
              "verdict": "clears" if clears else "refused",
              "totals": totals, "clients": clients, "fit": fit_diagnostics,
              "fit_population": {"clients": [client.name for client in REAL_MATCH_CLIENTS_V4
                                            if not client.held_out],
                                 "boards": int(fit_diagnostics["boards"]),
                                 "seeds": "600000+client_index*1000+index, index < fit_boards"},
              "scope": ("the fit population is the three training clients; the decision population is "
                        "the three held-out clients, and the student is fitted only on the first. Its "
                        "exact-frame arm is outside its fit frame, which is the card's cross-frame "
                        "test and is named as such."),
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
    print(json.dumps({"gates": gates, "checks": checks, "verdict": report["verdict"],
                      "totals": totals, "fit": fit_diagnostics}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
