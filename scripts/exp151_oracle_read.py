"""EXP-151: is `fourwide`'s gap in the frozen cell view or in the linear read-out?

EXP-150 excluded the partition: a `39%` rotation of the discriminant left `fourwide`'s ranking where it was, and the
soft-EM partition moved the read `+0.005618` where the card's bar was `0.020`. The remaining candidate explanations
are the feature view itself - the `64` frozen dimensions do not separate that client's occupancy - and the linear
read-out - the same features carry more than one `Linear(64, 1)` map extracts.

This card is an ORACLE DIAGNOSTIC and nothing else. It changes no shipped read, no selector, no threshold and no
cell view; it fits declared nonlinear reads on `fourwide`'s own held-out labels, cross-fitted so every reported
number is out-of-fold, and compares them against EXP-145's own-row bound of `0.955133`. It cannot ship.

The protocol is EXP-145's, unchanged: the same frozen `64` features from the same forward pass, the same fit-corpus
standardisation, the same plain `> 0` crossing, the same `120` held-out boards, the same three paired seeds, and - as
the protocol-identity gate - EXP-145's own leave-one-board-out LINEAR read, which must reproduce `0.955133` pooled
and `0.964071` at the board median at `1e-6` before any claim is read.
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
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import constrained, json_ready
from exp139_surface_distillation import Features, fit_logistic
from exp141_column_context import design

RULED = ("own", "truth")
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
CONTROL = ("realmatch_fourtris", "realmatch_blueprint")
QUESTION_CLIENT = "realmatch_fourwide"
ARMS = ("truth", "mixed", "adapted", "soft")
FOLDS = 5
SHAPES = ((64, "mlp64"), (256, "mlp256"), (512, "mlp512"))
STEPS = 400
BATCH = 4096
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
BOUND = 0.9551330798479089
BAR = {
    "seeds": SEEDS,
    "margin": 0.020,
    "bound": BOUND,
    "shipping_frame": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement"
                       " (`truth`) is a diagnostic no deployment can compute and is where EXP-145's own-row bound"
                       " lives, so the read ladder is scored there and the shipped-frame numbers are gates only"),
    "question": ("whether `fourwide`'s `0.493983`-class read is limited by the frozen `64`-feature cell view or by"
                 " the linear read-out, measured as what a declared nonlinear read fitted on that client's own"
                 " held-out labels reaches out-of-fold against EXP-145's linear own-row bound of `0.955133`"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for"
                        " s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in"
                        " every seed and only the fit-corpus standardisation differs between them, exactly as"
                        " EXP-143 through EXP-150 define it"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides,"
                    " and no statistic is averaged across seeds or frames"),
    "cross_fitting": ("board-grouped, `FOLDS = 5`, fold of board `i` of a client's `120` is `i % 5`, so every"
                      " held-out board is scored by a read fitted on the `96` boards of the other four folds; the"
                      " leave-one-board-out linear read is also reported because EXP-145's bound is itself"
                      " leave-one-board-out"),
    "read_family": {"shape": "Linear(64, h) - GELU - Linear(h, 1)", "widths": [64, 256, 512],
                    "optimiser": "Adam, learning rate 2e-3, weight decay 1e-4, batch 4096, 400 steps",
                    "loss": "BCEWithLogitsLoss",
                    "seed": "torch seed 810000 + 1000*width_index + 17*fold + 7*seed",
                    "decision": "score > 0, the same plain crossing the linear arms use",
                    "selection": ("the declared family is these three widths only; the claim turns on the best"
                                  " out-of-fold pooled figure among them and no width, step count or seed may be"
                                  " added or retuned after a number is seen")},
    "decision_rule": {
        "reach": ("best out-of-fold pooled F1 on `fourwide` at the granted placement >= `0.9551330798479089` ->"
                  " `read-capacity-is-the-limit`"),
        "short": ("the same figure <= `0.9351330798479089` (the bound less the `0.020` claim floor) ->"
                  " `feature-is-the-limit`"),
        "band": ("between the two -> `read-family-short`: the declared family closes part of the gap and the card"
                 " states that it cannot separate the two mechanisms at that capacity"),
        "controls": ("if the best nonlinear out-of-fold figure on either specialised client falls more than `0.020`"
                     " below that client's own 5-fold linear figure, the diagnostic is `read-family-underpowered`"
                     " and no statement about `fourwide`'s mechanism follows")},
    "no_deployable_read": ("this card ships nothing. The read is fitted on held-out labels and scored on the boards"
                           " it was fitted against out-of-fold, and cannot appear in any inference path. The cell"
                           " view, the checkpoint's `Linear(64, 1)` head, the V-365 un-standardisation and the"
                           " plain `> 0` crossing are untouched, so a difference between reads is attributable to"
                           " the read alone"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804,
            "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                                   "realmatch_fourwide": 0.3496131042106321,
                                   "realmatch_blueprint": 0.5030120481927711},
            "projection_pooled": 0.5043896321070235, "projection_board_median": 0.455229,
            "projection_client_median": {"realmatch_fourtris": 0.448916,
                                         "realmatch_fourwide": 0.404819,
                                         "realmatch_blueprint": 0.565256}},
    "truth": {"base_pooled": 0.5224876680530032, "base_board_median": 0.577352,
              "base_client_median": {"realmatch_fourtris": 0.676475,
                                     "realmatch_fourwide": 0.061072,
                                     "realmatch_blueprint": 0.670913},
              "projection_pooled": 0.5562048133108844, "projection_board_median": 0.605153,
              "projection_client_median": {"realmatch_fourtris": 0.683709,
                                           "realmatch_fourwide": 0.138119,
                                           "realmatch_blueprint": 0.671282}},
    "prior": {
        "exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508, 2: 0.5322066326530612},
        "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393, 2: 0.45577617328519854},
        "exp144_mixed_own": {0: 0.5161182318066443, 1: 0.5114567468980337, 2: 0.5163052137571388},
        "exp144_mixed_truth": {0: 0.5362502459639557, 1: 0.5466961290317365, 2: 0.5382567568226883},
        "exp144_mixed_exact_fourwide": {0: 0.0, 1: 0.0, 2: 0.0},
        "exp146_hard_own": {0: 0.49526350900600397, 1: 0.4952965508039229, 2: 0.4953626476279442},
        "exp146_hard_fourwide_exact_pooled": {0: 0.49398303412901956, 1: 0.49408050513022883,
                                              2: 0.49398303412901956},
        "exp146_hard_fourwide_exact_board_median": 0.5195658914728682,
        "exp147_soft_own": {0: 0.5266583229036296, 1: 0.5230951775574201, 2: 0.5310658359993264},
        "exp147_soft_fourwide_exact_pooled": {0: 0.0020986358866736617, 1: 0.0011052777010223818,
                                              2: 0.0010878433505575197},
        "exp145_linear_lobo": {
            "truth": {"realmatch_fourtris": {0: 0.9402472527472526, 1: 0.9402472527472526,
                                             2: 0.9561184445237245},
                      "realmatch_fourwide": {0: BOUND, 1: BOUND, 2: BOUND},
                      "realmatch_blueprint": {0: 0.9710743801652892, 1: 0.9710743801652892,
                                              2: 0.9710743801652892}},
            "own": {"realmatch_fourtris": {0: 0.6775753068055039, 1: 0.6775753068055039,
                                           2: 0.6775753068055039},
                    "realmatch_fourwide": {0: 0.6511066398390343, 1: 0.6511066398390343,
                                           2: 0.6511066398390343},
                    "realmatch_blueprint": {0: 0.6823529411764706, 1: 0.6823529411764706,
                                            2: 0.6823529411764706}}},
        "exp145_linear_lobo_median": {
            "truth": {"realmatch_fourtris": 0.9782505910165484, "realmatch_fourwide": 0.9640705679862307,
                      "realmatch_blueprint": 0.9803921568627451},
            "own": {"realmatch_fourtris": 0.7055180180180181, "realmatch_fourwide": 0.6428571428571429,
                    "realmatch_blueprint": 0.681159420289855}}},
    "note": ("every gate figure is a committed prior number at the tolerance the card that recorded it used: the"
             " shipped head and projection at `1e-12`, the refits and arms at `1e-6`, and EXP-145's leave-one-board-"
             "out linear oracle at `1e-6`, which is the protocol-identity check this card depends on")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values)) if values else None


def two_means(features, mu_empty, mu_occupied, iterations=25):
    """Deterministic two-means from the source class means; returns the two centroids."""
    centroids = np.stack([mu_empty, mu_occupied]).astype(np.float64)
    for _ in range(iterations):
        distance = ((features[:, None, :]-centroids[None, :, :])**2).sum(-1)
        assignment = distance.argmin(1)
        for index in range(2):
            chosen = features[assignment == index]
            if chosen.size:
                centroids[index] = chosen.mean(0)
    return centroids[0], centroids[1]


def orient(empty, occupied, mu_empty, mu_occupied):
    if np.linalg.norm(occupied-mu_occupied) <= np.linalg.norm(empty-mu_occupied):
        return empty, occupied
    return occupied, empty


def soft_train(features, weight, bias, rounds=5, temperature=0.5, ridge=1e-3, anchor=0.10,
               iterations=25, tolerance=1e-9):
    """EXP-147's soft self-training, byte-identical, so its arm is a gate."""
    w = weight.astype(np.float64).copy()
    b = float(bias)
    source_w, source_b = w.copy(), b
    count = max(int(features.shape[0]), 1)
    identity = np.eye(features.shape[1])
    for _ in range(rounds):
        z = features @ w + b
        target = 1.0/(1.0+np.exp(-z/temperature))
        confidence = np.exp(-np.abs(z)/(1.0+np.abs(z)))
        for _ in range(iterations):
            logits = features @ w + b
            probability = 1.0/(1.0+np.exp(-logits))
            residual = confidence*(probability-target)
            gradient = features.T @ residual/count + ridge*w + anchor*(w-source_w)
            hessian = (features.T*confidence) @ features/count + (ridge+anchor)*identity
            step = np.linalg.solve(hessian, gradient)
            w = w-step
            b = b-(float(np.mean(residual))+anchor*(b-source_b))
            if float(np.max(np.abs(step))) < tolerance:
                break
    return w, b


class Read(torch.nn.Module):
    """One declared nonlinear read: `Linear(64, h) - GELU - Linear(h, 1)`."""

    def __init__(self, dimension, hidden):
        super().__init__()
        self.first = torch.nn.Linear(dimension, hidden)
        self.activation = torch.nn.GELU()
        self.last = torch.nn.Linear(hidden, 1)

    def forward(self, rows):
        return self.last(self.activation(self.first(rows))).ravel()


def fit_read(rows, labels, hidden, seed):
    """Fit one declared read by Adam on a fixed schedule; no validation data, no early stopping."""
    torch.manual_seed(seed)
    net = Read(rows.shape[1], hidden)
    design_rows = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32))
    design_labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32))
    optimiser = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed+1)
    for _ in range(STEPS):
        index = torch.randint(0, design_rows.shape[0], (BATCH,), generator=generator)
        optimiser.zero_grad(set_to_none=True)
        loss = loss_fn(net(design_rows[index]), design_labels[index])
        loss.backward()
        optimiser.step()
    net.eval()
    return net


def linear_fitter(train_rows, train_labels, fold, block):
    weight, bias, _ = fit_logistic(train_rows, train_labels)
    return (weight, bias)


def linear_scorer(model, rows):
    weight, bias = model
    return rows @ weight+bias


def read_fitter(width, width_index):
    def fitter(train_rows, train_labels, fold, block):
        return fit_read(train_rows, train_labels, width,
                        810000+1000*width_index+17*fold+7*block)
    return fitter


def read_scorer(net, rows):
    with torch.no_grad():
        scores = net(torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32)))
    return scores.numpy().astype(np.float64)


def client_medians(boards, frame, key):
    return {name: median([board["arms"][frame][key] for board in boards if board["client"] == name])
            for name in CLIENTS}


def predict_board(rows, grid, visible, logits):
    return (logits.reshape(grid.shape) > 0) & visible


def linear_lobo(rows, labels, grids, visibles):
    """EXP-145's own oracle exactly: leave one board out, plain logistic, plain `> 0`."""
    scores, pairs = [], []
    for index in range(len(rows)):
        train_rows = np.concatenate([row for other, row in enumerate(rows) if other != index])
        train_labels = np.concatenate([label for other, label in enumerate(labels) if other != index])
        weight, bias, _ = fit_logistic(train_rows, train_labels)
        predicted = predict_board(rows[index], grids[index], visibles[index],
                                  rows[index] @ weight+bias)
        scores.append(float(f1(grids[index], predicted)))
        pairs.append((grids[index][visibles[index]], predicted[visibles[index]]))
    return {"pooled": pooled_f1(pairs), "board_median": median(scores), "boards": len(scores)}


def fold_reading(rows, labels, grids, visibles, fitter, scorer, block):
    """Fit on four folds of a client's boards, score the fifth; every reported number is out-of-fold."""
    scores, pairs = {}, []
    fold_of = [index % FOLDS for index in range(len(rows))]
    for fold in range(FOLDS):
        train = [index for index in range(len(rows)) if fold_of[index] != fold]
        held = [index for index in range(len(rows)) if fold_of[index] == fold]
        model = fitter(np.concatenate([rows[index] for index in train]),
                       np.concatenate([labels[index] for index in train]), fold, block)
        for index in held:
            predicted = predict_board(rows[index], grids[index], visibles[index],
                                      scorer(model, rows[index]))
            scores[index] = float(f1(grids[index], predicted))
            pairs.append((grids[index][visibles[index]], predicted[visibles[index]]))
    return {"pooled": pooled_f1(pairs), "board_median": median(list(scores.values())),
            "boards": len(scores)}


def in_sample(rows, labels, grids, visibles, fitter, scorer, block):
    """Fit on every board and score the same boards: the figure the verdict must NOT turn on."""
    model = fitter(np.concatenate(rows), np.concatenate(labels), 0, block)
    scores, pairs = [], []
    for index in range(len(rows)):
        predicted = predict_board(rows[index], grids[index], visibles[index],
                                  scorer(model, rows[index]))
        scores.append(float(f1(grids[index], predicted)))
        pairs.append((grids[index][visibles[index]], predicted[visibles[index]]))
    return {"pooled": pooled_f1(pairs), "board_median": median(scores), "boards": len(scores)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp151-oracle-read.json")
    parser.add_argument("--probe", action="store_true",
                        help="run one seed, print the read ladder and write no report")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    torch.set_num_threads(1)
    read_parser = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read_parser.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card reads")
    capture = Features(model)

    def granted_lattice(state):
        frame = lattice_dict(state.board.lattice)
        return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))

    started = time.perf_counter()
    decision_rows = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            granted = granted_lattice(drawn.state)
            entry = {"client": client.name, "frames": {}}
            for frame in RULED:
                cells, features = capture.read(read_parser, drawn.image, None if frame == "own" else granted)
                entry["frames"][frame] = {"features": design(features),
                                          "visible": cells["visible"].numpy(),
                                          "logit": cells["logits"].numpy(),
                                          "truth": truth}
            decision_rows.append(entry)

    blocks = SEEDS[:1] if arguments.probe else SEEDS
    per_seed = {}
    for block in blocks:
        rows = []
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.budget):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                truth = truth_grid(drawn.state)
                granted = granted_lattice(drawn.state)
                cells, own = capture.read(read_parser, drawn.image, None)
                visible_own = cells["visible"].numpy().ravel()
                logit_own = cells["logits"].numpy().ravel()
                cells_exact, exact = capture.read(read_parser, drawn.image, granted)
                visible_exact = cells_exact["visible"].numpy().ravel()
                logit_exact = cells_exact["logits"].numpy().ravel()
                rows.append({"own": design(own), "visible_own": visible_own, "logit_own": logit_own,
                             "exact": design(exact), "visible_exact": visible_exact,
                             "logit_exact": logit_exact, "truth": truth.ravel()})
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        own_design = np.concatenate([row["own"][row["visible_own"]] for row in rows])
        exact_design = np.concatenate([row["exact"][row["visible_exact"]] for row in rows])
        truth_own = np.concatenate([row["truth"][row["visible_own"]] for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["truth"][row["visible_exact"]] for row in rows]).astype(np.float64)

        mean, deviation = own_design.mean(0), own_design.std(0)+1e-9
        union = np.concatenate([own_design, exact_design])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9
        standardised_union = (union-mixed_mean)/mixed_deviation
        mu_occupied = standardised_union[union_truth > 0.5].mean(0)
        mu_empty = standardised_union[union_truth <= 0.5].mean(0)

        heads = {}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, truth_own)
        heads["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                          "steps": steps}
        weight, bias, steps = fit_logistic(standardised_union, union_truth)
        heads["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                          "deviation": mixed_deviation, "steps": steps}

        adapted = {frame: {} for frame in RULED}
        soft = {frame: {} for frame in RULED}
        for frame in RULED:
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()] for row in chosen])
                first, second = two_means(features, mu_empty, mu_occupied)
                empty, occupied = orient(first, second, mu_empty, mu_occupied)
                direction = occupied-empty
                adapted[frame][name] = {"weight": direction,
                                        "bias": float(-direction @ (empty+occupied)/2.0),
                                        "mean": mixed_mean, "deviation": mixed_deviation,
                                        "cells": int(features.shape[0])}
                w, b = soft_train(features, heads["mixed"]["weight"], heads["mixed"]["bias"])
                soft[frame][name] = {"weight": w, "bias": b, "mean": mixed_mean,
                                     "deviation": mixed_deviation, "cells": int(features.shape[0])}

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                visible, truth = data["visible"], data["truth"]
                base = (data["logit"] > 0) & visible
                projection = constrained(data["logit"], visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                for arm in ARMS:
                    head = adapted[frame][name] if arm == "adapted" else (
                        soft[frame][name] if arm == "soft" else heads[arm])
                    scored = (data["features"]-head["mean"])/head["deviation"]
                    logits = (scored @ head["weight"]+head["bias"]).reshape(truth.shape)
                    predicted = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], predicted[visible]))
            boards.append(record)

        totals = {}
        for frame in RULED:
            summary = [board["arms"][frame] for board in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "projection": pooled_f1(pooled[frame]["projection"]),
                     "base_board_median": median([row["f1_base"] for row in summary]),
                     "projection_board_median": median([row["f1_projection"] for row in summary])}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in summary])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

        # ---- the oracle ladder: one protocol and one cell view, four reads ----------------------
        readings = {}
        for frame in ("truth", "own"):
            readings[frame] = {}
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                rows_ = [((row["frames"][frame]["features"]-mean)/deviation)
                         [row["frames"][frame]["visible"].ravel()] for row in chosen]
                labels_ = [row["frames"][frame]["truth"][row["frames"][frame]["visible"]].ravel()
                           .astype(np.float64) for row in chosen]
                grids = [row["frames"][frame]["truth"] for row in chosen]
                visibles = [row["frames"][frame]["visible"] for row in chosen]
                entry = {"linear_lobo": linear_lobo(rows_, labels_, grids, visibles)}
                if frame == "truth":
                    entry["linear5"] = fold_reading(rows_, labels_, grids, visibles,
                                                    linear_fitter, linear_scorer, block)
                    entry["linear_in_sample"] = in_sample(rows_, labels_, grids, visibles,
                                                          linear_fitter, linear_scorer, block)
                    for width_index, (width, label) in enumerate(SHAPES):
                        entry[label] = fold_reading(rows_, labels_, grids, visibles,
                                                    read_fitter(width, width_index), read_scorer, block)
                        entry[f"{label}_in_sample"] = in_sample(
                            rows_, labels_, grids, visibles, read_fitter(width, width_index),
                            read_scorer, block)
                readings[frame][name] = entry
                ladder = " ".join(f"{label} {entry[label]['pooled']:.6f}/{entry[label]['board_median']:.6f}"
                                  for _width, label in SHAPES) if frame == "truth" else ""
                print(f"  seed {block} {frame} {name}: linear lobo {entry['linear_lobo']['pooled']:.6f}"
                      + (f" | linear5 {entry['linear5']['pooled']:.6f} | {ladder}"
                         f" | best in-sample {max(entry[f'{label}_in_sample']['pooled'] for _w, label in SHAPES):.6f}"
                         if frame == "truth" else ""), flush=True)

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-BAR["truth"]["base_pooled"]) <= 1e-12),
            "projection_reproduced": bool(abs(totals["own"]["projection"]
                                              - BAR["own"]["projection_pooled"]) <= 1e-12),
            "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                    - BAR["truth"]["projection_pooled"]) <= 1e-12),
            "truth_arm_reproduces_exp143": bool(
                abs(totals["own"]["truth"]-BAR["prior"]["exp143_truth_own"][block]) <= 1e-6
                and abs(totals["truth"]["truth"]-BAR["prior"]["exp143_truth_truth"][block]) <= 1e-6),
            "mixed_arm_reproduces_exp144": bool(
                abs(totals["own"]["mixed"]-BAR["prior"]["exp144_mixed_own"][block]) <= 1e-6
                and abs(totals["truth"]["mixed"]-BAR["prior"]["exp144_mixed_truth"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"][QUESTION_CLIENT]
                        - BAR["prior"]["exp144_mixed_exact_fourwide"][block]) <= 1e-6),
            "hard_rule_reproduces_exp146": bool(
                abs(totals["own"]["adapted"]-BAR["prior"]["exp146_hard_own"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["adapted"][QUESTION_CLIENT])
                        - BAR["prior"]["exp146_hard_fourwide_exact_pooled"][block]) <= 1e-6
                and abs(median([board["arms"]["truth"]["f1_adapted"] for board in boards
                                if board["client"] == QUESTION_CLIENT])
                        - BAR["prior"]["exp146_hard_fourwide_exact_board_median"]) <= 1e-6),
            "soft_rule_reproduces_exp147": bool(
                abs(totals["own"]["soft"]-BAR["prior"]["exp147_soft_own"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["soft"][QUESTION_CLIENT])
                        - BAR["prior"]["exp147_soft_fourwide_exact_pooled"][block]) <= 1e-6),
            "linear_oracle_reproduces_exp145": bool(
                all(abs(readings["truth"][name]["linear_lobo"]["pooled"]
                        - BAR["prior"]["exp145_linear_lobo"]["truth"][name][block]) <= 1e-6
                    for name in CLIENTS)
                and all(abs(readings["own"][name]["linear_lobo"]["pooled"]
                            - BAR["prior"]["exp145_linear_lobo"]["own"][name][block]) <= 1e-6
                        for name in CLIENTS)
                and abs(readings["truth"][QUESTION_CLIENT]["linear_lobo"]["board_median"]
                        - BAR["prior"]["exp145_linear_lobo_median"]["truth"][QUESTION_CLIENT]) <= 1e-6),
            "cross_fitting_equivalent": bool(
                abs(readings["truth"][QUESTION_CLIENT]["linear5"]["pooled"]
                    - readings["truth"][QUESTION_CLIENT]["linear_lobo"]["pooled"]) <= BAR["margin"]),
        }

        best = {}
        for name in CLIENTS:
            scores = {label: readings["truth"][name][label]["pooled"] for _width, label in SHAPES}
            label = max(scores, key=scores.get)
            best[name] = {"read": label, "out_of_fold": scores[label],
                          "linear5": readings["truth"][name]["linear5"]["pooled"],
                          "linear_lobo": readings["truth"][name]["linear_lobo"]["pooled"],
                          "in_sample": readings["truth"][name][f"{label}_in_sample"]["pooled"],
                          "shapes": scores}

        reach = best[QUESTION_CLIENT]["out_of_fold"]
        claims = {
            "nonlinear_reaches_bound": {
                "read": best[QUESTION_CLIENT]["read"], "out_of_fold": reach, "bound": BAR["bound"],
                "in_sample": best[QUESTION_CLIENT]["in_sample"],
                "clears": bool(reach >= BAR["bound"])},
            "nonlinear_exceeds_linear": {
                "read": best[QUESTION_CLIENT]["read"], "out_of_fold": reach,
                "bar": best[QUESTION_CLIENT]["linear5"]+BAR["margin"],
                "linear5": best[QUESTION_CLIENT]["linear5"],
                "clears": bool(reach >= best[QUESTION_CLIENT]["linear5"]+BAR["margin"])},
            "controls_hold": {
                "per_client": {name: {"out_of_fold": best[name]["out_of_fold"],
                                      "linear5": best[name]["linear5"],
                                      "bar": best[name]["linear5"]-BAR["margin"],
                                      "clears": bool(best[name]["out_of_fold"]
                                                     >= best[name]["linear5"]-BAR["margin"])}
                               for name in CONTROL},
                "clears": bool(all(best[name]["out_of_fold"] >= best[name]["linear5"]-BAR["margin"]
                                   for name in CONTROL))},
        }
        per_seed[str(block)] = {"gates": gates, "totals": totals, "reads": readings,
                                "best": best, "claims": claims}
        if arguments.probe:
            print(json.dumps({"probe": "EXP-151", "best": best, "gates": gates, "claims": claims},
                             indent=1), flush=True)
            print(f"probe seconds {time.perf_counter()-started:.1f}", flush=True)
            return 0

    names = ("nonlinear_reaches_bound", "nonlinear_exceeds_linear", "controls_hold")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}

    if void:
        attribution = "void"
    elif not aggregation["controls_hold"]["met"]:
        attribution = "read-family-underpowered"
    elif aggregation["nonlinear_reaches_bound"]["met"]:
        attribution = "read-capacity-is-the-limit"
    else:
        reached = [per_seed[str(block)]["best"][QUESTION_CLIENT]["out_of_fold"] for block in SEEDS]
        if all(value <= BAR["bound"]-BAR["margin"] for value in reached):
            attribution = "feature-is-the-limit"
        else:
            attribution = "read-family-short"

    spread = {}
    for name in CLIENTS:
        values = [per_seed[str(block)]["best"][name]["out_of_fold"] for block in SEEDS]
        spread[f"{name}_nonlinear"] = {"values": values, "spread": float(max(values)-min(values))}

    report = {"experiment": "EXP-151", "git": git_state(), "question": BAR["question"],
              "shipping_frame": BAR["shipping_frame"], "bar": BAR, "deployable": False,
              "void": bool(void), "verdicts": verdicts, "attribution": attribution,
              "aggregation": aggregation, "spread": spread, "seeds": per_seed,
              "seconds": round(time.perf_counter()-started, 3),
              "protocol_gap": {name: {"linear5": per_seed["0"]["reads"]["truth"][name]["linear5"]["pooled"],
                                      "linear_lobo": per_seed["0"]["reads"]["truth"][name]["linear_lobo"]["pooled"],
                                      "gap": per_seed["0"]["reads"]["truth"][name]["linear5"]["pooled"]
                                      - per_seed["0"]["reads"]["truth"][name]["linear_lobo"]["pooled"]}
                                 for name in CLIENTS},
              "population": {"held_out_boards_per_client": arguments.boards,
                             "fit_boards_per_client": arguments.budget, "seeds": list(SEEDS),
                             "folds": FOLDS, "reads": ["linear_lobo"]+[label for _w, label in SHAPES]}}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        print(f"{path} exists; pass --overwrite-existing to re-issue", flush=True)
        return 1
    path.write_text(json.dumps(report, indent=1, default=json_ready)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts}, indent=1), flush=True)
    print(f"EXP-151 wrote {path} in {report['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
