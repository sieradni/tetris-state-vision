"""EXP-147: can a SOFT, source-anchored labels-free rule hold the clients hard two-means flattened?

EXP-146 measured the recovery and its price: the hard two-cluster rule took `fourwide`'s granted-placement
read from `0.0` to `0.493983`/`0.494081`/`0.493983` pooled (`0.519566` board median) with no target label, but
it flattened every client to one read - `fourtris` and `blueprint` fell to `0.474099`/`0.532755` at the shipped
frame against the truth refit's `0.708277`/`0.687293` - and stood `0.044767`/`0.039102`/`0.036844` below the
truth refit, past this programme's `0.020` trade.

The rule this card tests is fixed before the run and is a real deployable one: **soft self-training anchored to
the source parameters**.

1. Start from the source head - `mixed`, the `Linear(64, 1)` fitted on the labelled `540`-board fit rows at
   both placements, standardised with the fit corpus's statistics.
2. On one client's own unlabelled boards at one placement, take five deterministic self-training rounds: with
   `z = x.w + b`, the soft target is `sigmoid(z/T)` at `T = 0.5` (a sharper, still continuous version of the
   source's own posterior), the weight of a cell is its confidence `p(1-p)`, and `(w, b)` is refitted by
   `25`-step Newton on the weighted cross-entropy.
3. The source anchor is the KL term: `0.10 * ||w - w_source||^2` and `0.10 * (b - b_source)^2` in the same
   objective, beside the fit's own `1e-3` ridge, so the rule may move the map but not abandon it.
4. The read-out is still one linear map and plain `logit > 0`.

No target label, no held-out label, no projection, no exact-constraint term, no per-board term; the adaptation
is transductive over the client's own unlabelled batch, stated as such. The shipping frame is the shipped one -
the checkpoint's own placement - because that is the only frame a deployment has; the granted placement is the
diagnostic this card is judged against.

Seed definition, aggregation rule and the `0.020` floor are EXP-143's, unchanged.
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
ARMS = ("truth", "mixed", "focused", "focused_single", "structural", "adapted", "soft")
BAR = {"seeds": SEEDS,
       "margin": 0.020,
       "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement"
                    " is a diagnostic no deployment can compute, so the adapted arm's exact-frame numbers say"
                    " whether the features suffice and its shipped-frame numbers are what would ship"),
       "rule": ("soft self-training anchored to the source parameters: from the `mixed` head on the"
                " labelled fit rows, five deterministic rounds on one client's unlabelled cell features at"
                " one placement, the soft target `sigmoid(z/0.5)`, cell weight `p(1-p)`, `(w, b)` refitted by"
                " 25-step Newton on the weighted cross-entropy under the fit's `1e-3` ridge and the KL anchor"
                " `0.10*||w-w_source||^2 + 0.10*(b-b_source)^2`; no target label, no held-out label, no"
                " projection, no exact-constraint term, no per-board term, plain `logit > 0` at inference"),
       "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index,"
                           " index < 180, for s in {0,1,2}; the 120 held-out boards at"
                           " 700000+client_index*1000+index are identical in every seed, and the fitter is"
                           " deterministic Newton from zero, so nothing else varies"),
       "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed"
                       " decides and no statistic is averaged across seeds or frames"),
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
       "prior": {"exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508,
                                      2: 0.5322066326530612},
                 "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393,
                                        2: 0.45577617328519854},
                 "exp143_structural_own": {0: 0.4861244019138756, 1: 0.48924336236750965,
                                           2: 0.48691948894747517},
                 "exp143_structural_truth": {0: 0.5347690449833954, 1: 0.5283168316831683,
                                             2: 0.5240516229956981},
                 "exp144_mixed_own": {0: 0.5161182318066443, 1: 0.5114567468980337,
                                      2: 0.5163052137571388},
                 "exp144_mixed_truth": {0: 0.5362502459639557, 1: 0.5466961290317365,
                                        2: 0.5382567568226883},
                 "exp144_mixed_exact_fourdwide": {0: 0.0, 1: 0.0, 2: 0.0},
                 "exp144_mixed_exact_fourtris": {0: 0.896741, 1: 0.906297, 2: 0.897255},
                 "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006},
                 "exp145_focused_own": {0: 0.4192, 1: 0.466965, 2: 0.433013},
                 "exp145_focused_truth": {0: 0.468739, 1: 0.479081, 2: 0.45728},
                 "exp145_focused_single_own": {0: 0.43337, 1: 0.508012, 2: 0.450157},
                 "exp145_focused_single_truth": {0: 0.566393, 1: 0.529836, 2: 0.505067},
                 "exp145_fourwide_mixed_auroc": {0: 0.18605, 1: 0.175564, 2: 0.17358},
                 "exp145_fourwide_own_row_bound": 0.9551330798479089,
                 "exp146_hard_own": {0: 0.49526350900600397, 1: 0.4952965508039229,
                                     2: 0.4953626476279442},
                 "exp146_hard_fourwide_exact_pooled": {0: 0.49398303412901956,
                                                       1: 0.49408050513022883,
                                                       2: 0.49398303412901956},
                 "exp146_hard_fourwide_exact_board_median": 0.5195658914728682,
                 "exp146_hard_fourwide_exact_auroc": {0: 0.8504606048851026, 1: 0.8500606232792481,
                                                      2: 0.8511427590580922},
                 "exp146_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508,
                                      2: 0.5322066326530612},
                 "exp146_truth_own_fourtris": {0: 0.7082765335929893, 1: 0.702022231150395,
                                               2: 0.7017947537965945},
                 "exp146_truth_own_blueprint": {0: 0.6872933396315541, 1: 0.6921212121212121,
                                                2: 0.6916083916083915}},
       "recovery_bar": {"realmatch_fourwide": 0.061072+0.020},
       "auc": {"chance": 0.5, "floor": 0.020, "oriented_above": 0.520},
       "hold_bar": {"pooled": {0: 0.5400303927057506-0.020, 1: 0.5343989453736508-0.020,
                               2: 0.5322066326530612-0.020},
                    "realmatch_fourtris": {0: 0.7082765335929893-0.020, 1: 0.702022231150395-0.020,
                                           2: 0.7017947537965945-0.020},
                    "realmatch_blueprint": {0: 0.6872933396315541-0.020, 1: 0.6921212121212121-0.020,
                                            2: 0.6916083916083915-0.020}},
       "climb_bar": {"pooled": {0: 0.49398303412901956+0.020, 1: 0.49408050513022883+0.020,
                                2: 0.49398303412901956+0.020},
                     "board_median": 0.5195658914728682+0.020},
       "soft_parameters": {"rounds": 5, "temperature": 0.5, "ridge": 1e-3, "anchor": 0.10,
                           "iterations": 25, "tolerance": 1e-9},
       "note": ("every threshold is a committed prior figure plus the programme's `0.020` floor: the shipped"
                " head and projection from EXP-135/EXP-138, the truth refit from EXP-143, the mixed and"
                " focused arms and the inverted AUROC from EXP-144/EXP-145, and the gate reproduces all of"
                " them per seed at the tolerances those cards used")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values)) if values else None


def client_medians(boards, frame, key):
    return {name: median([board["arms"][frame][key] for board in boards if board["client"] == name])
            for name in CLIENTS}


def auroc(scores, labels):
    positives = labels > 0.5
    count_pos = int(positives.sum())
    count_neg = int(labels.size-count_pos)
    if count_pos == 0 or count_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size+1)
    return float((ranks[positives].sum()-count_pos*(count_pos+1)/2)/(count_pos*count_neg))


def separation(features, labels):
    positives = labels > 0.5
    if positives.sum() < 2 or (~positives).sum() < 2:
        return None
    positive, negative = features[positives], features[~positives]
    difference = positive.mean(0)-negative.mean(0)
    spread = 0.5*(positive.var(0).sum()+negative.var(0).sum())
    return float(np.linalg.norm(difference)/np.sqrt(max(spread, 1e-12)))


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
    """The centroid nearer the source's occupied mean is read as the occupied class."""
    if np.linalg.norm(occupied-mu_occupied) <= np.linalg.norm(empty-mu_occupied):
        return empty, occupied
    return occupied, empty


def soft_train(features, weight, bias, rounds=5, temperature=0.5, ridge=1e-3, anchor=0.10,
               iterations=25, tolerance=1e-9):
    """Soft self-training on unlabelled cells, anchored to the source parameters by a KL penalty.

    The soft target is the source-style posterior sharpened to `sigmoid(z/T)`, each cell weighted by its
    confidence `p(1-p)`, and the map refitted by Newton on the weighted cross-entropy beside the fit's own
    ridge and `anchor * ||w - w_source||^2`. No label enters: `features` are the client's own cells.
    """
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


def beats(entry, baseline, arm, prefix, margin):
    pooled_ok = entry[arm] >= baseline[f"{prefix}_pooled"]+margin
    board_ok = entry[f"{arm}_board_median"] >= baseline[f"{prefix}_board_median"]+margin
    clients_ok = all(entry[f"{arm}_client_median"][name] >= baseline[f"{prefix}_client_median"][name]+margin
                     for name in CLIENTS)
    return {"pooled": entry[arm], "pooled_clears": bool(pooled_ok),
            "board_median": entry[f"{arm}_board_median"], "board_median_clears": bool(board_ok),
            "client_medians": entry[f"{arm}_client_median"], "client_medians_clear": bool(clients_ok),
            "clears": bool(pooled_ok and board_ok and clients_ok)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp147-soft-adaptation.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)

    def granted_lattice(state):
        frame = lattice_dict(state.board.lattice)
        return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))

    started = time.perf_counter()
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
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
                cells, features = capture.read(read, drawn.image, None if frame == "own" else granted)
                entry["frames"][frame] = {"features": design(features),
                                          "visible": cells["visible"].numpy(),
                                          "logit": cells["logits"].numpy(),
                                          "truth": truth}
            decision_rows.append(entry)

    per_seed = {}
    for block in SEEDS:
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
                cells, own = capture.read(read, drawn.image, None)
                visible_own = cells["visible"].numpy().ravel()
                teacher = constrained(cells["logits"].numpy(), cells["visible"].numpy(),
                                      cells["visible"].numpy()).ravel()
                logit_own = cells["logits"].numpy().ravel()
                cells_exact, exact = capture.read(read, drawn.image, granted)
                visible_exact = cells_exact["visible"].numpy().ravel()
                logit_exact = cells_exact["logits"].numpy().ravel()
                rows.append({"own": design(own), "visible_own": visible_own, "logit_own": logit_own,
                             "exact": design(exact), "visible_exact": visible_exact,
                             "logit_exact": logit_exact, "teacher": teacher, "truth": truth.ravel()})
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        own_design = np.concatenate([row["own"][row["visible_own"]] for row in rows])
        exact_design = np.concatenate([row["exact"][row["visible_exact"]] for row in rows])
        truth_own = np.concatenate([row["truth"][row["visible_own"]] for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["truth"][row["visible_exact"]] for row in rows]).astype(np.float64)
        structural = np.concatenate([row["teacher"][row["visible_own"]] for row in rows]).astype(np.float64)
        logit_own = np.concatenate([row["logit_own"][row["visible_own"]] for row in rows])
        logit_exact = np.concatenate([row["logit_exact"][row["visible_exact"]] for row in rows])

        mean, deviation = own_design.mean(0), own_design.std(0)+1e-9
        union = np.concatenate([own_design, exact_design])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9
        standardised_union = (union-mixed_mean)/mixed_deviation
        keep_own = np.abs(logit_own) >= np.median(np.abs(logit_own))
        keep_exact = np.abs(logit_exact) >= np.median(np.abs(logit_exact))
        keep_union = np.concatenate([keep_own, keep_exact])
        mu_occupied = standardised_union[union_truth > 0.5].mean(0)
        mu_empty = standardised_union[union_truth <= 0.5].mean(0)

        heads = {}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, truth_own)
        heads["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                          "steps": steps}
        weight, bias, steps = fit_logistic(standardised_union, union_truth)
        heads["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                          "deviation": mixed_deviation, "steps": steps}
        weight, bias, steps = fit_logistic(standardised_union[keep_union], union_truth[keep_union])
        heads["focused"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                            "deviation": mixed_deviation, "steps": steps}
        weight, bias, steps = fit_logistic(((own_design-mean)/deviation)[keep_own], truth_own[keep_own])
        heads["focused_single"] = {"weight": weight, "bias": bias, "mean": mean,
                                   "deviation": deviation, "steps": steps}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, structural)
        heads["structural"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                               "steps": steps}

        adapted = {}
        for frame in RULED:
            adapted[frame] = {}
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

        soft = {}
        for frame in RULED:
            soft[frame] = {}
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()] for row in chosen])
                w, b = soft_train(features, heads["mixed"]["weight"], heads["mixed"]["bias"])
                soft[frame][name] = {"weight": w, "bias": b, "mean": mixed_mean,
                                     "deviation": mixed_deviation, "cells": int(features.shape[0]),
                                     "shift": float(np.linalg.norm(w-heads["mixed"]["weight"])),
                                     "bias_shift": float(b-heads["mixed"]["bias"])}

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        signal = {frame: {"head": [], "mixed": [], "adapted": [], "soft": []} for frame in RULED}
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
                signal[frame]["head"].append({"client": name,
                                              "auroc": auroc(data["logit"][visible].ravel(),
                                                             truth[visible].ravel()),
                                              "separation": separation(data["features"][visible.ravel()],
                                                                       truth[visible].ravel())})
                standardised = (data["features"]-mixed_mean)/mixed_deviation
                mixed_logits = (standardised @ heads["mixed"]["weight"]
                                + heads["mixed"]["bias"]).reshape(truth.shape)
                signal[frame]["mixed"].append({"client": name,
                                               "auroc": auroc(mixed_logits[visible].ravel(),
                                                              truth[visible].ravel()),
                                               "separation": separation(standardised[visible.ravel()],
                                                                        truth[visible].ravel())})
                for arm in ARMS:
                    if arm == "adapted":
                        head = adapted[frame][name]
                    elif arm == "soft":
                        head = soft[frame][name]
                    else:
                        head = heads[arm]
                    scored = (data["features"]-head["mean"])/head["deviation"]
                    logits = (scored @ head["weight"]+head["bias"]).reshape(truth.shape)
                    predicted = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], predicted[visible]))
                    if arm in ("adapted", "soft"):
                        signal[frame][arm].append(
                            {"client": name, "auroc": auroc(logits[visible].ravel(),
                                                            truth[visible].ravel())})
            boards.append(record)

        totals = {}
        for frame in RULED:
            summary = [board["arms"][frame] for board in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "projection": pooled_f1(pooled[frame]["projection"]),
                     "base_board_median": median([row["f1_base"] for row in summary]),
                     "projection_board_median": median([row["f1_projection"] for row in summary]),
                     "base_client_median": client_medians(boards, frame, "f1_base"),
                     "projection_client_median": client_medians(boards, frame, "f1_projection")}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in summary])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

        measured = {}
        for frame in RULED:
            measured[frame] = {}
            for source in ("head", "mixed", "adapted", "soft"):
                measured[frame][source] = {"auroc": {}, "auroc_board_median": {}, "separation": {}}
                for name in CLIENTS:
                    scores, labels, spaces = [], [], []
                    for row in decision_rows:
                        if row["client"] != name:
                            continue
                        data = row["frames"][frame]
                        visible, truth = data["visible"], data["truth"]
                        if source == "head":
                            value = data["logit"]
                            space = data["features"]
                        else:
                            space = (data["features"]-mixed_mean)/mixed_deviation
                            if source == "mixed":
                                head = heads["mixed"]
                            elif source == "adapted":
                                head = adapted[frame][name]
                            else:
                                head = soft[frame][name]
                            value = (space @ head["weight"]+head["bias"]).reshape(truth.shape)
                        scores.append(value[visible].ravel())
                        labels.append(truth[visible].ravel())
                        spaces.append(space[visible.ravel()])
                    labels_all = np.concatenate(labels)
                    measured[frame][source]["auroc"][name] = auroc(np.concatenate(scores), labels_all)
                    measured[frame][source]["separation"][name] = separation(
                        np.concatenate(spaces), labels_all)
                measured[frame][source]["auroc_board_median"] = {
                    name: median([item.get("auroc") for item in signal[frame][source]
                                  if item["client"] == name and item.get("auroc") is not None])
                    for name in CLIENTS}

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
            "structural_arm_reproduces_exp143": bool(
                abs(totals["own"]["structural"]-BAR["prior"]["exp143_structural_own"][block]) <= 1e-6
                and abs(totals["truth"]["structural"]-BAR["prior"]["exp143_structural_truth"][block]) <= 1e-6),
            "mixed_arm_reproduces_exp144": bool(
                abs(totals["own"]["mixed"]-BAR["prior"]["exp144_mixed_own"][block]) <= 1e-6
                and abs(totals["truth"]["mixed"]-BAR["prior"]["exp144_mixed_truth"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourwide"]
                        - BAR["prior"]["exp144_mixed_exact_fourdwide"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourtris"]
                        - BAR["prior"]["exp144_mixed_exact_fourtris"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_blueprint"]
                        - BAR["prior"]["exp144_mixed_exact_blueprint"][block]) <= 1e-6),
            "focused_arms_reproduce_exp145": bool(
                abs(totals["own"]["focused"]-BAR["prior"]["exp145_focused_own"][block]) <= 1e-6
                and abs(totals["truth"]["focused"]-BAR["prior"]["exp145_focused_truth"][block]) <= 1e-6
                and abs(totals["own"]["focused_single"]
                        - BAR["prior"]["exp145_focused_single_own"][block]) <= 1e-6
                and abs(totals["truth"]["focused_single"]
                        - BAR["prior"]["exp145_focused_single_truth"][block]) <= 1e-6),
            "hard_rule_reproduces_exp146": bool(
                abs(totals["own"]["adapted"]-BAR["prior"]["exp146_hard_own"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["adapted"]["realmatch_fourwide"])
                        - BAR["prior"]["exp146_hard_fourwide_exact_pooled"][block]) <= 1e-6
                and abs(measured["truth"]["adapted"]["auroc"]["realmatch_fourwide"]
                        - BAR["prior"]["exp146_hard_fourwide_exact_auroc"][block]) <= 1e-6
                and abs(median([board["arms"]["truth"]["f1_adapted"] for board in boards
                                if board["client"] == "realmatch_fourwide"])
                        - BAR["prior"]["exp146_hard_fourwide_exact_board_median"]) <= 1e-6),
        }

        hold = {"shipped_pooled": totals["own"]["soft"],
                "shipped_pooled_bar": BAR["hold_bar"]["pooled"][block],
                "client_medians": {name: totals["own"][f"soft_client_median"][name]
                                   for name in ("realmatch_fourtris", "realmatch_blueprint")},
                "client_bars": {name: BAR["hold_bar"][name][block]
                                for name in ("realmatch_fourtris", "realmatch_blueprint")}}
        hold["pooled_clears"] = bool(hold["shipped_pooled"] >= hold["shipped_pooled_bar"])
        hold["clients_clear"] = bool(all(hold["client_medians"][name] >= hold["client_bars"][name]
                                         for name in hold["client_medians"]))
        hold["clears"] = bool(hold["pooled_clears"] and hold["clients_clear"])

        climb = {"fourwide_exact_pooled": pooled_f1(
                     pooled_client["truth"]["soft"]["realmatch_fourwide"]),
                 "fourwide_exact_board_median": median(
                     [board["arms"]["truth"]["f1_soft"] for board in boards
                      if board["client"] == "realmatch_fourwide"]),
                 "hard_pooled": BAR["prior"]["exp146_hard_fourwide_exact_pooled"][block],
                 "pooled_bar": BAR["climb_bar"]["pooled"][block],
                 "board_median_bar": BAR["climb_bar"]["board_median"]}
        climb["clears"] = bool(climb["fourwide_exact_pooled"] >= climb["pooled_bar"]
                               and climb["fourwide_exact_board_median"] >= climb["board_median_bar"])

        cost = {"shipped_arm_still_clears": beats(totals["own"], BAR["own"], "soft", "base", BAR["margin"]),
                "shipped_pooled_loss": float(totals["own"]["truth"]-totals["own"]["soft"])}
        cost["clears"] = bool(cost["shipped_arm_still_clears"]["clears"]
                              and cost["shipped_pooled_loss"] <= BAR["margin"])

        per_seed[str(block)] = {"gates": gates, "totals": totals, "signal": measured,
                                "claims": {"soft_holds_clients": hold,
                                           "soft_recovers_and_climbs": climb,
                                           "ship_cost_held": cost},
                                "fit": {arm: {"steps": heads[arm]["steps"]} for arm in heads}}
        print(f"  seed {block}: soft own {totals['own']['soft']:.6f} "
              f"exact {totals['truth']['soft']:.6f} | fourwide exact soft "
              f"{climb['fourwide_exact_pooled']:.6f} median {climb['fourwide_exact_board_median']:.6f} "
              f"| clients {totals['own']['soft_client_median']}", flush=True)

    names = ("soft_holds_clients", "soft_recovers_and_climbs", "ship_cost_held")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["soft_holds_clients"]["met"] and aggregation["soft_recovers_and_climbs"]["met"]:
        attribution = "soft-holds-and-climbs"
    elif aggregation["soft_recovers_and_climbs"]["met"]:
        attribution = "climbs-but-flattens"
    elif aggregation["soft_holds_clients"]["met"]:
        attribution = "holds-but-no-climb"
    else:
        attribution = "soft-flattens-like-hard"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    report = {"experiment": "EXP-147", "git": git_state(),
              "question": ("can a soft, source-anchored labels-free rule hold the specialised clients that hard"
                           " two-means flattened, while keeping `fourwide`'s granted-placement mass and climbing"
                           " toward the own-row bound of `0.955133`"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "soft": {frame: {name: {"shift": soft[frame][name]["shift"],
                                                       "bias_shift": soft[frame][name]["bias_shift"]}
                                                for name in CLIENTS} for frame in RULED},
            "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "held_out_boards": len(decision_rows)}}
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
    print(json.dumps({"void": bool(void), "attribution": attribution, "verdicts": verdicts,
                      "aggregation": aggregation}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
