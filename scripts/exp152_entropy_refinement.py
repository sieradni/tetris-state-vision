"""EXP-152: is `fourwide`'s in-domain direction recoverable without labels?

EXP-151 closed the other two candidates. The frozen `64`-feature cell view carries the client's occupancy - an
in-domain *labeled* linear read reaches `0.955133` at the granted placement, and a declared `512`-unit nonlinear
read does not exceed it - while every deployable arm, fitted on other clients' boards, reads `0.493983` there.
The term that separates them is where the map is fitted, and the only label-free rule measured against it so far
is EXP-146's generative one: hard two-means on the client's own unlabelled cells, which EXP-150's soft-EM
partition moved by `0.005618`.

This card applies the discriminative criterion on the same unlabelled cells: a linear map initialised at that
cluster discriminant and rotated by entropy minimisation under a balanced-class prior, at fixed norm, with no
source anchor. The rule is a deterministic function of one client's own unlabelled features, so it is fixed
before any held-out label is read. It ships nothing: no head, threshold, selector or cell view changes, and the
report records `deployable: false`.

The protocol is EXP-146's, unchanged: the same frozen `64` features from the same forward pass, the same fit-corpus
standardisation, the same plain `> 0` crossing, the same `120` held-out boards and the same three paired fit
draws. The cluster arm, the soft arm, the truth refit, the mixed map, the shipped head and the deterministic
projection are gate arms at the tolerances the cards that recorded them used.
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
ARMS = ("truth", "mixed", "adapted", "soft", "refined")
STEPS = 200
PRIOR = 0.5
MARGIN = 0.020
BOUND = 0.9551330798479089

BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "bound": BOUND,
    "shipping_frame": ("`own` - the checkpoint's own placement, `lattice=None` - is the shipping frame and claim"
                       " (1) is scored there; `truth`, the granted placement, is a diagnostic no deployment can"
                       " compute and is where EXP-145's `0.955133` bound and EXP-146's `0.493983`-class read live"),
    "question": ("whether a linear map at the client's own shipping placement, initialised at EXP-146's cluster"
                 " discriminant and rotated by entropy minimisation under a balanced prior with no source anchor,"
                 " lifts the label-free read by the `0.020` floor without spending a specialised client"),
    "rule": {
        "objective": "mean binary entropy of sigmoid(x.w+b) over the client's own unlabelled cells",
        "gradient": "dH/dw = -mean[ z . p (1-p) . x ], z = x.w+b, the exact derivative",
        "constraints": ("norm held at r = ||w0|| (restored every step) and predicted mass held at the balanced"
                        " prior pi = 0.5 (intercept solved by bisection to 1e-12)"),
        "step": "eta = 1/mean(||x||^2) over that client's cells at that frame, computed once; 200 steps",
        "seed": ("deterministic - no random draw, so identical across the three fit draws given the same"
                 " features"),
        "decision": "score > 0, the same plain crossing every arm in this line uses",
        "no_anchor": ("the source map enters only as the initialisation; there is no anchor term and no source"
                      " parameter in the objective, the term EXP-147 measured as pinning `fourwide` to an"
                      " inverted source direction"),
    },
    "ceiling": {"client": QUESTION_CLIENT, "frame": "own", "pooled": 0.6511066398390343,
                "board_median": 0.6428571428571429,
                "note": ("EXP-145's linear read fitted on that client's own labels at the shipping frame; no"
                         " linear map at that frame can exceed it, and it is not the granted placement's"
                         " `0.955133`, which is a different frame")},
    "claims": {
        "refines_at_shipping": {
            "pooled_bar": {"0": 0.49526350900600397+MARGIN, "1": 0.4952965508039229+MARGIN,
                           "2": 0.4953626476279442+MARGIN},
            "fourwide_board_median_bar": 0.454106+MARGIN},
        "climbs_at_granted": {
            "fourwide_pooled_bar": {"0": 0.49398303412901956+MARGIN, "1": 0.49408050513022883+MARGIN,
                                    "2": 0.49398303412901956+MARGIN},
            "fourwide_board_median_bar": 0.5195658914728682+MARGIN,
            "fourwide_auroc_bar": {"0": 0.8504606048851026, "1": 0.8500606232792481,
                                   "2": 0.8511427590580922}},
        "holds_clients": {
            "fourtris_median_bar": {"0": 0.6382868937048504-MARGIN, "1": 0.6251027357050605-MARGIN,
                                    "2": 0.65316421167485-MARGIN},
            "blueprint_median_bar": {"0": 0.6569296375266525-MARGIN, "1": 0.6505804311774461-MARGIN,
                                     "2": 0.6474120082815735-MARGIN},
            "fourwide_median_bar": 0.3496131042106321+MARGIN,
            "pooled_bar": 0.4556379977009091+MARGIN,
            "board_median_bar": 0.39801980198019804+MARGIN,
            "truth_loss_bar": MARGIN,
        },
    },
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
        "exp146_hard_fourwide_exact_auroc": {0: 0.8504606048851026, 1: 0.8500606232792481,
                                             2: 0.8511427590580922},
        "exp147_soft_own": {0: 0.5266583229036296, 1: 0.5230951775574201, 2: 0.5310658359993264},
        "exp147_soft_fourwide_exact_pooled": {0: 0.0020986358866736617, 1: 0.0011052777010223818,
                                              2: 0.0010878433505575197},
        "exp145_fourwide_own_oracle": {"pooled": 0.6511066398390343, "board_median": 0.6428571428571429},
    },
    "no_deployable_read": ("this card ships nothing. Every arm is a diagnostic comparison on the standing held-out"
                           " population; the checkpoint's head, the standardisation, the V-365 un-standardisation,"
                           " the plain `> 0` crossing and every selector are untouched, so no accuracy,"),
    "note": ("structural surface's figures are priors read from the reports that recorded them; only the arms the"
             " claims are compared against are gates, at the tolerance each recording card used"),
}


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


def sigmoid(values):
    return 1.0/(1.0+np.exp(-values))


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


def mean_entropy(features, weight, bias):
    probability = sigmoid(features @ weight + bias)
    clipped = np.clip(probability, 1e-12, 1.0-1e-12)
    return float(np.mean(-(clipped*np.log(clipped)+(1.0-clipped)*np.log(1.0-clipped))))


def solve_bias(features, weight, prior, low=-80.0, high=80.0, iterations=70):
    """The intercept that puts the mean predicted probability exactly at the balanced prior."""
    for _ in range(iterations):
        middle = 0.5*(low+high)
        if float(sigmoid(features @ weight + middle).mean()) < prior:
            low = middle
        else:
            high = middle
    return 0.5*(low+high)


def refine(features, weight, bias, steps=STEPS, prior=PRIOR):
    """Entropy minimisation at fixed norm under a balanced-class prior: the card's one changed mechanism.

    V-376: the declared step `eta = 1/mean(||x||^2)` is the *first trial* step, and a step that does not lower
    the mean entropy is halved before it is taken, so no accepted step raises the objective. If no halving of the
    first trial lowers it, the rule stops there: the entropy criterion has nothing left to improve at that
    client and frame, and the map is the cluster discriminant unchanged. Both outcomes are recorded.
    """
    w = np.asarray(weight, dtype=np.float64).copy()
    radius = float(np.linalg.norm(w))
    if radius <= 0.0:
        raise RuntimeError("the cluster discriminant is the zero vector; the rule has no initialisation")
    b = solve_bias(features, w, prior)
    initial = mean_entropy(features, w, b)
    current = initial
    scale = 1.0/float(np.mean(np.sum(features**2, axis=1)))
    used = 0
    halvings = 0
    monotone = True
    norm_error = 0.0
    prior_error = 0.0
    trace = []
    for step in range(1, steps+1):
        z = features @ w + b
        p = sigmoid(z)
        gradient = -np.mean((z*p*(1.0-p))[:, None]*features, axis=0)
        trial = scale
        accepted = False
        for _ in range(20):
            candidate = w-trial*gradient
            candidate = candidate*(radius/float(np.linalg.norm(candidate)))
            candidate_b = solve_bias(features, candidate, prior)
            value = mean_entropy(features, candidate, candidate_b)
            if value <= current-1e-15:
                monotone = monotone and bool(value <= current)
                w, b, current = candidate, candidate_b, value
                used = step
                accepted = True
                break
            trial *= 0.5
            halvings += 1
        if not accepted:
            break
        norm_error = max(norm_error, abs(float(np.linalg.norm(w))/radius-1.0))
        prior_error = max(prior_error, abs(float(sigmoid(features @ w + b).mean())-prior))
        if step % 50 == 0:
            trace.append({"step": step, "entropy": current, "bias": float(b),
                          "occupied_mass": float(sigmoid(features @ w + b).mean())})
    cosine = float(w @ weight/(radius*radius))
    return w, float(b), {
        "steps": steps, "steps_used": used, "halvings": halvings, "radius": radius, "eta": scale,
        "entropy_initial": initial, "entropy_final": mean_entropy(features, w, b),
        "entropy_monotone": monotone, "norm_error": norm_error, "prior_error": prior_error,
        "angle_degrees": float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
        "occupied_mass": float(sigmoid(features @ w + b).mean()), "trace": trace,
    }


def predict_board(rows, grid, visible, logits):
    return (logits.reshape(grid.shape) > 0) & visible


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp152-entropy-refinement.json")
    parser.add_argument("--probe", action="store_true",
                        help="run one seed, print the arms and write no report")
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

        arm_maps = {frame: {} for frame in RULED}
        refinement = {frame: {} for frame in RULED}
        for frame in RULED:
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()] for row in chosen])
                first, second = two_means(features, mu_empty, mu_occupied)
                empty, occupied = orient(first, second, mu_empty, mu_occupied)
                direction = occupied-empty
                cluster = {"weight": direction, "bias": float(-direction @ (empty+occupied)/2.0),
                           "mean": mixed_mean, "deviation": mixed_deviation,
                           "cells": int(features.shape[0])}
                w, b = soft_train(features, heads["mixed"]["weight"], heads["mixed"]["bias"])
                soft = {"weight": w, "bias": b, "mean": mixed_mean, "deviation": mixed_deviation,
                        "cells": int(features.shape[0])}
                refined_w, refined_b, trace = refine(features, cluster["weight"], cluster["bias"])
                refined = {"weight": refined_w, "bias": refined_b, "mean": mixed_mean,
                           "deviation": mixed_deviation, "cells": int(features.shape[0])}
                arm_maps[frame][name] = {"adapted": cluster, "soft": soft, "refined": refined,
                                         "truth": heads["truth"], "mixed": heads["mixed"]}
                refinement[frame][name] = trace
                print(f"  seed {block} {frame} {name}: entropy {trace['entropy_initial']:.6f} -> "
                      f"{trace['entropy_final']:.6f} | rotation {trace['angle_degrees']:.3f} deg | "
                      f"mass {trace['occupied_mass']:.4f}", flush=True)

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        scores_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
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
                    head = arm_maps[frame][name][arm]
                    scored = (data["features"]-head["mean"])/head["deviation"]
                    logits = (scored @ head["weight"]+head["bias"]).reshape(truth.shape)
                    predicted = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], predicted[visible]))
                    scores_client[frame][arm][name].append((truth[visible], logits[visible]))
            boards.append(record)

        totals = {}
        aurocs = {}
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
            aurocs[frame] = {arm: {name: auroc(np.concatenate([pair[1] for pair in scores_client[frame][arm][name]]),
                                               np.concatenate([pair[0] for pair in scores_client[frame][arm][name]]))
                                   for name in CLIENTS} for arm in ARMS}

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-0.4556379977009091) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-0.5224876680530032) <= 1e-12),
            "projection_reproduced": bool(abs(totals["own"]["projection"]-0.5043896321070235) <= 1e-12),
            "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]-0.5562048133108844) <= 1e-12),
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
                        - BAR["prior"]["exp146_hard_fourwide_exact_board_median"]) <= 1e-6
                and abs(aurocs["truth"]["adapted"][QUESTION_CLIENT]
                        - BAR["prior"]["exp146_hard_fourwide_exact_auroc"][block]) <= 1e-6),
            "soft_rule_reproduces_exp147": bool(
                abs(totals["own"]["soft"]-BAR["prior"]["exp147_soft_own"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["soft"][QUESTION_CLIENT])
                        - BAR["prior"]["exp147_soft_fourwide_exact_pooled"][block]) <= 1e-6),
            "refinement_well_posed": bool(
                all(refinement[frame][name]["entropy_final"] <= refinement[frame][name]["entropy_initial"]+1e-12
                    and refinement[frame][name]["entropy_monotone"]
                    and refinement[frame][name]["norm_error"] <= 1e-9
                    and refinement[frame][name]["prior_error"] <= 1e-9
                    for frame in RULED for name in CLIENTS)),
        }

        own = totals["own"]
        granted = totals["truth"]
        refined_fourwide_own_median = own["refined_client_median"][QUESTION_CLIENT]
        claims = {
            "refines_at_shipping": {
                "pooled": own["refined"],
                "pooled_bar": BAR["claims"]["refines_at_shipping"]["pooled_bar"][str(block)],
                "pooled_clears": bool(own["refined"]
                                      >= BAR["claims"]["refines_at_shipping"]["pooled_bar"][str(block)]),
                "fourwide_board_median": refined_fourwide_own_median,
                "fourwide_board_median_bar": BAR["claims"]["refines_at_shipping"]["fourwide_board_median_bar"],
                "fourwide_board_median_clears": bool(
                    refined_fourwide_own_median
                    >= BAR["claims"]["refines_at_shipping"]["fourwide_board_median_bar"]),
                "clears": bool(own["refined"]
                               >= BAR["claims"]["refines_at_shipping"]["pooled_bar"][str(block)]
                               and refined_fourwide_own_median
                               >= BAR["claims"]["refines_at_shipping"]["fourwide_board_median_bar"])},
            "climbs_at_granted": {
                "fourwide_pooled": pooled_f1(pooled_client["truth"]["refined"][QUESTION_CLIENT]),
                "fourwide_pooled_bar": BAR["claims"]["climbs_at_granted"]["fourwide_pooled_bar"][str(block)],
                "fourwide_board_median": median([board["arms"]["truth"]["f1_refined"] for board in boards
                                                 if board["client"] == QUESTION_CLIENT]),
                "fourwide_board_median_bar": BAR["claims"]["climbs_at_granted"]["fourwide_board_median_bar"],
                "fourwide_auroc": aurocs["truth"]["refined"][QUESTION_CLIENT],
                "fourwide_auroc_bar": BAR["claims"]["climbs_at_granted"]["fourwide_auroc_bar"][str(block)],
                "clears": None},
            "holds_clients": {
                "fourtris_board_median": own["refined_client_median"]["realmatch_fourtris"],
                "fourtris_bar": BAR["claims"]["holds_clients"]["fourtris_median_bar"][str(block)],
                "blueprint_board_median": own["refined_client_median"]["realmatch_blueprint"],
                "blueprint_bar": BAR["claims"]["holds_clients"]["blueprint_median_bar"][str(block)],
                "fourwide_board_median": refined_fourwide_own_median,
                "fourwide_bar": BAR["claims"]["holds_clients"]["fourwide_median_bar"],
                "pooled": own["refined"], "pooled_bar": BAR["claims"]["holds_clients"]["pooled_bar"],
                "board_median": own["refined_board_median"],
                "board_median_bar": BAR["claims"]["holds_clients"]["board_median_bar"],
                "truth_loss": own["truth"]-own["refined"],
                "truth_loss_bar": BAR["claims"]["holds_clients"]["truth_loss_bar"],
                "clears": None},
        }
        claims["climbs_at_granted"]["clears"] = bool(
            claims["climbs_at_granted"]["fourwide_pooled"]
            >= claims["climbs_at_granted"]["fourwide_pooled_bar"]
            and claims["climbs_at_granted"]["fourwide_board_median"]
            >= claims["climbs_at_granted"]["fourwide_board_median_bar"]
            and claims["climbs_at_granted"]["fourwide_auroc"]
            >= claims["climbs_at_granted"]["fourwide_auroc_bar"])
        claims["holds_clients"]["clears"] = bool(
            claims["holds_clients"]["fourtris_board_median"] >= claims["holds_clients"]["fourtris_bar"]
            and claims["holds_clients"]["blueprint_board_median"] >= claims["holds_clients"]["blueprint_bar"]
            and claims["holds_clients"]["fourwide_board_median"] >= claims["holds_clients"]["fourwide_bar"]
            and claims["holds_clients"]["pooled"] >= claims["holds_clients"]["pooled_bar"]
            and claims["holds_clients"]["board_median"] >= claims["holds_clients"]["board_median_bar"]
            and claims["holds_clients"]["truth_loss"] <= claims["holds_clients"]["truth_loss_bar"])

        per_seed[str(block)] = {"gates": gates, "totals": totals, "aurocs": aurocs,
                                "refinement": refinement, "claims": claims}
        print(f"  seed {block}: refined own {own['refined']:.6f} (hard {own['adapted']:.6f}), "
              f"fourwide own median {refined_fourwide_own_median:.6f}, "
              f"granted fourwide {claims['climbs_at_granted']['fourwide_pooled']:.6f}", flush=True)
        if arguments.probe:
            print(json.dumps({"probe": "EXP-152", "gates": gates,
                              "claims": {k: v["clears"] for k, v in claims.items()},
                              "refinement": {frame: {name: {k: v for k, v in trace.items() if k != "trace"}
                                                     for name, trace in refinement[frame].items()}
                                             for frame in RULED}},
                             indent=1, default=json_ready), flush=True)
            print(f"probe seconds {time.perf_counter()-started:.1f}", flush=True)
            return 0

    names = ("refines_at_shipping", "climbs_at_granted", "holds_clients")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}

    if void:
        attribution = "void"
    elif aggregation["refines_at_shipping"]["met"] and aggregation["holds_clients"]["met"]:
        attribution = "label-free-refinement-deploys"
    elif aggregation["refines_at_shipping"]["met"]:
        attribution = "refines-at-a-client-cost"
    elif aggregation["climbs_at_granted"]["met"]:
        attribution = "diagnostic-climb-only"
    else:
        attribution = "refinement-stalls"

    spread = {}
    for key, frame, arm in (("refined_shipped", "own", "refined"), ("refined_granted", "truth", "refined"),
                            ("hard_shipped", "own", "adapted")):
        values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
        spread[key] = {"values": values, "spread": float(max(values)-min(values))}

    report = {"experiment": "EXP-152", "git": git_state(), "question": BAR["question"],
              "shipping_frame": BAR["shipping_frame"], "bar": BAR, "deployable": False,
              "void": bool(void), "verdicts": verdicts, "attribution": attribution,
              "aggregation": aggregation, "spread": spread, "seeds": per_seed,
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards_per_client": arguments.boards,
                             "fit_boards_per_client": arguments.budget, "seeds": list(SEEDS),
                             "steps": STEPS, "prior": PRIOR, "frames": list(RULED)}}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        print(f"{path} exists; pass --overwrite-existing to re-issue", flush=True)
        return 1
    path.write_text(json.dumps(report, indent=1, default=json_ready)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts}, indent=1), flush=True)
    print(f"EXP-152 wrote {path} in {report['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
