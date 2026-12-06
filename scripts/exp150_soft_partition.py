"""EXP-150: is the remaining `fourwide` gap the partition itself?

EXP-149 settled the selector: committing each client on the correlation between the source map and its own
cluster discriminant holds the specialised clients and reorients `fourwide` in all three seeds, reading
`0.493983`/`0.494081`/`0.493983` pooled and `0.519566` at the board median there. EXP-146's own-row bound is
`0.955133` pooled / `0.964071` median, so more than half of `fourwide`'s mass is still unreached.

This card changes exactly one thing: the partition inside the cluster arm. Hard two-means assigns every cell to
one component before the discriminant is formed; a soft expectation-maximisation partition weights each cell by
its posterior, and the discriminant is the responsibility-weighted version of the same two centroids.

1. Two diagonal-covariance Gaussian components, initialised at the fit corpus's class means (`mu_empty`,
   `mu_occupied`) with unit variances and equal mixing weights - the same source orientation EXP-146 uses.
2. At most `25` EM iterations on the client's own unlabelled cells, stopping when the mean log-likelihood changes
   by less than `1e-9` (the fit's own iteration count and tolerance), with a variance floor of `1e-3` (its ridge).
3. Orientation by the source: the component nearer `mu_occupied` is the occupied class.
4. The discriminant is fitted on the soft responsibilities - `c_k = sum_i r_ik x_i / sum_i r_ik`, `w = c_1 - c_0`,
   `b = -w . (c_0 + c_1)/2` - so the read-out is one linear map and plain `logit > 0`.

The selector is EXP-149's with its threshold unchanged at `0.5`, its statistic recomputed against the soft
partition. Everything else - head, cell view, standardisation, `540` fit boards, the `120` held-out boards - is
byte-identical to EXP-142 through EXP-149.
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
ARMS = ("truth", "mixed", "focused", "focused_single", "structural", "adapted", "soft", "choice",
        "softclu", "choice2")
BAR = {"seeds": SEEDS,
       "margin": 0.020,
       "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement"
                    " is a diagnostic no deployment can compute, so the adapted arm's exact-frame numbers say"
                    " whether the features suffice and its shipped-frame numbers are what would ship"),
       "rule": ("label-free per-client choice on the threshold-free CONTRAST statistic: the Pearson"
                " correlation between the `mixed` head's logits - the head fitted only on the labelled"
                " `540`-board fit rows - and EXP-146's deterministic two-means discriminant (initialised at the"
                " source class means and oriented by them, so no label defines it) on that client's own"
                " unlabelled cells; `correlation >= 0.5` commits the client to EXP-147's soft source-anchored"
                " map, `correlation < 0.5` to EXP-146's unanchored cluster map; no target label, no held-out"
                " label, no projection, no exact-constraint term, no per-board term, plain `logit > 0` after"
                " the choice"),
       "refuted_statistic": ("the source map's AUROC against the clusters' implied classes, which EXP-148"
                             " proposed; measured in probes `r2`/`r3` at `0.6380`-class for `fourwide` against"
                             " `0.9321`/`0.9277`, i.e. no separation, because the implied classes are only"
                             " `0.694`-accurate at that client and placement and the nearest-centroid encoding"
                             " mixes the discriminant's ranking with its threshold"),
       "selector": {"threshold": 0.5,
                    "admission": ("`probe_separates` is an admission gate (V-369): the statistic must fall below"
                                  " the threshold for `realmatch_fourwide` at the granted placement while"
                                  " staying at or above it for the other two clients"),
                    "expected": {"own": {"realmatch_fourtris": 0.9073, "realmatch_fourwide": 0.6675,
                                         "realmatch_blueprint": 0.9017},
                                 "truth": {"realmatch_fourtris": 0.9956, "realmatch_fourwide": 0.1861,
                                           "realmatch_blueprint": 0.9959}},
                    "expected_note": ("the `mixed` head's recorded per-client AUROC in EXP-148's report is the"
                                      " expected value of this statistic, attenuated only by the pseudo-labels'"
                                      " own error (`0.85`-`0.93` AUROC for the cluster map), so the granted"
                                      " placement is expected to commit `fourwide` to the cluster map and the"
                                      " other two clients to the soft map, and the shipped frame all three to"
                                      " the soft map")},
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
                                                2: 0.6916083916083915},
                 "exp147_soft_own": {0: 0.5266583229036296, 1: 0.5230951775574201,
                                     2: 0.5310658359993264},
                 "exp147_soft_fourtris": {0: 0.6382868937048504, 1: 0.6251027357050605,
                                          2: 0.65316421167485},
                 "exp147_soft_blueprint": {0: 0.6569296375266525, 1: 0.6505804311774461,
                                           2: 0.6474120082815735},
                 "exp147_soft_fourwide_exact_pooled": {0: 0.0020986358866736617,
                                                       1: 0.0011052777010223818,
                                                       2: 0.0010878433505575197},
                 "exp147_soft_fourwide_exact_board_median": 0.0,
                 "exp148_choice_own": {0: 0.5266583229036296, 1: 0.5230951775574201,
                                       2: 0.5310658359993264},
                 "exp148_cosine_all_positive": True,
                 "exp149_choice_own": {0: 0.5266583229036296, 1: 0.5230951775574201,
                                       2: 0.5310658359993264},
                 "exp149_choice_exact_pooled": {0: 0.7185302390998595, 1: 0.7204509423991543,
                                                2: 0.7178226514486391},
                 "exp149_choice_fourwide_exact_pooled": {0: 0.49398303412901956,
                                                         1: 0.49408050513022883,
                                                         2: 0.49398303412901956},
                 "exp149_choice_fourwide_exact_board_median": 0.5195658914728682,
                 "exp149_choice_fourwide_exact_auroc": {0: 0.8504606048851026, 1: 0.8500606232792481,
                                                        2: 0.8511427590580922},
                 "exp149_agreement": {
                     "realmatch_fourtris": {0: 0.761781, 1: 0.747346, 2: 0.759276},
                     "realmatch_fourwide": {0: 0.166067, 1: 0.130017, 2: 0.149630},
                     "realmatch_blueprint": {0: 0.764353, 1: 0.746769, 2: 0.761068}}},
       "recovery_bar": {"realmatch_fourwide": 0.061072+0.020},
       "auc": {"chance": 0.5, "floor": 0.020, "oriented_above": 0.520},
       "hold_bar": {"pooled": {0: 0.5400303927057506-0.020, 1: 0.5343989453736508-0.020,
                               2: 0.5322066326530612-0.020},
                    "realmatch_fourtris": {0: 0.6382868937048504-0.020, 1: 0.6251027357050605-0.020,
                                           2: 0.65316421167485-0.020},
                    "realmatch_blueprint": {0: 0.6569296375266525-0.020, 1: 0.6505804311774461-0.020,
                                            2: 0.6474120082815735-0.020}},
       "reorient_bar": {"fourwide_exact_pooled": 0.061072+0.020, "fourwide_exact_board_median": 0.061072+0.020,
                        "fourwide_exact_auroc": 0.520},
       "climb_bar": {"pooled": {0: 0.49398303412901956+0.020, 1: 0.49408050513022883+0.020,
                                2: 0.49398303412901956+0.020},
                     "board_median": 0.5195658914728682+0.020},
       "soft_parameters": {"rounds": 5, "temperature": 0.5, "ridge": 1e-3, "anchor": 0.10,
                           "iterations": 25, "tolerance": 1e-9},
       "em": {"components": 2, "iterations": 25, "tolerance": 1e-9, "variance_floor": 1e-3,
              "initialisation": "fit class means, unit variances, equal weights",
              "discriminant": "responsibility-weighted centroids, w = c1 - c0, b = -w.(c0+c1)/2"},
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


def soft_partition(features, mu_empty, mu_occupied, iterations=25, tolerance=1e-9, floor=1e-3):
    """Two diagonal-covariance components by EM, initialised and oriented by the source class means.

    Returns the responsibilities, the component means and the iterations used. No label enters: `features` are
    one client's own unlabelled cells and the initialisation is the fit corpus's class means.
    """
    means = np.stack([mu_empty, mu_occupied]).astype(np.float64)
    variances = np.ones_like(means)
    weights = np.full(2, 0.5)
    count = max(int(features.shape[0]), 1)
    previous = None
    used = 0
    for step in range(1, iterations+1):
        used = step
        logp = []
        for index in range(2):
            var = variances[index]
            logp.append(np.log(weights[index]+1e-12)
                        - 0.5*np.sum(np.log(2*np.pi*var))
                        - 0.5*np.sum((features-means[index])**2/var, axis=1))
        logp = np.stack(logp, axis=1)
        top = logp.max(1, keepdims=True)
        lognorm = top[:, 0]+np.log(np.exp(logp-top).sum(1))
        responsibilities = np.exp(logp-lognorm[:, None])
        mass = responsibilities.sum(0)+1e-12
        means = (responsibilities.T @ features)/mass[:, None]
        variances = np.maximum((responsibilities.T @ (features**2))/mass[:, None]-means**2, floor)
        weights = mass/count
        total = float(lognorm.mean())
        if previous is not None and abs(total-previous) < tolerance:
            break
        previous = total
    return responsibilities, means, used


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
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp150-soft-partition.json")
    parser.add_argument("--probe", action="store_true",
                        help="run the first seed only and print the selector statistic without writing a report")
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

        softclu = {}
        for frame in RULED:
            softclu[frame] = {}
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()] for row in chosen])
                responsibilities, means, used = soft_partition(features, mu_empty, mu_occupied)
                first, second = orient(means[0], means[1], mu_empty, mu_occupied)
                direction = second-first
                softclu[frame][name] = {"weight": direction,
                                        "bias": float(-direction @ (first+second)/2.0),
                                        "mean": mixed_mean, "deviation": mixed_deviation,
                                        "cells": int(features.shape[0]),
                                        "iterations": int(used),
                                        "occupied_mass": float(responsibilities[:, 1].mean())}

        choice = {}
        choice2 = {}
        agreement = {}
        for frame in RULED:
            choice[frame] = {}
            choice2[frame] = {}
            agreement[frame] = {}
            source_weight = heads["mixed"]["weight"]
            source_bias = heads["mixed"]["bias"]
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()] for row in chosen])
                first, second = two_means(features, mu_empty, mu_occupied)
                empty, occupied = orient(first, second, mu_empty, mu_occupied)
                distance = ((features[:, None, :]-np.stack([empty, occupied])[None, :, :])**2).sum(-1)
                implied = (distance.argmin(1) == 1).astype(np.float64)
                source_scores = features @ source_weight+source_bias
                statistic = auroc(source_scores, implied)
                cluster_weight = adapted[frame][name]["weight"]
                cosine = float(source_weight @ cluster_weight
                               / (np.linalg.norm(source_weight)*np.linalg.norm(cluster_weight)+1e-12))
                discriminant = features @ cluster_weight+adapted[frame][name]["bias"]
                truth_labels = np.concatenate(
                    [row["frames"][frame]["truth"][row["frames"][frame]["visible"]].ravel()
                     for row in chosen]).astype(np.float64)
                diagnosis = {"discriminant_vs_truth": auroc(discriminant, truth_labels),
                             "discriminant_vs_implied": auroc(discriminant, implied),
                             "source_vs_truth": auroc(source_scores, truth_labels),
                             "implied_vs_truth": auroc(implied.astype(np.float64), truth_labels)}
                score_agreement = float(np.corrcoef(source_scores, discriminant)[0, 1])
                agreement[frame][name] = {"statistic": None if statistic is None else float(statistic),
                                          "score_agreement": score_agreement,
                                          "cosine": cosine,
                                          "implied_occupied": float(implied.mean()),
                                          "diagnosis": diagnosis}
                choice[frame][name] = (soft[frame][name]
                                       if score_agreement >= BAR["selector"]["threshold"]
                                       else adapted[frame][name])
                soft_weight = softclu[frame][name]["weight"]
                soft_discriminant = features @ soft_weight+softclu[frame][name]["bias"]
                soft_agreement = float(np.corrcoef(source_scores, soft_discriminant)[0, 1])
                agreement[frame][name]["soft_agreement"] = soft_agreement
                agreement[frame][name]["soft_cosine"] = float(
                    source_weight @ soft_weight
                    / (np.linalg.norm(source_weight)*np.linalg.norm(soft_weight)+1e-12))
                choice2[frame][name] = (soft[frame][name]
                                        if soft_agreement >= BAR["selector"]["threshold"]
                                        else softclu[frame][name])

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        signal = {frame: {"head": [], "mixed": [], "adapted": [], "soft": [], "choice": [],
                          "softclu": [], "choice2": []} for frame in RULED}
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
                    elif arm == "choice":
                        head = choice[frame][name]
                    elif arm == "softclu":
                        head = softclu[frame][name]
                    elif arm == "choice2":
                        head = choice2[frame][name]
                    else:
                        head = heads[arm]
                    scored = (data["features"]-head["mean"])/head["deviation"]
                    logits = (scored @ head["weight"]+head["bias"]).reshape(truth.shape)
                    predicted = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], predicted[visible]))
                    if arm in ("adapted", "soft", "choice", "softclu", "choice2"):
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
            for source in ("head", "mixed", "adapted", "soft", "choice", "softclu", "choice2"):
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
                            elif source == "soft":
                                head = soft[frame][name]
                            elif source == "choice":
                                head = choice[frame][name]
                            elif source == "softclu":
                                head = softclu[frame][name]
                            else:
                                head = choice2[frame][name]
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
            "soft_rule_reproduces_exp147": bool(
                abs(totals["own"]["soft"]-BAR["prior"]["exp147_soft_own"][block]) <= 1e-6
                and abs(totals["own"]["soft_client_median"]["realmatch_fourtris"]
                        - BAR["prior"]["exp147_soft_fourtris"][block]) <= 1e-6
                and abs(totals["own"]["soft_client_median"]["realmatch_blueprint"]
                        - BAR["prior"]["exp147_soft_blueprint"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["soft"]["realmatch_fourwide"])
                        - BAR["prior"]["exp147_soft_fourwide_exact_pooled"][block]) <= 1e-6
                and abs(median([board["arms"]["truth"]["f1_soft"] for board in boards
                                if board["client"] == "realmatch_fourwide"])
                        - BAR["prior"]["exp147_soft_fourwide_exact_board_median"]) <= 1e-6),
            "cosine_choice_reproduces_exp148": bool(
                BAR["prior"]["exp148_cosine_all_positive"]
                and all(agreement[frame][name]["cosine"] > 0.0 for frame in RULED for name in CLIENTS)),
            "probe_separates": bool(
                agreement["truth"]["realmatch_fourwide"]["score_agreement"]
                < BAR["selector"]["threshold"]
                and all(agreement["truth"][name]["score_agreement"] >= BAR["selector"]["threshold"]
                        for name in ("realmatch_fourtris", "realmatch_blueprint"))),
            "incumbent_reproduces_exp149": bool(
                abs(totals["own"]["choice"]-BAR["prior"]["exp149_choice_own"][block]) <= 1e-6
                and abs(totals["truth"]["choice"]-BAR["prior"]["exp149_choice_exact_pooled"][block]) <= 1e-6
                and abs(pooled_f1(pooled_client["truth"]["choice"]["realmatch_fourwide"])
                        - BAR["prior"]["exp149_choice_fourwide_exact_pooled"][block]) <= 1e-6
                and abs(median([board["arms"]["truth"]["f1_choice"] for board in boards
                                if board["client"] == "realmatch_fourwide"])
                        - BAR["prior"]["exp149_choice_fourwide_exact_board_median"]) <= 1e-6
                and abs(measured["truth"]["choice"]["auroc"]["realmatch_fourwide"]
                        - BAR["prior"]["exp149_choice_fourwide_exact_auroc"][block]) <= 1e-6
                and all(abs(agreement[frame][name]["score_agreement"]
                            - BAR["prior"]["exp149_agreement"][name][block]) <= 1e-6
                        for frame in RULED for name in CLIENTS)),
            "soft_probe_separates": bool(
                agreement["truth"]["realmatch_fourwide"]["soft_agreement"]
                < BAR["selector"]["threshold"]
                and all(agreement["truth"][name]["soft_agreement"] >= BAR["selector"]["threshold"]
                        for name in ("realmatch_fourtris", "realmatch_blueprint"))),
        }

        climb = {"fourwide_exact_pooled": pooled_f1(
                     pooled_client["truth"]["choice2"]["realmatch_fourwide"]),
                 "fourwide_exact_board_median": median(
                     [board["arms"]["truth"]["f1_choice2"] for board in boards
                      if board["client"] == "realmatch_fourwide"]),
                 "fourwide_exact_auroc": measured["truth"]["choice2"]["auroc"]["realmatch_fourwide"],
                 "pooled_bar": BAR["climb_bar"]["pooled"][block],
                 "board_median_bar": BAR["climb_bar"]["board_median"],
                 "auroc_bar": BAR["prior"]["exp146_hard_fourwide_exact_auroc"][block],
                 "hard_pooled": pooled_f1(pooled_client["truth"]["adapted"]["realmatch_fourwide"]),
                 "hard_board_median": median([board["arms"]["truth"]["f1_adapted"] for board in boards
                                              if board["client"] == "realmatch_fourwide"]),
                 "soft_partition_only": pooled_f1(
                     pooled_client["truth"]["softclu"]["realmatch_fourwide"]),
                 "own_row_bound": BAR["prior"]["exp145_fourwide_own_row_bound"]}
        climb["clears"] = bool(climb["fourwide_exact_pooled"] >= climb["pooled_bar"]
                               and climb["fourwide_exact_board_median"] >= climb["board_median_bar"]
                               and climb["fourwide_exact_auroc"] is not None
                               and climb["fourwide_exact_auroc"] >= climb["auroc_bar"])

        hold = {"shipped_pooled": totals["own"]["choice2"],
                "shipped_pooled_bar": BAR["hold_bar"]["pooled"][block],
                "client_medians": {name: totals["own"]["choice2_client_median"][name]
                                   for name in ("realmatch_fourtris", "realmatch_blueprint")},
                "client_bars": {name: BAR["hold_bar"][name][block]
                                for name in ("realmatch_fourtris", "realmatch_blueprint")},
                "shipped_arm_still_clears": beats(totals["own"], BAR["own"], "choice2", "base",
                                                  BAR["margin"]),
                "shipped_pooled_loss": float(totals["own"]["truth"]-totals["own"]["choice2"])}
        hold["pooled_clears"] = bool(hold["shipped_pooled"] >= hold["shipped_pooled_bar"])
        hold["clients_clear"] = bool(all(hold["client_medians"][name] >= hold["client_bars"][name]
                                         for name in hold["client_medians"]))
        hold["cost_clears"] = bool(hold["shipped_arm_still_clears"]["clears"]
                                   and hold["shipped_pooled_loss"] <= BAR["margin"])
        hold["clears"] = bool(hold["pooled_clears"] and hold["clients_clear"] and hold["cost_clears"])

        commitments = {frame: {name: ("soft" if choice2[frame][name] is soft[frame][name] else "cluster")
                               for name in CLIENTS} for frame in RULED}
        selector = {"granted_pooled": totals["truth"]["choice2"],
                    "granted_bar": BAR["prior"]["exp149_choice_exact_pooled"][block]-BAR["margin"],
                    "commitments": commitments,
                    "incumbent_commitments": {frame: {name: ("soft" if choice[frame][name] is soft[frame][name]
                                                             else "adapted") for name in CLIENTS}
                                              for frame in RULED}}
        selector["commitments_unchanged"] = bool(
            all(commitments[frame]["realmatch_fourwide"] == "cluster"
                and commitments[frame][name] == "soft"
                for frame in RULED for name in ("realmatch_fourtris", "realmatch_blueprint")))
        selector["clears"] = bool(selector["granted_pooled"] >= selector["granted_bar"]
                                  and selector["commitments_unchanged"])

        per_seed[str(block)] = {"gates": gates, "totals": totals, "signal": measured,
                                "em": {frame: {name: {"iterations": softclu[frame][name]["iterations"],
                                                      "occupied_mass": softclu[frame][name]["occupied_mass"],
                                                      "soft_agreement":
                                                          agreement[frame][name]["soft_agreement"],
                                                      "shift": float(np.linalg.norm(
                                                          softclu[frame][name]["weight"]
                                                          - adapted[frame][name]["weight"]))}
                                                      for name in CLIENTS} for frame in RULED},
                                "claims": {"soft_lifts_fourwide": climb,
                                           "soft_holds_clients": hold,
                                           "soft_keeps_selector": selector},
                                "choices": {frame: {name: {"statistic": agreement[frame][name]["statistic"],
                                                           "score_agreement":
                                                               agreement[frame][name]["score_agreement"],
                                                           "cosine": agreement[frame][name]["cosine"],
                                                           "implied_occupied":
                                                               agreement[frame][name]["implied_occupied"],
                                                           "diagnosis": agreement[frame][name]["diagnosis"],
                                                           "arm": "soft"
                                                           if choice[frame][name] is soft[frame][name]
                                                           else "adapted"}
                                                    for name in CLIENTS} for frame in RULED},
                                "fit": {arm: {"steps": heads[arm]["steps"]} for arm in heads}}
        statistics = {frame: {name: (round(agreement[frame][name]["score_agreement"], 4),
                                     None if agreement[frame][name]["statistic"] is None
                                     else round(agreement[frame][name]["statistic"], 4))
                              for name in CLIENTS} for frame in RULED}
        print(f"  seed {block}: soft own {totals['own']['choice2']:.6f} "
              f"exact {totals['truth']['choice2']:.6f} | fourwide exact soft2 "
              f"{climb['fourwide_exact_pooled']:.6f} median {climb['fourwide_exact_board_median']:.6f} "
              f"auroc {climb['fourwide_exact_auroc']} | hard {climb['hard_pooled']:.6f} | "
              f"softclu only {climb['soft_partition_only']:.6f} | "
              f"soft agreement {{'fourwide': {agreement['truth']['realmatch_fourwide']['soft_agreement']:.6f}, "
              f"'others': {agreement['truth']['realmatch_fourtris']['soft_agreement']:.6f}/"
              f"{agreement['truth']['realmatch_blueprint']['soft_agreement']:.6f}}} | "
              f"separate {gates['probe_separates']}/{gates['soft_probe_separates']}", flush=True)
        if arguments.probe:
            print(json.dumps({"probe": "EXP-150",
                              "statistic": {frame: {name: agreement[frame][name]["statistic"]
                                                    for name in CLIENTS} for frame in RULED},
                              "score_agreement": {frame: {name: agreement[frame][name]["score_agreement"]
                                                           for name in CLIENTS} for frame in RULED},
                              "implied_occupied": {frame: {name: agreement[frame][name]["implied_occupied"]
                                                           for name in CLIENTS} for frame in RULED},
                              "diagnosis": {frame: {name: agreement[frame][name]["diagnosis"]
                                                    for name in CLIENTS} for frame in RULED},
                              "expected": BAR["selector"]["expected"],
                              "soft_agreement": {frame: {name: agreement[frame][name]["soft_agreement"]
                                                         for name in CLIENTS} for frame in RULED},
                              "em": {frame: {name: {"iterations": softclu[frame][name]["iterations"],
                                                    "occupied_mass": softclu[frame][name]["occupied_mass"]}
                                             for name in CLIENTS} for frame in RULED},
                              "separates": bool(gates["probe_separates"]),
                              "soft_separates": bool(gates["soft_probe_separates"])}, indent=1),
                  flush=True)
            return 0

    names = ("soft_lifts_fourwide", "soft_holds_clients", "soft_keeps_selector")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["choice_holds_clients"]["met"] and aggregation["choice_reorients_fourwide"]["met"]:
        attribution = "partition-lifts"
    elif aggregation["choice_reorients_fourwide"]["met"]:
        attribution = "partition-lifts-at-cost"
    elif aggregation["choice_holds_clients"]["met"]:
        attribution = "partition-is-not-the-limit"
    else:
        attribution = "partition-fails-both"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    report = {"experiment": "EXP-150", "git": git_state(),
              "question": ("can a label-free per-client choice on the contrast-normalised statistic - the source"
                           " map's AUROC against the clusters' implied classes - hold the specialised clients"
                           " and reorient `fourwide` at once, inside the `0.020` cost trade and toward the"
                           " `0.955133` bound"),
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
