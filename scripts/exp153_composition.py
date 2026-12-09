"""EXP-153: do the two label-free terms the record holds compose?

EXP-152 closed the third labels-free criterion. Entropy minimisation of EXP-146's cluster discriminant is
stationary on `fourwide` at the granted placement (`0.034873` -> `0.034873`, `steps_used: 0`) and rotates the
shipping-frame direction by `0.10` degrees, so three independent unsupervised criteria now fail on the same
cells and the labels-free route recovers the orientation and nothing more.

The other label-free term is deterministic: EXP-138's contiguous-column constraint, worth `+0.048752` pooled at
the shipping frame on the shipped head's logits (`0.455638` -> `0.504390`). This card asks one question - do the
two terms carry independent information, or is the constraint the same signal the cluster map already carries?

The arm is fixed before the run: the constraint EXP-138 measured (`exp138_refusal_rule.constrained`, the
per-column maximum-agreement breakpoint, tie to the lowest cut) applied to the decision of the selector EXP-147
recorded and EXP-149 adopted (`0.526658`/`0.523095`/`0.531066` pooled at the shipping frame), on the same
`120` held-out boards, the same three paired fit draws and the same plain `> 0` crossing every arm in this line
uses. It ships nothing: no head, threshold, selector or cell view changes, and the report records
`deployable: false`.

The closure rule is in the card and in `BAR["closure_rule"]` before any number is read: the terms are
`independent-signals` only if the composed arm clears the selector's own level by the `0.020` floor in every
seed and holds both specialised clients inside the `0.020` trade; every other non-void outcome is
`same-information`, which closes the labels-free line.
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
from exp138_refusal_rule import constrained, is_monotone, json_ready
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
MAPS = ("truth", "mixed", "adapted", "soft")
ARMS = MAPS+("composed_hard", "composed_soft")
MARGIN = 0.020
HEAD_INCREMENT = 0.5043896321070235-0.4556379977009091

BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "shipping_frame": ("`own` - the checkpoint's own placement, `lattice=None` - is the shipping frame and the only"
                       " frame a deployment has, so both claims are scored there; `truth`, the granted placement,"
                       " is a diagnostic no deployment can compute and its figures are recorded, not claimed"),
    "question": ("whether EXP-138's deterministic contiguous-column constraint, applied to the selector's own"
                 " label-free map, lifts that map's shipping-frame read by the `0.020` floor without spending a"
                 " specialised client - or whether the two label-free terms carry the same information"),
    "closure_rule": {
        "independent_signals": ("the composed selector arm's pooled shipping-frame figure is at least the"
                                " selector's own pooled figure plus `0.020` in every seed (`0.546658` /"
                                " `0.543095` / `0.551066`) and the client hold below is met"),
        "independent_at_a_client_cost": ("that level is met and the client hold is refused, which spends a"
                                         " specialised client for the constraint"),
        "same_information": ("the composed arm misses the selector plus `0.020` in any seed - the constraint adds"
                             " less than the floor to a map that already carries orientation, so the two"
                             " label-free terms are the same information counted twice and this line closes"),
        "void": "a gate does not reproduce; the run is void and no closure is recorded",
        "no_upgrade": ("no outcome here beats the standing `0.540030` deployable read as a read: the arm needs a"
                       " deterministic contiguous-column rule at inference, which AGENTS rule 3 keeps out of the"
                       " shipping path, so a composed figure is a diagnostic whatever its level, no read is"
                       " refitted and no bar moves"),
    },
    "head_increment": HEAD_INCREMENT,
    "claims": {
        "composes": {
            "pooled_bar": {"0": 0.5266583229036296+MARGIN, "1": 0.5230951775574201+MARGIN,
                           "2": 0.5310658359993264+MARGIN},
        },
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
        "exp147_soft_own": {0: 0.5266583229036296, 1: 0.5230951775574201, 2: 0.5310658359993264},
        "exp138_projection_own": 0.5043896321070235,
        "exp138_head_own": 0.4556379977009091,
    },
    "no_deployable_read": ("this card ships nothing. Every arm is a diagnostic comparison on the standing held-out"
                           " population; the checkpoint's head, the standardisation, the V-365 un-standardisation,"
                           " the plain `> 0` crossing and every selector are untouched, so no accuracy, product or"
                           " release claim moves"),
    "note": ("the selector's, the two-means map's and the projection's figures are priors read from the reports"
             " that recorded them; every arm a claim compares against is a gate at the tolerance the recording"
             " card used"),
}

ATTRIBUTIONS = ("independent-signals", "independent-at-a-client-cost", "same-information", "void")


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


def read_logits(features, head, truth):
    scored = (features-head["mean"])/head["deviation"]
    return (scored @ head["weight"]+head["bias"]).reshape(truth.shape)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp153-composition.json")
    parser.add_argument("--resume", type=Path, default=ROOT / "runs/exp153-composition-seeds.json",
                        help="V-379: completed seeds are kept here, so a host-guard stop costs one seed, not the run")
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
    print(f"decision rows ready ({len(decision_rows)} boards, both frames) at "
          f"{time.perf_counter()-started:.1f} s", flush=True)

    resume = {}
    if arguments.resume.is_file() and not arguments.probe:
        try:
            resume = json.loads(arguments.resume.read_text(encoding="utf-8"))
        except ValueError:
            raise SystemExit(f"{arguments.resume} is not JSON; refusing to resume from it")
        declared = resume.get("population") or {}
        if (declared.get("held_out_boards_per_client"), declared.get("fit_boards_per_client")) \
                != (arguments.boards, arguments.budget):
            raise SystemExit("the resume file was written for a different population; refusing to mix it")
        print(f"resuming from {arguments.resume}: seeds {sorted((resume.get('seeds') or {}).keys())}",
              flush=True)

    blocks = SEEDS[:1] if arguments.probe else SEEDS
    per_seed = {}
    computed, resumed = [], []
    for block in blocks:
        kept = (resume.get("seeds") or {}).get(str(block))
        if kept is not None and not arguments.probe:
            per_seed[str(block)] = kept
            resumed.append(block)
            print(f"  seed {block} resumed from {arguments.resume}: composed "
                  f"{kept['totals']['own']['composed_soft']:.6f}", flush=True)
            continue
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
        constraint = {frame: {} for frame in RULED}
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
                arm_maps[frame][name] = {"truth": heads["truth"], "mixed": heads["mixed"],
                                         "adapted": cluster, "soft": soft}
                constraint[frame][name] = {"severed": int((cluster["weight"] != 0).sum()),
                                           "cells": int(features.shape[0])}
                print(f"  seed {block} {frame} {name}: cluster map from {features.shape[0]} own cells",
                      flush=True)

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        composed_contiguous = True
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
                for arm in MAPS:
                    head = arm_maps[frame][name][arm]
                    logits = read_logits(data["features"], head, truth)
                    predicted = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], predicted[visible]))
                for arm, key in (("adapted", "composed_hard"), ("soft", "composed_soft")):
                    logits = read_logits(data["features"], arm_maps[frame][name][arm], truth)
                    composed = constrained(logits, visible, visible) & visible
                    # V-380: `holes()` counts an occupied cell with an empty one below it, the bottom-anchored
                    # reading of EXP-138's truth grids. The constraint's own surface is rows `< cut`, so
                    # `holes(surface)` is the surface's lower boundary, never zero, and gating on it voided
                    # every seed (r9). The claim is per-column contiguity, which `is_monotone` tests without
                    # an orientation - the same predicate EXP-138 records for its truth grids.
                    composed_contiguous = composed_contiguous and is_monotone(composed)
                    record["arms"][frame][f"f1_{key}"] = float(f1(truth, composed))
                    pooled[frame][key].append((truth[visible], composed[visible]))
                    pooled_client[frame][key][name].append((truth[visible], composed[visible]))
            boards.append(record)

        totals = {}
        for frame in RULED:
            summary = [record["arms"][frame] for record in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "projection": pooled_f1(pooled[frame]["projection"]),
                     "base_board_median": median([row["f1_base"] for row in summary]),
                     "projection_board_median": median([row["f1_projection"] for row in summary])}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in summary])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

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
                abs(totals["own"]["adapted"]-BAR["prior"]["exp146_hard_own"][block]) <= 1e-6),
            "soft_rule_reproduces_exp147": bool(
                abs(totals["own"]["soft"]-BAR["prior"]["exp147_soft_own"][block]) <= 1e-6),
            "composed_is_contiguous": bool(composed_contiguous),
            "selector_adopts_the_soft_map": bool(
                abs(totals["own"]["soft"]-BAR["prior"]["exp147_soft_own"][block]) <= 1e-6),
        }

        own = totals["own"]
        composed = {
            "composes": {
                "pooled": own["composed_soft"],
                "pooled_bar": BAR["claims"]["composes"]["pooled_bar"][str(block)],
                "clears": bool(own["composed_soft"]
                               >= BAR["claims"]["composes"]["pooled_bar"][str(block)]),
                "increment_over_selector": own["composed_soft"]-own["soft"],
                "increment_over_hard": own["composed_hard"]-own["adapted"],
                "head_increment": own["projection"]-own["base"],
            },
            "holds_clients": {
                "fourtris_board_median": own["composed_soft_client_median"]["realmatch_fourtris"],
                "fourtris_bar": BAR["claims"]["holds_clients"]["fourtris_median_bar"][str(block)],
                "blueprint_board_median": own["composed_soft_client_median"]["realmatch_blueprint"],
                "blueprint_bar": BAR["claims"]["holds_clients"]["blueprint_median_bar"][str(block)],
                "fourwide_board_median": own["composed_soft_client_median"][QUESTION_CLIENT],
                "fourwide_bar": BAR["claims"]["holds_clients"]["fourwide_median_bar"],
                "pooled": own["composed_soft"],
                "pooled_bar": BAR["claims"]["holds_clients"]["pooled_bar"],
                "board_median": own["composed_soft_board_median"],
                "board_median_bar": BAR["claims"]["holds_clients"]["board_median_bar"],
                "truth_loss": own["truth"]-own["composed_soft"],
                "truth_loss_bar": BAR["claims"]["holds_clients"]["truth_loss_bar"],
                "clears": None,
            },
            "diagnostics": {
                "composed_hard_pooled": own["composed_hard"],
                "composed_hard_board_median": own["composed_hard_board_median"],
                "composed_hard_client_median": own["composed_hard_client_median"],
                "hard_pooled": own["adapted"],
                "selector_pooled": own["soft"],
                "ceiling_selector_bar": BAR["claims"]["composes"]["pooled_bar"][str(block)]-MARGIN,
            },
        }
        composed["holds_clients"]["clears"] = bool(
            composed["holds_clients"]["fourtris_board_median"] >= composed["holds_clients"]["fourtris_bar"]
            and composed["holds_clients"]["blueprint_board_median"] >= composed["holds_clients"]["blueprint_bar"]
            and composed["holds_clients"]["fourwide_board_median"] >= composed["holds_clients"]["fourwide_bar"]
            and composed["holds_clients"]["pooled"] >= composed["holds_clients"]["pooled_bar"]
            and composed["holds_clients"]["board_median"] >= composed["holds_clients"]["board_median_bar"]
            and composed["holds_clients"]["truth_loss"] <= composed["holds_clients"]["truth_loss_bar"])

        per_seed[str(block)] = {"gates": gates, "totals": totals, "claims": composed,
                                "constraint": constraint}
        computed.append(block)
        print(f"  seed {block}: composed {own['composed_soft']:.6f} (selector {own['soft']:.6f}, "
              f"+{own['composed_soft']-own['soft']:.6f}), soft-bar "
              f"{composed['composes']['pooled_bar']:.6f}, fourwide median "
              f"{composed['holds_clients']['fourwide_board_median']:.6f}", flush=True)
        if not arguments.probe:
            partial = {"experiment": "EXP-153",
                       "population": {"held_out_boards_per_client": arguments.boards,
                                      "fit_boards_per_client": arguments.budget, "seeds": list(SEEDS)},
                       "seeds": {key: value for key, value in per_seed.items()}}
            temporary = arguments.resume.with_suffix(".tmp")
            temporary.write_text(json.dumps(partial, default=json_ready)+"\n", encoding="utf-8", newline="\n")
            temporary.replace(arguments.resume)
        if arguments.probe:
            print(json.dumps({"probe": "EXP-153", "gates": gates,
                              "claims": {name: value["clears"] for name, value in composed.items()
                                         if isinstance(value, dict) and "clears" in value},
                              "composed": {name: composed[name] for name in ("composes", "diagnostics")}},
                             indent=1, default=json_ready), flush=True)
            print(f"probe seconds {time.perf_counter()-started:.1f}", flush=True)
            return 0

    missing = [str(block) for block in SEEDS if str(block) not in per_seed]
    if missing:
        print(f"seeds {missing} are not computed yet; {arguments.resume} keeps the completed ones and a "
              "re-issue continues from there (V-379)", flush=True)
        return 3

    names = ("composes", "holds_clients")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}

    if void:
        attribution = "void"
    elif aggregation["composes"]["met"] and aggregation["holds_clients"]["met"]:
        attribution = "independent-signals"
    elif aggregation["composes"]["met"]:
        attribution = "independent-at-a-client-cost"
    else:
        attribution = "same-information"

    closure = {
        "rule": BAR["closure_rule"],
        "verdict": attribution,
        "no_upgrade": BAR["closure_rule"]["no_upgrade"],
        "selector_pooled": {str(block): per_seed[str(block)]["totals"]["own"]["soft"] for block in SEEDS},
        "composed_pooled": {str(block): per_seed[str(block)]["totals"]["own"]["composed_soft"]
                            for block in SEEDS},
        "bar": {str(block): BAR["claims"]["composes"]["pooled_bar"][str(block)] for block in SEEDS},
        "increment": {str(block): per_seed[str(block)]["claims"]["composes"]["increment_over_selector"]
                      for block in SEEDS},
        "head_increment": {str(block): per_seed[str(block)]["claims"]["composes"]["head_increment"]
                            for block in SEEDS},
    }

    spread = {}
    for key, frame, arm in (("composed_shipped", "own", "composed_soft"),
                            ("composed_hard_shipped", "own", "composed_hard"),
                            ("selector_shipped", "own", "soft")):
        values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
        spread[key] = {"values": values, "spread": float(max(values)-min(values))}

    report = {"experiment": "EXP-153", "git": git_state(), "question": BAR["question"],
              "shipping_frame": BAR["shipping_frame"], "bar": BAR, "deployable": False,
              "void": bool(void), "verdicts": verdicts, "attribution": attribution,
              "closure": closure, "aggregation": aggregation, "spread": spread, "seeds": per_seed,
              "resume": {"path": str(arguments.resume.relative_to(ROOT)) if arguments.resume.is_relative_to(ROOT)
                         else str(arguments.resume),
                         "seeds_computed": computed, "seeds_resumed": resumed},
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards_per_client": arguments.boards,
                             "fit_boards_per_client": arguments.budget, "seeds": list(SEEDS),
                             "frames": list(RULED), "constraint": "per-column maximum-agreement breakpoint",
                             "decision": "score > 0"}}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        print(f"{path} exists; pass --overwrite-existing to re-issue", flush=True)
        return 1
    path.write_text(json.dumps(report, indent=1, default=json_ready)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts}, indent=1), flush=True)
    print(f"EXP-153 wrote {path} in {report['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
