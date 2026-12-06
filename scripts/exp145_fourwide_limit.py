"""EXP-145: is `fourwide`'s exact-frame zero a feature limit or a fit limit?

EXP-144 fitted one linear map across both pixel placements and read `fourtris`/`blueprint` at `0.90`/`0.87`
at the granted lattice while `fourwide` sat at exactly `0.0` in all three draws. A zero is not yet an
explanation: it is consistent with the frozen trunk's `64` dimensions holding nothing linearly separable for
that client at that placement (**H1, feature limit**), and equally with the signal being present in the
features while the `540`-board cross-client fit fails to extract it (**H2, fit limit**). This card separates
the two by measurement, on the same frozen forward pass and the same instrument as EXP-142 through EXP-144.

Three measurements, none of which changes the shipped read-out:

1. **The signal the features carry** - the published head's logit AUROC and the class-conditional separation
   of the `64` dimensions, per client, at both placements. `fourtris`/`blueprint` at the granted placement
   are the positive control (EXP-136 recorded `0.936`/`0.941` there); the shipped placement is the anchor;
   `EXP-136` recorded `0.598` for `fourwide` at the granted placement, so the bar for "no usable signal" is
   chance plus the programme's `0.020` AUC floor.
2. **What a linear map can reach at all** - a leave-one-board-out logistic fit on each client's *own* rows at
   that placement, standardised with the seed's fit-corpus statistics. It uses held-out labels, so it is an
   **oracle bound and an instrument only**, never a claim about a shipping read-out.
3. **What a deployable fit can recover** - a margin-restricted truth fit of the same `540` boards: only the
   cells whose published-head `|logit|` at that placement is at or above the fit corpus's median (half the
   rows), fitted both on the shipped rows and on the union of placements. The mask is computed from pixels
   through the head, needs no label, and the map still ships as plain `logit > 0`.

The seed definition, aggregation rule and `0.020` floor are EXP-143's, unchanged: the seed varies the
fit-data draw only (`600000 + 20000*s + client_index*1000 + index`, `s` in `{0, 1, 2}`, `index < 180`), the
`120` held-out boards at `700000 + client_index*1000 + index` are identical in every seed, and a claim is met
only if **all three seeds** clear **every** component it names.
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
ARMS = ("truth", "mixed", "focused", "focused_single", "structural")
BAR = {"seeds": SEEDS,
       "margin": 0.020,
       "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the exact frame is a"
                    " granted-lattice diagnostic no deployment can compute, so every exact-frame number here"
                    " is a robustness measurement on one shipped map"),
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
                 "exp136_auroc": {"realmatch_fourtris": 0.936, "realmatch_fourwide": 0.598,
                                  "realmatch_blueprint": 0.941}},
       "client_bar": {"realmatch_fourwide": 0.061072+0.020},
       "auc": {"chance": 0.5, "floor": 0.020,
               "no_signal_below": 0.520},
       "note": ("every threshold is a committed prior figure plus the programme's `0.020` floor: the shipped"
                " head and projection from EXP-135/EXP-138, the refit and mixed figures from EXP-143/EXP-144,"
                " the AUROC controls from EXP-136, and the gate reproduces EXP-143's and EXP-144's per-seed"
                " numbers at `1e-6` so this probe runs on the same instrument")}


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
    """Rank (Mann-Whitney) AUROC; `None` when a population holds one class only."""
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
    """Class-mean distance in pooled standard deviations across the `64` dimensions."""
    positives = labels > 0.5
    if positives.sum() < 2 or (~positives).sum() < 2:
        return None
    positive, negative = features[positives], features[~positives]
    difference = positive.mean(0)-negative.mean(0)
    spread = 0.5*(positive.var(0).sum()+negative.var(0).sum())
    return float(np.linalg.norm(difference)/np.sqrt(max(spread, 1e-12)))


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
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp145-fourwide-limit.json")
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
    decision = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            decision.append((client, render_case_v4(world, client, seed ^ 0x5EED)))

    decision_rows = []
    for client, drawn in decision:
        truth = truth_grid(drawn.state)
        granted = granted_lattice(drawn.state)
        entry = {"client": client.name, "truth": truth, "frames": {}}
        for frame in RULED:
            cells, features = capture.read(read, drawn.image, None if frame == "own" else granted)
            entry["frames"][frame] = {"features": design(features),
                                      "visible": cells["visible"].numpy(),
                                      "logit": cells["logits"].numpy()}
            entry["frames"][frame]["truth"] = truth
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
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9
        keep_own = np.abs(logit_own) >= np.median(np.abs(logit_own))
        keep_exact = np.abs(logit_exact) >= np.median(np.abs(logit_exact))
        keep_union = np.concatenate([keep_own, keep_exact])

        heads = {}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, truth_own)
        heads["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                          "steps": steps}
        weight, bias, steps = fit_logistic((union-mixed_mean)/mixed_deviation,
                                           np.concatenate([truth_own, truth_exact]))
        heads["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                          "deviation": mixed_deviation, "steps": steps}
        weight, bias, steps = fit_logistic(((union-mixed_mean)/mixed_deviation)[keep_union],
                                           np.concatenate([truth_own, truth_exact])[keep_union])
        heads["focused"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                            "deviation": mixed_deviation, "steps": steps,
                            "rows": int(keep_union.sum())}
        weight, bias, steps = fit_logistic(((own_design-mean)/deviation)[keep_own], truth_own[keep_own])
        heads["focused_single"] = {"weight": weight, "bias": bias, "mean": mean,
                                   "deviation": deviation, "steps": steps,
                                   "rows": int(keep_own.sum())}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, structural)
        heads["structural"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                               "steps": steps}

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS} for frame in RULED}
        signal = {frame: {"head": [], "mixed": []} for frame in RULED}
        for row in decision_rows:
            client_name = row["client"]
            record = {"client": client_name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                visible, truth = data["visible"], data["truth"]
                logit = data["logit"]
                base = (logit > 0) & visible
                projection = constrained(logit, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection)),
                                         "auroc_base": auroc(logit[visible].ravel(), truth[visible].ravel())}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                signal[frame]["head"].append({"client": client_name,
                                              "auroc": record["arms"][frame]["auroc_base"],
                                              "separation": separation(data["features"][visible.ravel()],
                                                                       truth[visible].ravel())})
                mixed_scored = ((data["features"]-mixed_mean)/mixed_deviation) @ heads["mixed"]["weight"] \
                    + heads["mixed"]["bias"]
                mixed_logit = mixed_scored.reshape(truth.shape)
                signal[frame]["mixed"].append({"client": client_name,
                                               "auroc": auroc(mixed_logit[visible].ravel(),
                                                              truth[visible].ravel()),
                                               "separation": separation(
                                                   (data["features"][visible.ravel()]-mixed_mean)
                                                   / mixed_deviation, truth[visible].ravel())})
                for arm in ARMS:
                    head = heads[arm]
                    flat = data["features"]
                    scored = flat if head["mean"] is None else (flat-head["mean"])/head["deviation"]
                    predicted = ((scored @ head["weight"]+head["bias"]).reshape(truth.shape) > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
                    pooled_client[frame][arm][client_name].append((truth[visible], predicted[visible]))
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
            head_auroc, mixed_auroc = {}, {}
            for name in CLIENTS:
                head_scores, mixed_scores, labels = [], [], []
                for row in decision_rows:
                    if row["client"] != name:
                        continue
                    data = row["frames"][frame]
                    visible, truth = data["visible"], data["truth"]
                    head_scores.append(data["logit"][visible].ravel())
                    mixed_scored = (((data["features"]-mixed_mean)/mixed_deviation)
                                    @ heads["mixed"]["weight"]+heads["mixed"]["bias"]).reshape(
                        truth.shape)
                    mixed_scores.append(mixed_scored[visible].ravel())
                    labels.append(truth[visible].ravel())
                labels = np.concatenate(labels)
                head_auroc[name] = auroc(np.concatenate(head_scores), labels)
                mixed_auroc[name] = auroc(np.concatenate(mixed_scores), labels)
            measured[frame] = {
                source: {"auroc": (head_auroc if source == "head" else mixed_auroc),
                         "auroc_board_median": {
                             name: median([item["auroc"] for item in signal[frame][source]
                                           if item["client"] == name and item["auroc"] is not None])
                             for name in CLIENTS},
                         "auroc_boards": {name: len([item for item in signal[frame][source]
                                                     if item["client"] == name
                                                     and item["auroc"] is not None])
                                          for name in CLIENTS},
                         "separation": {
                             name: median([item["separation"] for item in signal[frame][source]
                                           if item["client"] == name and item["separation"] is not None])
                             for name in CLIENTS}}
                for source in ("head", "mixed")}

        oracle = {}
        for frame in RULED:
            oracle[frame] = {}
            for name in CLIENTS:
                chosen = [row for row in decision_rows if row["client"] == name]
                scores, pairs = [], []
                for index, row in enumerate(chosen):
                    data = row["frames"][frame]
                    fit_rows, fit_labels = [], []
                    for other_index, other in enumerate(chosen):
                        if other_index == index:
                            continue
                        other_data = other["frames"][frame]
                        fit_rows.append(((other_data["features"]-mean)/deviation)[
                            other_data["visible"].ravel()])
                        fit_labels.append(other_data["truth"][other_data["visible"]].ravel())
                    weight, bias, _ = fit_logistic(np.concatenate(fit_rows),
                                                    np.concatenate(fit_labels).astype(np.float64))
                    scored = ((data["features"]-mean)/deviation) @ weight+bias
                    predicted = (scored.reshape(data["truth"].shape) > 0) & data["visible"]
                    scores.append(float(f1(data["truth"], predicted)))
                    pairs.append((data["truth"][data["visible"]], predicted[data["visible"]]))
                oracle[frame][name] = {"board_median": median(scores), "boards": len(scores),
                                       "pooled": pooled_f1(pairs)}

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
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourwide"]
                        - BAR["prior"]["exp144_mixed_exact_fourdwide"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourtris"]
                        - BAR["prior"]["exp144_mixed_exact_fourtris"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_blueprint"]
                        - BAR["prior"]["exp144_mixed_exact_blueprint"][block]) <= 1e-6),
            "structural_arm_reproduces_exp143": bool(
                abs(totals["own"]["structural"]-BAR["prior"]["exp143_structural_own"][block]) <= 1e-6
                and abs(totals["truth"]["structural"]-BAR["prior"]["exp143_structural_truth"][block]) <= 1e-6),
        }

        fourwide_auroc = measured["truth"]["head"]["auroc"]["realmatch_fourwide"]
        feature_limit = {"fourwide_exact_head_auroc": fourwide_auroc,
                         "below_chance_plus_floor": bool(fourwide_auroc is not None
                                                         and fourwide_auroc
                                                         < BAR["auc"]["no_signal_below"]),
                         "recorded_prior": BAR["prior"]["exp136_auroc"]["realmatch_fourwide"]}
        feature_limit["clears"] = feature_limit["below_chance_plus_floor"]

        bound = oracle["truth"]["realmatch_fourwide"]
        fit_limit = {"fourwide_exact_oracle_pooled": bound["pooled"],
                     "fourwide_exact_oracle_board_median": bound["board_median"],
                     "bar": BAR["client_bar"]["realmatch_fourwide"],
                     "clears": bool(bound["pooled"] is not None
                                    and bound["pooled"] >= BAR["client_bar"]["realmatch_fourwide"]
                                    and bound["board_median"] >= BAR["client_bar"]["realmatch_fourwide"])}

        focused = {"fourwide_exact_pooled": pooled_f1(
                       pooled_client["truth"]["focused"]["realmatch_fourwide"]),
                   "fourwide_exact_board_median": median(
                       [row["arms"]["truth"]["f1_focused"] for row in boards
                        if row["client"] == "realmatch_fourwide"]),
                   "shipped_arm_still_clears": beats(totals["own"], BAR["own"], "focused", "base",
                                                     BAR["margin"]),
                   "shipped_pooled_loss": float(totals["own"]["truth"]-totals["own"]["focused"])}
        focused["clears"] = bool(
            focused["fourwide_exact_pooled"] is not None
            and focused["fourwide_exact_pooled"] >= BAR["margin"]
            and focused["fourwide_exact_board_median"] is not None
            and focused["fourwide_exact_board_median"] >= BAR["margin"]
            and focused["shipped_arm_still_clears"]["clears"]
            and focused["shipped_pooled_loss"] <= BAR["margin"])

        per_seed[str(block)] = {"gates": gates, "totals": totals, "signal": measured, "oracle": oracle,
                                "claims": {"feature_limit_h1": feature_limit,
                                           "fit_limit_h2": fit_limit,
                                           "margin_restricted_fit_recovers": focused},
                                "fit": {arm: {"steps": heads[arm]["steps"],
                                              "rows": heads[arm].get("rows")} for arm in ARMS}}
        print(f"  seed {block}: truth {totals['own']['truth']:.6f}/{totals['truth']['truth']:.6f} "
              f"mixed {totals['own']['mixed']:.6f}/{totals['truth']['mixed']:.6f} | fourwide exact "
              f"auroc {feature_limit['fourwide_exact_head_auroc']:.4f} oracle {bound['pooled']:.6f} "
              f"focused {focused['fourwide_exact_pooled']:.6f}", flush=True)

    names = ("feature_limit_h1", "fit_limit_h2", "margin_restricted_fit_recovers")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["feature_limit_h1"]["met"]:
        attribution = "feature-limit"
    elif aggregation["fit_limit_h2"]["met"]:
        attribution = "fit-limit"
    else:
        attribution = "neither-refused"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    report = {"experiment": "EXP-145", "git": git_state(),
              "question": ("is `fourwide`'s exact-frame zero a feature limit of the frozen trunk's 64"
                           " dimensions or a fit limit of the 540-board cross-client fit?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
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
