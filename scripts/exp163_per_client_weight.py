"""EXP-163: can a per-client weight be predicted from the training clients and applied blind?

EXP-162 closed the single-global-weight axis: from `w = 8` upward the pooled read and `fourwide` fall while
`fourtris` rises, `fourwide`'s paired mean changes sign above `w = 8`, and no rung holds all three clients. DIRECTION
addendum eighty-nine names the only object the rules leave: a weight **chosen per client**, and the only permitted
source of that choice is the three real-match **training** clients, because choosing it from the held-out boards would
be a per-client fit on the client it decides.

So this card measures two things and joins them. First, each training client's own optimum on the declared ladder
`w in {1, 8, 16, 32}`, read on `240` fresh boards per training client that no prior card has read. Second, a rule
fixed here and before the run: a held-out client takes the optimum of the training client nearest to it in the two
frame parameters that identify a client in this record - playfield cell pitch and capture size - both inference
observable, standardised over the six real-match clients. The held-out side of the ladder is already committed:
`docs/exp162-weight-ladder.json` carries every held-out board's F1 under all four heads, so the blind application is
read from those rows rather than re-read.

Nothing is fitted and nothing is added to the read: the four heads are rebuilt from EXP-162's own seeds and code, and
their `train_f1` and step counts are this card's admission gate. The held-out rows are another gate: their board
medians and client medians must reproduce EXP-162's recorded figures before any claim.

The card decides whether the per-client object exists as a *rule*. It reports the label-chosen best rung per client
as a bound, never as a claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from power_check import measure  # noqa: E402
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.holdout_v4 import split_groups  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from exp135_head_at_frame import f1  # noqa: E402
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import (REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE, cell_rows,  # noqa: E402
                              median, read_fit_block)
from exp157_corpus_kind import CORPUS_SEED, GROUPS, read_corpus_block  # noqa: E402
from exp159_weighted_union import CONTROL, git_state, head_from, union_design  # noqa: E402

LADDER = (1, 8, 16, 32)          # the four heads EXP-162 committed per-board rows for; `w = 1` is the control
DECISION_BOARDS = 480            # held-out boards per client in the committed rows
TRAIN_BOARDS = 240               # fresh boards per training client, the card's own measurement
TRAIN_SEED = 900000              # no prior card reads this draw
TRAIN_STRIDE = 1000
HOLD = 0.020                     # the non-inferiority margin, the programme's own floor
DESCRIPTOR = ("cell", "capture")  # the rule's observable descriptor: playfield pitch and capture size
EXP162_REPORT = ROOT / "docs/exp162-weight-ladder.json"
CLIENTS = ("realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide")
TRAIN_CLIENTS = ("realmatch_tetrio_singleplayer", "realmatch_tetrio_tetra_league",
                 "realmatch_tetrio_quickplay")
EXP162_POOLED = {"w8": 0.5787458776319734, "w16": 0.576232, "w32": 0.573490}
EXP162_CLIENT_MEDIAN = {
    "w8": {"realmatch_blueprint": 0.6896551724137931, "realmatch_fourtris": 0.6911335578002245,
           "realmatch_fourwide": 0.39999999999999997},
}
BAR = {
    "frame": "own",
    "replaces": ("EXP-162's single-global-weight ladder; that axis is closed as measured and this card reads the"
                 " per-client object the rules leave, on the same four heads and the same held-out rows"),
    "record_fit_boards": 540,
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "baseline_pooled_f1": 0.4556379977009091,
    "control_pooled_f1": 0.5676362609432364,
    "margin": HOLD,
    "hold": HOLD,
    "deciding_boards": DECISION_BOARDS,
    "train_boards": TRAIN_BOARDS,
    "train_seed": TRAIN_SEED,
    "train_stride": TRAIN_STRIDE,
    "ladder": list(LADDER),
    "descriptor": list(DESCRIPTOR),
    "selection_rule": ("each held-out client takes the optimum of the training client nearest in the standardised"
                       " (cell, capture) descriptor; ties in distance go to the smaller weight, and a training"
                       " client's optimum is the ladder weight with the highest board median, ties to the smaller"
                       " weight"),
    "exp162": {"pooled": EXP162_POOLED, "client_median": EXP162_CLIENT_MEDIAN},
    "resolvable": {
        "unit": "board",
        "held_out_cases": DECISION_BOARDS*3,
        "train_cases": TRAIN_BOARDS*3,
        "held_out_sd": {"realmatch_blueprint": 0.104154, "realmatch_fourtris": 0.106521,
                        "realmatch_fourwide": 0.308292},
        "held_out_mde": {"realmatch_blueprint": 0.013346, "realmatch_fourtris": 0.013649,
                         "realmatch_fourwide": 0.039503},
        "train_mde_at_240": 0.018860,
        "note": ("EXP-161 measured these held-out paired spreads on this same population; at `240` training boards"
                 " the same spread resolves `0.018860` (`mde = 2.80539 x sd / sqrt(n)`, `sd = 0.104154`), so a"
                 " training client's optimum is decided only when it beats the runner-up by more than that, and"
                 " the `0.020` margin sits just above it. The held-out `0.020` bar sits above the two same-kind"
                 " clients' `0.0133`/`0.0136` resolution and below `fourwide`'s `0.039503`, so `fourwide`'s"
                 " comparison is a direction and never an effect claim."),
    },
    "note": ("the held-out side is read from `docs/exp162-weight-ladder.json`'s per-board rows, which this run gates"
             " by reproducing that report's own board medians and client medians; the training side is measured on"
             " fresh boards and the four heads are gated by reproducing EXP-162's recorded fit summaries"),
}


def committed_rows():
    """EXP-162's per-board rows, re-read as this card's held-out side."""
    report = json.loads(EXP162_REPORT.read_text(encoding="utf-8"))
    return report, report["boards"]


def medians_of(rows, rung):
    clients = sorted({row["client"] for row in rows})
    return {"board_median": median([row["f1"][rung] for row in rows]),
            "client_median": {client: median([row["f1"][rung] for row in rows if row["client"] == client])
                              for client in clients}}


def descriptor_vector(client):
    return np.array([float(getattr(client, name)) for name in DESCRIPTOR])


def predict_weights(optima):
    """The declared rule: nearest training client in the standardised descriptor, and its optimum."""
    clients = [client for client in REAL_MATCH_CLIENTS_V4]
    design = np.array([descriptor_vector(client) for client in clients])
    mean, deviation = design.mean(0), design.std(0)+1e-9
    standardised = (design-mean)/deviation
    positions = {client.name: index for index, client in enumerate(clients)}
    train = {name: standardised[positions[name]] for name in TRAIN_CLIENTS}
    predicted, table = {}, {}
    for name in CLIENTS:
        point = standardised[positions[name]]
        distances = {train_name: float(np.sqrt(float(((point-vector)**2).sum())))
                     for train_name, vector in train.items()}
        nearest = min(distances, key=lambda train_name: (distances[train_name],
                                                         optima.get(train_name, LADDER[0])))
        predicted[name] = optima[nearest]
        table[name] = {"nearest": nearest, "distances": distances, "predicted_weight": optima[nearest],
                       "descriptor": {field: int(getattr(next(c for c in clients if c.name == name), field))
                                      for field in DESCRIPTOR}}
    return predicted, table, {"mean": mean.tolist(), "deviation": deviation.tolist(),
                              "standardised": {client.name: standardised[index].tolist()
                                               for index, client in enumerate(clients)}}


def train_table(heads, blocks):
    """Per training client and per head: the board median, and the paired mean against the `w = 1` control."""
    table = {}
    for client, block in blocks.items():
        per_head = {}
        for weight in LADDER:
            name = rung_name(weight)
            head = heads[name]
            predicted = predict_block(head, block["features"], block["visible"])
            values = [float(f1(block["truth"][index], predicted[index]))
                      for index in range(block["features"].shape[0])]
            per_head[name] = {"weight": weight, "board_median": median(values)}
            if weight == LADDER[0]:
                baseline = values
            else:
                per_head[name]["delta_vs_control"] = measure([value-base for value, base in zip(values, baseline)])
        best = max(LADDER, key=lambda weight: (per_head[rung_name(weight)]["board_median"], -weight))
        runner_up = max((weight for weight in LADDER if weight != best),
                        key=lambda weight: (per_head[rung_name(weight)]["board_median"], -weight))
        gap = per_head[rung_name(best)]["board_median"]-per_head[rung_name(runner_up)]["board_median"]
        table[client] = {"heads": per_head, "optimum": best, "runner_up": runner_up, "gap": gap,
                         "separable": bool(abs(gap) > BAR["resolvable"]["train_mde_at_240"]),
                         "boards": len(blocks[client]["truth"])}
    return table


def predict_block(head, features, visible):
    """`exp156.predict` applied to a stack of boards; the per-cell rule is identical and board-wise.

    `exp156.predict` reshapes its logits to one board's `(20, 10)`, so a stack of boards is read here in the same
    order it flattens them: every visible cell is standardised by the fit's own mean and deviation and read by
    `logit > 0`, exactly as the decision pass does one board at a time.
    """
    flat = (cell_rows(features.astype(np.float64))-head["mean"])/head["deviation"]
    rows, columns = features.shape[1], features.shape[2]
    logits = (flat @ head["weight"]+head["bias"]).reshape(features.shape[0], rows, columns)
    return (logits > 0) & visible


def rung_name(weight):
    return "control_w1" if weight == CONTROL else f"w{weight}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--repro-boards", type=int, default=REPRO_BOARDS)
    parser.add_argument("--train-boards", type=int, default=TRAIN_BOARDS)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp163-per-client-weight.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    committed, rows = committed_rows()
    gates = {
        "population_is_the_declared_block": bool(len(rows) == DECISION_BOARDS*3
                                                 and all(row["prefix"] == (row["index"] < 240) for row in rows)
                                                 and sorted({row["client"] for row in rows}) == sorted(CLIENTS)),
        "committed_ladder_is_the_declared_one": bool(tuple(committed["bar"]["rungs"]) == (16, 32)
                                                     and committed["experiment"] == "EXP-162"),
    }
    held_out = {}
    for weight in LADDER:
        name = rung_name(weight)
        held_out[name] = medians_of(rows, name)
        if name in committed["rungs"]:
            recorded = committed["rungs"][name]
            gates[f"{name}_medians_reproduce_from_rows"] = bool(
                abs(held_out[name]["board_median"]-recorded["board_median"]) <= 1e-9
                and all(abs(held_out[name]["client_median"][client]-value) <= 1e-9
                        for client, value in recorded["client_median"].items()))

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    capture = Features(read.model)
    heads = {}
    if not arguments.gate_only:
        same = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, arguments.repro_boards)
        groups = list(split_groups("training"))[:arguments.groups]
        corpus, case_names = read_corpus_block(capture, read, groups, arguments.seed)
        coverage = {}
        for name in case_names:
            coverage[name] = coverage.get(name, 0)+1
        design, target, mask, mean, deviation = union_design(same, corpus)
        del corpus
        cell_counts = {"total": int(design.shape[0]), "same_kind": int(mask.sum()),
                       "corpus": int((~mask).sum())}
        print(f"  design cells {cell_counts['total']} same-kind {cell_counts['same_kind']} "
              f"corpus {cell_counts['corpus']}", flush=True)
        for weight in LADDER:
            name = rung_name(weight)
            heads[name] = head_from(design, target, mask, weight, mean, deviation)
            heads[name]["weight_value"] = weight
            print(f"  fit {name}: weight {weight} cells {heads[name]['cells']} "
                  f"iterations {heads[name]['iterations']} train_f1 {heads[name]['train_f1']:.6f}", flush=True)
        del design, target, mask
        for name, head in heads.items():
            if name == "control_w1":
                # EXP-162 records the control's held-out totals but not its fit summary, so the control is gated on
                # the rows it banks (its `w = 1` per-board column) rather than on a recorded `train_f1`.
                continue
            gates[f"{name}_fit_reproduced"] = bool(
                abs(head["train_f1"]-committed["rungs"][name]["train_f1"]) <= 1e-9
                and head["iterations"] == committed["rungs"][name]["iterations"])
        gates["no_head_hit_the_step_cap"] = bool(all(head["iterations"] < 25 for head in heads.values()))

        blocks = read_fit_block(capture, read, TRAIN_SEED, TRAIN_STRIDE, arguments.train_boards)
        training = train_table(heads, blocks)
    else:
        coverage, cell_counts, training = {}, {}, {}
    capture.close()
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-163", "git": git_state(),
              "question": ("can a per-client weight be predicted from the three training clients' own optima and"
                           " applied blind to a held-out client, at a bar the population can decide?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "held_out": {"boards_per_client": DECISION_BOARDS, "boards": len(rows),
                           "medians": held_out, "source": "docs/exp162-weight-ladder.json"},
              "training": {"boards_per_client": arguments.train_boards, "seed": TRAIN_SEED,
                           "stride": TRAIN_STRIDE, "clients": training},
              "cells": cell_counts, "corpus_coverage": {"cases": sum(coverage.values()),
                                                        "configurations": len(coverage)},
              "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed", "claims": {},
                       "determination": None})
    else:
        optima = {client: entry["optimum"] for client, entry in training.items()}
        predicted, rule_table, descriptor = predict_weights(optima)
        uniform = bool(len(set(optima.values())) == 1)
        applied, checks = {}, {}
        for client in CLIENTS:
            weight = predicted[client]
            name = rung_name(weight)
            incumbent = held_out["w8"]["client_median"][client]
            value = held_out[name]["client_median"][client]
            best_weight = max(LADDER, key=lambda w: (held_out[rung_name(w)]["client_median"][client], -w))
            best_name = rung_name(best_weight)
            oracle = held_out[best_name]["client_median"][client]
            applied[client] = {"predicted_weight": weight, "predicted_rung": name, "median": value,
                               "incumbent_w8": incumbent, "delta_vs_w8": value-incumbent,
                               "clears_w8": bool(value >= incumbent-HOLD),
                               "label_chosen_weight": best_weight, "label_chosen_rung": best_name,
                               "label_chosen_median": oracle, "gap_to_label_chosen": oracle-value,
                               "finds_label_chosen": bool(value >= oracle-HOLD),
                               "direction_only": bool(client == "realmatch_fourwide")}
        checks["uniform_optima"] = uniform
        checks["holds_every_client"] = bool(all(entry["clears_w8"] for entry in applied.values()))
        checks["finds_every_label_chosen"] = bool(all(entry["finds_label_chosen"] for entry in applied.values()))
        checks["optima"] = optima
        checks["separated_optima"] = {client: training[client]["separable"] for client in training}
        if gate_failed:
            determination = {"kind": "void", "detail": "an admission gate failed"}
        elif uniform:
            determination = {"kind": "rule-uniform",
                             "detail": {"optimum": next(iter(optima.values())),
                                        "detail": ("every training client's optimum is the same rung, so the rule"
                                                   " cannot choose a per-client weight and the blind application is"
                                                   " the global rung EXP-161/162 already refused")}}
        elif checks["holds_every_client"] and checks["finds_every_label_chosen"]:
            determination = {"kind": "per-client-rule-holds", "detail": {"applied": applied}}
        elif checks["holds_every_client"]:
            determination = {"kind": "per-client-rule-partial", "detail": {"applied": applied}}
        else:
            determination = {"kind": "per-client-rule-misses", "detail": {"applied": applied}}
        report.update({
            "verdict": "void" if gate_failed else "per-client-weight-scored",
            "void": bool(gate_failed),
            "rule": {"descriptor": list(DESCRIPTOR), "selection_rule": BAR["selection_rule"],
                     "observation": descriptor, "per_client": rule_table, "predicted": predicted},
            "applied": applied,
            "claims": {
                "training_optima_are_not_uniform": {
                    "claim": "the three training clients do not all have the same ladder optimum",
                    "verdict": "void" if gate_failed else ("met" if not uniform else "refused"),
                    "optima": optima},
                "the_blind_rule_holds_every_held_out_client": {
                    "claim": ("every held-out client's board median at its predicted weight is within `0.020` of"
                              " its own at the incumbent `w = 8`"),
                    "verdict": "void" if gate_failed else ("met" if checks["holds_every_client"] else "refused"),
                    "per_client": {client: {"value": entry["median"], "incumbent": entry["incumbent_w8"],
                                            "floor": entry["incumbent_w8"]-HOLD, "clears": entry["clears_w8"]}
                                   for client, entry in applied.items()}},
                "the_blind_rule_finds_the_label_chosen_rung": {
                    "claim": ("every held-out client's board median at its predicted weight is within `0.020` of"
                              " the best declared rung's median for that client"),
                    "verdict": "void" if gate_failed else ("met" if checks["finds_every_label_chosen"] else "refused"),
                    "per_client": {client: {"value": entry["median"], "label_chosen": entry["label_chosen_rung"],
                                            "label_chosen_median": entry["label_chosen_median"],
                                            "floor": entry["label_chosen_median"]-HOLD,
                                            "clears": entry["finds_label_chosen"]}
                                   for client, entry in applied.items()}},
            },
            "resolution": {"held_out_mde": BAR["resolvable"]["held_out_mde"],
                           "train_mde_at_240": BAR["resolvable"]["train_mde_at_240"],
                           "note": BAR["resolvable"]["note"]},
            "determination": determination,
            "deployable": False})
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    summary = {"gates": gates, "verdict": report["verdict"],
               "claims": {name: entry["verdict"] for name, entry in report.get("claims", {}).items()},
               "determination": (report.get("determination") or {}).get("kind"),
               "seconds": report["seconds"]}
    if "training" in report and report["training"]["clients"]:
        summary["optima"] = {client: entry["optimum"] for client, entry in report["training"]["clients"].items()}
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
