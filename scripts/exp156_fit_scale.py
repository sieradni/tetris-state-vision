"""EXP-156: does six times the refit's fit population change the read? (PLAN step 1b)

The one lever the record still admits for a transfer gap is the fit population (DIRECTION addendum
eighty-two). The banked deployable read is the truth-target refit of the published `Linear(64, 1)`
occupancy head: `0.5400303927057506` pooled on the `120` held-out boards at `540` fit boards. This
card asks whether six times that population moves it, and it is written so that a flat curve is as
admissible an answer as a gain.

Nothing is added to the read. The same frozen checkpoint, the same cell view, the same penalised
Newton fit on a standardised design, the same un-standardising install and the same plain `logit > 0`
are used; the only variable is how many boards the head is fitted on. The `540`-board block is
EXP-142/143's own draw, so the baseline is reproduced rather than assumed, and the scale block is a
fresh draw that no prior card has read.

The ladder is nested: the three rungs take the first `180`/`540`/`1080` indices of one read pass per
client, so a rung is a prefix of the next and the ladder costs one pass, not three.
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
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid
from exp139_surface_distillation import Features, fit_logistic

COLUMNS = 10
ROWS = 20
BOARDS = 40           # held-out boards per client, the line's decision population
REPRO_BOARDS = 180    # EXP-142/143's fit draw, per training client
SCALE_BOARDS = 1080   # the largest rung, per training client
RUNGS = (180, 540, 1080)
REPRO_SEED = 600000
SCALE_SEED = 800000
DECISION_SEED = 700000
REPRO_STRIDE = 1000
SCALE_STRIDE = 2000
DECISION_STRIDE = 1000
BAR = {
    "frame": "own",
    "record_fit_boards": 540,
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "margin": 0.050,
    "baseline_pooled_f1": 0.4556379977009091,
    "pooled_min": 0.590030,
    "board_median_min": 0.666516,
    "client_median_min": {"realmatch_fourtris": 0.758277,
                          "realmatch_fourwide": 0.451248,
                          "realmatch_blueprint": 0.737293},
    "resolvable": {"unit": "case", "cases": 120, "sd": 0.179208, "mde": 0.046211,
                   "clustered_mde": 0.308496, "clients": 3,
                   "note": ("the paired per-board difference on prior record (EXP-142's own"
                            " per-board `f1_truth - f1_base`); clustered on the three clients the"
                            " same deltas resolve only `0.308496`, so the claim is written about the"
                            " pooled board figure and no client-level claim of this size is made")},
    "note": ("every bar is EXP-143 (a)'s published figure plus the card's declared `0.050`, which"
             " sits above the `0.046211` this population resolves on the board unit"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def cell_rows(features):
    """One row per cell, in the head's own cell order: `design()` for a stack of boards.

    `exp141_column_context.design` reshapes one board's `(rows, columns, dimension)` capture to
    `(rows*columns, dimension)`; a stack of boards reshapes the same way because the boards are
    contiguous in it, which is also the order EXP-142 concatenated them in.
    """
    return features.reshape(-1, features.shape[-1])


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values))


def read_fit_block(capture, read, seed_base, stride, boards):
    """One read pass per training client: features, visibility and truth for `boards` boards."""
    blocks = {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            continue
        features = np.empty((boards, ROWS, COLUMNS, capture.dimension), dtype=np.float32)
        visible = np.empty((boards, ROWS, COLUMNS), dtype=bool)
        truth = np.empty((boards, ROWS, COLUMNS), dtype=bool)
        for index in range(boards):
            seed = seed_base+client_index*stride+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            cells, captured = capture.read(read, drawn.image, None)
            features[index] = captured
            visible[index] = cells["visible"].numpy()
            truth[index] = truth_grid(drawn.state)
        blocks[client.name] = {"features": features, "visible": visible, "truth": truth}
        print(f"  fit block {seed_base} {client.name} {boards}/{boards}", flush=True)
    return blocks


def fit_head(blocks, limit):
    """The line's fit: standardised design over the visible cells, penalised Newton, no tuning."""
    fit_features = np.concatenate([cell_rows(block["features"][:limit]).astype(np.float64)
                                   [block["visible"][:limit].ravel()]
                                   for block in blocks.values()])
    targets = np.concatenate([block["truth"][:limit][block["visible"][:limit]]
                              for block in blocks.values()]).astype(np.float64)
    mean, deviation = fit_features.mean(0), fit_features.std(0)+1e-9
    cells = int(fit_features.shape[0])
    standardised = (fit_features-mean)/deviation
    del fit_features   # the largest rung's raw design; the fit is a function of the standardised one
    weight, bias, steps = fit_logistic(standardised, targets)
    return {"mean": mean, "deviation": deviation, "weight": weight, "bias": bias,
            "iterations": steps, "cells": cells,
            "fit_boards": int(limit*len(blocks)),
            "train_f1": float(f1(targets > 0.5, standardised @ weight+bias > 0))}


def predict(head, features, visible):
    flat = (cell_rows(features.astype(np.float64))-head["mean"])/head["deviation"]
    logits = (flat @ head["weight"]+head["bias"]).reshape(features.shape[0], COLUMNS)
    return (logits > 0) & visible


def score(heads, boards, read, capture):
    """One decision pass: the shipped head and every fitted head on the same read images."""
    base_pairs, rung_pairs, rows = [], {}, []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(boards):
            seed = DECISION_SEED+client_index*DECISION_STRIDE+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            base = (cells["logits"].numpy() > 0) & visible
            record = {"client": client.name, "seed": seed, "f1_base": float(f1(truth, base)), "f1": {}}
            base_pairs.append((truth[visible], base[visible]))
            for name, head in heads.items():
                predicted = predict(head, features, visible)
                rung_pairs.setdefault(name, []).append((truth[visible], predicted[visible]))
                record["f1"][name] = float(f1(truth, predicted))
            rows.append(record)
        print(f"  read {client.name} {boards}/{boards}", flush=True)
    return rows, pooled_f1(base_pairs), {name: pooled_f1(pairs) for name, pairs in rung_pairs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--repro-boards", type=int, default=REPRO_BOARDS)
    parser.add_argument("--scale-boards", type=int, default=SCALE_BOARDS)
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp156-fit-scale.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    rungs = sorted({rung for rung in RUNGS if rung <= arguments.scale_boards} | {arguments.scale_boards})

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)
    published = (model.occupancy.weight.detach().clone(), model.occupancy.bias.detach().clone())
    started = time.perf_counter()

    repro = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, arguments.repro_boards)
    scale = read_fit_block(capture, read, SCALE_SEED, SCALE_STRIDE, arguments.scale_boards)

    repro_name = f"repro_{arguments.repro_boards*len(repro)}"
    heads = {repro_name: fit_head(repro, arguments.repro_boards)}
    ladder = [f"fit_{rung*len(scale)}" for rung in rungs]
    for rung, name in zip(rungs, ladder):
        heads[name] = fit_head(scale, rung)
    for name, head in heads.items():
        print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
              f"train_f1 {head['train_f1']:.6f}", flush=True)

    rows, base_pooled, pooled = score(heads, arguments.boards, read, capture)
    capture.close()
    with torch.no_grad():
        model.occupancy.weight.copy_(published[0])
        model.occupancy.bias.copy_(published[1])

    clients = sorted({row["client"] for row in rows})
    totals = {"baseline": {"fit_boards": 0, "pooled_f1": base_pooled,
                           "board_median": median([row["f1_base"] for row in rows]),
                           "client_median": {client: median([row["f1_base"] for row in rows
                                                            if row["client"] == client])
                                             for client in clients}}}
    for name in ladder+[repro_name]:
        totals[name] = {"fit_boards": heads[name]["fit_boards"],
                        "pooled_f1": pooled[name],
                        "board_median": median([row["f1"][name] for row in rows]),
                        "client_median": {client: median([row["f1"][name] for row in rows
                                                          if row["client"] == client])
                                          for client in clients},
                        "train_f1": heads[name]["train_f1"],
                        "iterations": heads[name]["iterations"],
                        "cells": heads[name]["cells"]}

    largest = totals[ladder[-1]]
    gates = {
        "population_is_the_declared_block": bool(len(rows) == arguments.boards*len(clients)
                                                and len(clients) == 3),
        "baseline_reproduced": bool(abs(base_pooled-BAR["baseline_pooled_f1"]) <= 1e-12),
        "record_refit_reproduced": bool(abs(totals[repro_name]["pooled_f1"]
                                           - BAR["record_pooled_f1"]) <= 1e-6),
        "record_board_median_reproduced": bool(abs(totals[repro_name]["board_median"]
                                                  - BAR["record_board_median"]) <= 1e-6),
        "record_client_medians_reproduced": bool(all(
            abs(totals[repro_name]["client_median"][client]-value) <= 1e-6
            for client, value in BAR["record_client_median"].items())),
    }
    checks = {"pooled": largest["pooled_f1"], "pooled_min": BAR["pooled_min"],
              "pooled_clears": bool(largest["pooled_f1"] >= BAR["pooled_min"]),
              "board_median": largest["board_median"], "board_median_min": BAR["board_median_min"],
              "board_median_clears": bool(largest["board_median"] >= BAR["board_median_min"]),
              "client_median": largest["client_median"], "client_median_min": BAR["client_median_min"],
              "client_medians_clear": bool(all(largest["client_median"][client] >= value
                                              for client, value in BAR["client_median_min"].items()))}
    checks["met"] = bool(checks["pooled_clears"] and checks["board_median_clears"]
                         and checks["client_medians_clear"])
    curve = [totals[name]["pooled_f1"] for name in ladder]
    monotone = bool(all(curve[index] <= curve[index+1] for index in range(len(curve)-1)))
    deltas = [row["f1"][ladder[-1]]-row["f1"][repro_name] for row in rows]
    void = not all(gates.values())
    report = {"experiment": "EXP-156", "git": git_state(),
              "question": ("does six times the refit's fit population move the held-out read, or was"
                           " `540` boards already enough?"),
              "bar": BAR, "gates": gates, "void": bool(void),
              "verdict": "void" if void else "scale-up-scored",
              "rungs": {"repro_block": arguments.repro_boards,
                        "scale_block": arguments.scale_boards,
                        "rung_fit_boards": [totals[name]["fit_boards"] for name in ladder],
                        "rung_names": ladder},
              "totals": totals,
              "curve": {"pooled_f1": curve, "monotone": monotone,
                        "delta_vs_record": [value-BAR["record_pooled_f1"] for value in curve]},
              "claims": {
                  "scale_up_compounds": {
                      "claim": ("the largest rung clears EXP-143's `0.540030` by the card's `0.050`"
                                " on pooled F1, the board median and every client's median"),
                      "verdict": "void" if void else ("met" if checks["met"] else "refused"),
                      "checks": checks},
                  "ladder_is_monotone": {
                      "claim": "pooled F1 does not fall across the nested rungs",
                      "verdict": "met" if monotone else "refused", "curve": curve}},
              "resolution": {"observed_delta_sd": float(np.std(deltas, ddof=1)),
                             "observed_delta_mean": float(np.mean(deltas)),
                             "cases": len(deltas),
                             "note": ("the run's own paired per-board deltas between the largest rung"
                                      " and the reproduced record refit, reported as a diagnostic"
                                      " against the card's pre-registered `0.046211`")},
              "deployable": False, "boards": rows,
              "seconds": round(time.perf_counter()-started, 3)}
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
    print(json.dumps({"gates": gates, "void": report["void"],
                      "claims": {name: entry["verdict"] for name, entry in report["claims"].items()},
                      "curve": curve, "record": BAR["record_pooled_f1"],
                      "largest": {key: value for key, value in checks.items()
                                  if not isinstance(value, dict)},
                      "seconds": report["seconds"]}, indent=1))
    return 1 if void else 0


if __name__ == "__main__":
    raise SystemExit(main())
