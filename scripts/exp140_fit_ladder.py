"""EXP-140: is the refit's failure a representation bound or a fit-budget bound?

EXP-139 refitted the checkpoint's own `Linear(64, 1)` occupancy head on `180` boards of the three
training clients against EXP-138's surface projection, and read `0.403824` pooled on the held-out
clients - `0.100565` below the teacher it was fitted to imitate.  Its report separated two causes and
left them untested: the student imitates its teacher only weakly on the very boards it was fitted on
(`0.687196`), and the plain truth-target control reaches `0.716810` there and `0.295807` held out.  This
card changes exactly one thing - the number of fit boards - and asks which bound is real.

Two claims, decided separately and never merged:

1. **Scaling lifts imitation.** On a *constant* population (the first `60` boards per training client,
   the ladder's low rung, so only the fit changes) the student's agreement with its teacher must rise
   at every step of the ladder and by at least `0.020` from bottom to top, on every training client.
2. **Scaling does not rescue transfer.** On the `120` held-out boards the pooled F1 must stay at least
   `0.020` below the projection at *every* rung and below the shipped baseline at every rung, with the
   median board and every client's median likewise below the projection's, and the same at the exact
   frame.  A rising imitation curve with flat held-out F1 is claim 1 confirmed and claim 2 confirmed:
   the representation bound, stated affirmatively.

Everything else is EXP-139's instrument unchanged: the published head module is replaced by a refit of
itself (frozen-read refit, no `src/` change, no flag), the surface family enters only through the
teacher's targets, and inference is `logit > 0` with no surface rule, no threshold and no per-board
adjustment.  A bigger refit is not licence to add one.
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
from exp139_surface_distillation import Features, fit_logistic, install

RULED = ("own", "truth")
BOARDS = 40
LADDER = (60, 180, 420)          # boards per training client: 180, 540, 1,260 in total
CORPUS_CEILING = 1000            # indices per training client before the held-out seed block
LAMBDA, ITERATIONS, TOLERANCE = 1e-3, 25, 1e-9
BAR = {"frame": "own",
       "base_pooled_f1": 0.4556379977009091,
       "projection_pooled_f1": 0.5043896321070235,
       "base_pooled_f1_truth": 0.5224876680530032,
       "projection_pooled_f1_truth": 0.5562048133108844,
       "projection_board_median": 0.455229,
       "projection_client_median": {"realmatch_fourtris": 0.448916,
                                    "realmatch_fourwide": 0.404819,
                                    "realmatch_blueprint": 0.565256},
       "ladder": LADDER,
       "corpus_ceiling": CORPUS_CEILING,
       "imitation_step_min": 0.0,
       "imitation_rise_min": 0.020,
       "imitation_client_rise_min": 0.0,
       "transfer_slack": 0.020,
       "transfer_baseline": 0.4556379977009091,
       "note": ("claim 1 is decided on the constant low-rung population so more boards cannot change"
                " the yardstick; `0.020` is this programme's claim floor. Claim 2 repeats the floor as"
                " slack under the projection and adds an absolute ceiling below the shipped baseline,"
                " at the board median, at every client's median and at the exact frame")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp140-fit-ladder.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)
    published = (model.occupancy.weight.detach().clone(), model.occupancy.bias.detach().clone())

    def restore():
        with torch.no_grad():
            model.occupancy.weight.copy_(published[0])
            model.occupancy.bias.copy_(published[1])

    started = time.perf_counter()

    # ---- fit population: the deepest rung only, so every shallower rung is a prefix of it ----
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    fit_rows = {client.name: {"features": [], "teacher": [], "truth": []} for client in training}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            continue
        for index in range(LADDER[-1]):
            seed = 600000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            teacher = constrained(cells["logits"].numpy(), visible, visible)
            fit_rows[client.name]["features"].append(features[visible].astype(np.float64))
            fit_rows[client.name]["teacher"].append(teacher[visible].astype(np.float64))
            fit_rows[client.name]["truth"].append(truth[visible].astype(np.float64))
        print(f"  fit corpus {client.name} {LADDER[-1]}/{LADDER[-1]}", flush=True)
    capture.close()

    common = {name: {"features": np.concatenate(rows["features"][:LADDER[0]]),
                     "teacher": np.concatenate(rows["teacher"][:LADDER[0]]),
                     "truth": np.concatenate(rows["truth"][:LADDER[0]])}
              for name, rows in fit_rows.items()}

    def as_logits(weights, block):
        weight, bias, mean, deviation = weights
        return ((block-mean)/deviation) @ weight+bias

    rungs = []
    for budget in LADDER:
        features = np.concatenate([np.concatenate(rows["features"][:budget])
                                   for rows in fit_rows.values()])
        teacher = np.concatenate([np.concatenate(rows["teacher"][:budget])
                                  for rows in fit_rows.values()])
        truth = np.concatenate([np.concatenate(rows["truth"][:budget]) for rows in fit_rows.values()])
        mean, deviation = features.mean(0), features.std(0)+1e-9
        student = fit_logistic((features-mean)/deviation, teacher)
        control = fit_logistic((features-mean)/deviation, truth)
        student_weights = (student[0], student[1], mean, deviation)
        control_weights = (control[0], control[1], mean, deviation)
        per_client = {}
        for name, block in common.items():
            per_client[name] = {
                "imitation": float(f1(block["teacher"] > 0.5, as_logits(student_weights, block["features"]) > 0)),
                "control_vs_truth": float(f1(block["truth"] > 0.5, as_logits(control_weights, block["features"]) > 0)),
            }
        rungs.append({
            "boards": int(budget*len(fit_rows)), "cells": int(features.shape[0]),
            "boards_per_client": budget,
            "iterations": {"student": student[2], "control": control[2]},
            "imitation": float(np.mean([entry["imitation"] for entry in per_client.values()])),
            "control_imitation": float(np.mean([entry["control_vs_truth"]
                                                for entry in per_client.values()])),
            "imitation_per_client": per_client,
            "full_population_imitation": float(f1(teacher > 0.5,
                                                  as_logits(student_weights, features) > 0)),
            "student": student_weights, "control": control_weights,
        })
        print(f"  fit {budget}/client: imitation {rungs[-1]['imitation']:.6f} "
              f"control {rungs[-1]['control_imitation']:.6f}", flush=True)

    # ---- decision population: the same `120` held-out boards, published head first, then each rung ----
    boards = []
    pooled = {frame: {"base": [], "projection": [],
                      "student": {position: [] for position in range(len(rungs))},
                      "control": {position: [] for position in range(len(rungs))}}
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
            own_cells = occupancy_at_frame(read, drawn.image, None)
            granted = {"own": None,
                       "corrected": (None if own_cells["lattice"] is None
                                     else corrected(lattice_dict(own_cells["lattice"]))),
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed, "arms": {}}
            restore()
            for frame in RULED:
                cells = (own_cells if frame == "own"
                         else occupancy_at_frame(read, drawn.image, granted[frame]))
                visible = cells["visible"].numpy()
                logits = cells["logits"].numpy()
                base = (logits > 0) & visible
                projection = constrained(logits, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
            for position, rung in enumerate(rungs):
                for name, weights in (("student", rung["student"]), ("control", rung["control"])):
                    install(model, weights[0], weights[1], weights[2], weights[3])
                    for frame in RULED:
                        cells = (occupancy_at_frame(read, drawn.image, None) if frame == "own"
                                 else occupancy_at_frame(read, drawn.image, granted[frame]))
                        visible = cells["visible"].numpy()
                        predicted = (cells["logits"].numpy() > 0) & visible
                        record["arms"][frame][f"f1_{name}_{position}"] = float(f1(truth, predicted))
                        pooled[frame][name][position].append((truth[visible], predicted[visible]))
            restore()
            boards.append(record)
        print(f"  read {client.name} {arguments.boards}/{arguments.boards}", flush=True)

    totals = []
    for position, rung in enumerate(rungs):
        entry = {"boards": rung["boards"], "boards_per_client": rung["boards_per_client"],
                 "imitation": rung["imitation"], "control_imitation": rung["control_imitation"],
                 "imitation_per_client": rung["imitation_per_client"],
                 "full_population_imitation": rung["full_population_imitation"],
                 "iterations": rung["iterations"]}
        for frame in RULED:
            rows = [board["arms"][frame] for board in boards]
            entry[frame] = {
                "base": pooled_f1(pooled[frame]["base"]),
                "projection": pooled_f1(pooled[frame]["projection"]),
                "student": pooled_f1(pooled[frame]["student"][position]),
                "control": pooled_f1(pooled[frame]["control"][position]),
                "student_board_median": float(np.median([row[f"f1_student_{position}"] for row in rows])),
                "projection_board_median": float(np.median([row["f1_projection"] for row in rows])),
                "base_board_median": float(np.median([row["f1_base"] for row in rows])),
                "student_client_median": {
                    client.name: float(np.median([board["arms"][frame][f"f1_student_{position}"]
                                                  for board in boards if board["client"] == client.name]))
                    for client in REAL_MATCH_CLIENTS_V4 if client.held_out},
                "projection_client_median": {
                    client.name: float(np.median([board["arms"][frame]["f1_projection"]
                                                  for board in boards if board["client"] == client.name]))
                    for client in REAL_MATCH_CLIENTS_V4 if client.held_out},
            }
        totals.append(entry)

    first, last = totals[0], totals[-1]
    gates = {"base_reproduced": bool(abs(last["own"]["base"]-BAR["base_pooled_f1"]) <= 1e-12),
             "projection_reproduced": bool(abs(last["own"]["projection"]-BAR["projection_pooled_f1"]) <= 1e-12),
             "projection_truth_reproduced": bool(abs(last["truth"]["projection"]
                                                     - BAR["projection_pooled_f1_truth"]) <= 1e-12),
             "base_truth_reproduced": bool(abs(last["truth"]["base"]-BAR["base_pooled_f1_truth"]) <= 1e-12),
             "projection_median_reproduced": bool(abs(last["own"]["projection_board_median"]
                                                      - BAR["projection_board_median"]) <= 1e-6)}

    steps = [totals[position+1]["imitation"]-totals[position]["imitation"]
             for position in range(len(totals)-1)]
    client_rises = {name: last["imitation_per_client"][name]["imitation"]
                    - first["imitation_per_client"][name]["imitation"]
                    for name in first["imitation_per_client"]}
    imitation_checks = {
        "imitation_ladder": [entry["imitation"] for entry in totals],
        "steps": steps,
        "monotone": bool(all(step >= BAR["imitation_step_min"] for step in steps)),
        "total_rise": float(last["imitation"]-first["imitation"]),
        "rise_clears_floor": bool(last["imitation"]-first["imitation"] >= BAR["imitation_rise_min"]),
        "client_rises": client_rises,
        "client_rises_positive": bool(all(rise >= BAR["imitation_client_rise_min"]
                                          for rise in client_rises.values())),
    }
    transfer_checks = {
        "pooled_by_rung": [entry["own"]["student"] for entry in totals],
        "pooled_below_projection_by_slack": bool(all(entry["own"]["student"]
                                                     <= BAR["projection_pooled_f1"]-BAR["transfer_slack"]
                                                     for entry in totals)),
        "pooled_below_baseline": bool(all(entry["own"]["student"] < BAR["transfer_baseline"]
                                          for entry in totals)),
        "top_board_median_below_projection": bool(last["own"]["student_board_median"]
                                                  <= last["own"]["projection_board_median"]-BAR["transfer_slack"]),
        "top_client_medians_below_projection": bool(all(
            last["own"]["student_client_median"][name]
            <= last["own"]["projection_client_median"][name]-BAR["transfer_slack"]
            for name in last["own"]["student_client_median"])),
        "top_truth_frame_below_projection": bool(last["truth"]["student"]
                                                 <= BAR["projection_pooled_f1_truth"]-BAR["transfer_slack"]),
        "control_pooled_by_rung": [entry["own"]["control"] for entry in totals],
    }
    imitation_claim = bool(imitation_checks["monotone"] and imitation_checks["rise_clears_floor"]
                           and imitation_checks["client_rises_positive"])
    transfer_claim = bool(transfer_checks["pooled_below_projection_by_slack"]
                          and transfer_checks["pooled_below_baseline"]
                          and transfer_checks["top_board_median_below_projection"]
                          and transfer_checks["top_client_medians_below_projection"]
                          and transfer_checks["top_truth_frame_below_projection"])
    claims = {
        "imitation_scaling": {"claim": "scaling the fit population lifts imitation of the projection",
                              "verdict": "scales" if imitation_claim else "refused",
                              "checks": imitation_checks},
        "transfer": {"claim": "scaling the fit population does not rescue cross-client transfer",
                     "verdict": "not-rescued" if transfer_claim else "rescued",
                     "checks": transfer_checks},
        "reading": ("a rising imitation curve with flat held-out F1 is the representation bound stated "
                    "affirmatively; a flat curve with flat F1 is neither a budget nor a data story and "
                    "the bound is still the representation; a rising curve that lifts the held-out F1 "
                    "to the projection would refute claim 2 and is the one outcome that reopens the "
                    "distillation route"),
    }
    report = {"experiment": "EXP-140", "git": git_state(),
              "question": ("is EXP-139's refit failure a representation bound or a fit-budget bound?"),
              "bar": BAR, "gates": gates, "claims": claims, "rungs": totals,
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client_ladder": list(LADDER),
                             "corpus_ceiling_boards_per_client": CORPUS_CEILING,
                             "ladder_top_share_of_ceiling": float(LADDER[-1]/CORPUS_CEILING),
                             "held_out_boards": len(boards)},
              "scope": ("the ladder tops at the largest budget this card's declared wall cap prices; "
                        "the corpus supports 1,000 boards per training client and that ceiling is named "
                        "rather than saturated. Inference is the refit's `logit > 0` at every rung: no "
                        "surface rule and no threshold is added by a bigger fit."),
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
                      "rungs": [{"boards": rung["boards"], "imitation": rung["imitation"],
                                 "control_imitation": rung["control_imitation"],
                                 "own_student": rung["own"]["student"],
                                 "own_control": rung["own"]["control"],
                                 "own_projection": rung["own"]["projection"],
                                 "truth_student": rung["truth"]["student"]}
                                for rung in totals]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
