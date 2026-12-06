"""EXP-142: is the truth-target refit a shipping candidate, or was `0.540030` a ladder artefact?

EXP-141's corrected run left one number standing: a cell-only refit of the published `Linear(64, 1)`
occupancy head, fitted on the three training clients against corpus truth and read on the `120` held-out
boards, scores `0.540030` pooled - `+0.084392` over the shipped `0.455638` and `+0.035640` over EXP-138's
projection `0.504390`. That arm has been a *control* in every card since EXP-139, so nothing in the record
has ever subjected it to a bar written before its measurement. This card does exactly that and changes
nothing else: same instrument as EXP-141's corrected run, same `540` fit boards, cell view only
(`x(r, c)` from the same frozen forward pass on that board's own pixels), standardised fit, weights
un-standardised on install, plain `logit > 0` at inference, no threshold, no per-board adjustment and no
column offset - the offset arm stays the negative result EXP-141 recorded.

Two claims, judged separately and never averaged:

1. **The refit beats the shipped head** by this programme's `0.020` claim floor on held-out pooled F1, at
   the board median and on every client's median.
2. **The refit beats the deterministic projection** `0.504390` by the same floor, at the same three
   statistics.

The projection can never ship and is a teacher here, never a win: beating it is a statement about the
learned read-out, not about the constraint. The structural refit runs in the same pass so target-loss and
head-imitation stay separated, and both frames are reported.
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
BUDGET = 180          # boards per training client: EXP-140's saturation rung, EXP-141's budget
ARMS = ("truth", "structural")
BAR = {"frame": "own",
       "margin": 0.020,
       "base_pooled_f1": 0.4556379977009091,
       "base_pooled_f1_truth": 0.5224876680530032,
       "projection_pooled_f1": 0.5043896321070235,
       "projection_pooled_f1_truth": 0.5562048133108844,
       "base_board_median": 0.39801980198019804,
       "projection_board_median": 0.455229,
       "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                              "realmatch_fourwide": 0.3496131042106321,
                              "realmatch_blueprint": 0.5030120481927711},
       "projection_client_median": {"realmatch_fourtris": 0.448916,
                                    "realmatch_fourwide": 0.404819,
                                    "realmatch_blueprint": 0.565256},
       "prior_truth_refit": 0.5400303927057506,
       "prior_structural_refit": 0.4861244019138756,
       "baseline_pooled_min": 0.475638,          # 0.455638 + 0.020
       "baseline_board_median_min": 0.418020,    # 0.398020 + 0.020
       "projection_pooled_min": 0.524390,        # 0.504390 + 0.020
       "projection_board_median_min": 0.475229,  # 0.455229 + 0.020
       "note": ("every threshold is prior record plus the programme's `0.020` claim floor, rounded to six"
                " decimals where the prior figure is; the two claims are decided separately, never"
                " averaged, and the exact frame is reported rather than barred because the claims are"
                " written about the held-out pooled F1 at the shipped frame")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp142-truth-refit.json")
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
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    blocks = {client.name: [] for client in training}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if client.held_out:
            continue
        for index in range(arguments.budget):
            seed = 600000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            teacher = constrained(cells["logits"].numpy(), visible, visible)
            blocks[client.name].append({"features": features.astype(np.float64), "visible": visible,
                                        "teacher": teacher, "truth": truth})
        print(f"  fit corpus {client.name} {arguments.budget}/{arguments.budget}", flush=True)

    fit_features = np.concatenate([design(block["features"])[block["visible"].ravel()]
                                   for name in blocks for block in blocks[name]])
    targets = {"truth": np.concatenate([block["truth"][block["visible"]] for name in blocks
                                        for block in blocks[name]]).astype(np.float64),
               "structural": np.concatenate([block["teacher"][block["visible"]] for name in blocks
                                             for block in blocks[name]]).astype(np.float64)}
    mean, deviation = fit_features.mean(0), fit_features.std(0)+1e-9
    standardised = (fit_features-mean)/deviation
    heads, fit_diagnostics = {}, {"cells": int(fit_features.shape[0]),
                                  "features": int(fit_features.shape[1])}
    for arm in ARMS:
        weight, bias, steps = fit_logistic(standardised, targets[arm])
        heads[arm] = (weight, bias)
        fit_diagnostics[arm] = {"iterations": steps,
                                "train_f1": float(f1(targets[arm] > 0.5, standardised @ weight+bias > 0))}
        print(f"  fit {arm}: {fit_diagnostics[arm]['train_f1']:.6f}", flush=True)

    boards = []
    pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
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
            granted = {"own": None,
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed, "arms": {}}
            for frame in RULED:
                cells, features = capture.read(read, drawn.image,
                                               None if frame == "own" else granted[frame])
                visible = cells["visible"].numpy()
                logit = cells["logits"].numpy()
                base = (logit > 0) & visible
                projection = constrained(logit, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                flat = ((design(features)-mean)/deviation)
                for arm in ARMS:
                    predicted = ((flat @ heads[arm][0]+heads[arm][1]).reshape(features.shape[0],
                                                                             features.shape[1]) > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
            boards.append(record)
        print(f"  read {client.name} {arguments.boards}/{arguments.boards}", flush=True)
    capture.close()
    restore()

    totals = {}
    for frame in RULED:
        rows = [board["arms"][frame] for board in boards]
        entry = {"base": pooled_f1(pooled[frame]["base"]),
                 "projection": pooled_f1(pooled[frame]["projection"])}
        entry["base_board_median"] = median([row["f1_base"] for row in rows])
        entry["projection_board_median"] = median([row["f1_projection"] for row in rows])
        entry["base_client_median"] = {client.name: median([board["arms"][frame]["f1_base"]
                                                            for board in boards
                                                            if board["client"] == client.name])
                                       for client in REAL_MATCH_CLIENTS_V4 if client.held_out}
        entry["projection_client_median"] = {
            client.name: median([board["arms"][frame]["f1_projection"] for board in boards
                                 if board["client"] == client.name])
            for client in REAL_MATCH_CLIENTS_V4 if client.held_out}
        for arm in ARMS:
            key = f"f1_{arm}"
            entry[arm] = pooled_f1(pooled[frame][arm])
            entry[f"{arm}_board_median"] = median([row[key] for row in rows])
            entry[f"{arm}_client_median"] = {
                client.name: median([board["arms"][frame][key] for board in boards
                                     if board["client"] == client.name])
                for client in REAL_MATCH_CLIENTS_V4 if client.held_out}
        totals[frame] = entry

    gates = {"base_reproduced": bool(abs(totals["own"]["base"]-BAR["base_pooled_f1"]) <= 1e-12),
             "projection_reproduced": bool(abs(totals["own"]["projection"]
                                               - BAR["projection_pooled_f1"]) <= 1e-12),
             "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                     - BAR["projection_pooled_f1_truth"]) <= 1e-12),
             "base_truth_reproduced": bool(abs(totals["truth"]["base"]
                                               - BAR["base_pooled_f1_truth"]) <= 1e-12),
             "truth_refit_reproduced": bool(abs(totals["own"]["truth"]-BAR["prior_truth_refit"]) <= 1e-6),
             "structural_refit_reproduced": bool(abs(totals["own"]["structural"]
                                                     - BAR["prior_structural_refit"]) <= 1e-6)}

    def claim(baseline_pooled, baseline_median, baseline_clients, pooled_min, median_min):
        checks = {"pooled": totals["own"]["truth"],
                  "pooled_clears": bool(totals["own"]["truth"] >= pooled_min),
                  "board_median": totals["own"]["truth_board_median"],
                  "board_median_clears": bool(totals["own"]["truth_board_median"] >= median_min),
                  "client_medians": totals["own"]["truth_client_median"],
                  "client_medians_clear": bool(all(
                      totals["own"]["truth_client_median"][name] >= baseline_clients[name]+BAR["margin"]
                      for name in baseline_clients)),
                  "baseline_pooled": baseline_pooled, "baseline_board_median": baseline_median}
        checks["met"] = bool(checks["pooled_clears"] and checks["board_median_clears"]
                             and checks["client_medians_clear"])
        return checks

    baseline = claim(BAR["base_pooled_f1"], BAR["base_board_median"], BAR["base_client_median"],
                     BAR["baseline_pooled_min"], BAR["baseline_board_median_min"])
    projection = claim(BAR["projection_pooled_f1"], BAR["projection_board_median"],
                       BAR["projection_client_median"], BAR["projection_pooled_min"],
                       BAR["projection_board_median_min"])
    claims = {"beats_baseline": {
        "claim": ("the truth-target refit clears the shipped baseline `0.455638` by `0.020` on held-out"
                  " pooled F1, at the board median and on every client's median"),
        "verdict": "met" if baseline["met"] else "refused", "checks": baseline},
        "beats_projection": {
        "claim": ("the same refit clears the deterministic projection's `0.504390` by `0.020` on the same"
                  " three statistics"),
        "verdict": "met" if projection["met"] else "refused", "checks": projection},
        "deployability": ("the arm is computable at inference from one board's own pixels: the frozen"
                          " trunk's per-cell features, one linear map, `logit > 0`. Its targets are the"
                          " corpus truth of the three training clients; nothing in it is derived from the"
                          " projection, the exact constraint or a per-board adjustment, and the"
                          " structural refit beside it keeps target-loss and imitation apart"),
        "reading": ("a met `beats_baseline` is the first deployable gain this line can claim; a refused"
                    " `beats_projection` leaves the projection a teacher and `0.862637` untouched, and a"
                    " refused `beats_baseline` means the corrected `0.540030` did not survive its own"
                    " bars and the control reading is withdrawn")}
    report = {"experiment": "EXP-142", "git": git_state(),
              "question": ("does the truth-target refit hold up as a shipping candidate, or was"
                           " `0.540030` an artefact of the ladder?"),
              "bar": BAR, "gates": gates, "claims": claims, "totals": totals, "fit": fit_diagnostics,
              "arm": {"cell_view": "x(r, c), the published head's 64-dim input at that cell, from one"
                                   " forward pass on that board's own pixels at its own frame",
                      "target": "the corpus truth of the three training clients",
                      "head": "the published Linear(64, 1) refitted by penalised Newton steps,"
                              " standardised design, weights un-standardised on install (V-365)",
                      "inference": "logit > 0, the shipped threshold, no per-board adjustment",
                      "changed_against_exp141": "the truth-target arm is claim-bearing instead of a"
                                                " control; the column offset is not run"},
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget, "held_out_boards": len(boards)},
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
    print(json.dumps({"gates": gates,
                      "claims": {name: {"verdict": entry["verdict"]} for name, entry in claims.items()
                                 if isinstance(entry, dict) and "verdict" in entry},
                      "own": {key: value for key, value in totals["own"].items()
                              if not isinstance(value, dict)},
                      "truth": {key: value for key, value in totals["truth"].items()
                                if not isinstance(value, dict)}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
