"""EXP-137: is the interior-structure signal a refusal head for the occupancy read?

EXP-136 answered the frame question and left one object named in the log: the read still has no
refusal signal ("unknown is not empty"), the shipped margin anti-ranks its own errors (median per-board
AUROC `0.142212`), and the interior spread it measured is the first candidate that is not inverted.
This card asks whether that spread is a usable *uncertainty* signal or whether it fails as well.

Three arms at the frozen checkpoint on EXP-135's `120` held-out boards:

* ``own``       - the frame the read ships (its own predicted frame) - the frame the bar binds on;
* ``corrected`` - EXP-131B's correction, as EXP-135 measured it;
* ``truth``     - the renderer's exact frame, the frame EXP-136 explained.

Per board and arm the card records EXP-135's per-board F1 (which it must reproduce at `0.0`), the
board's AUROC of ``-spread`` for the read's own per-cell error, the same for the shipped margin
``-|logit|``, and the F1 at `90%` coverage when the most uncertain cells are dropped.  The signal is a
deterministic statistic: this card measures whether the *information* exists.  A shipped refusal rule
consuming it must be a learned head, never a threshold on the statistic (AGENTS, rule 3).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, occupancy_at_frame
from tetris_vision.state import Lattice
from exp135_head_at_frame import (ARCHETYPE_ORDER, corrected, f1, lattice_dict,
                                  threshold_study, truth_grid)
from exp136_fourwide_mechanism import auroc, interior_std

ARMS = ("own", "corrected", "truth")
BOARDS = 40
COVERAGE = 0.9
BAR = {"frame": "own",
       "pooled_auroc_spread_min": 0.520,
       "board_median_auroc_spread_min": 0.520,
       "margin_advantage_min": 0.020,
       "note": ("the shipped frame is the frame a refusal rule would ship on; `0.520` is this "
                "programme's `0.020` AUC claim floor over chance, and the margin advantage is the "
                "same floor - a refusal head needs a signal the incumbent does not already have")}


def coverage_f1(truth, predicted, certainty, coverage=COVERAGE):
    """F1 over the most certain `coverage` share of the visible cells."""
    flat_truth, flat_predicted = truth.ravel(), predicted.ravel()
    keep = np.argsort(-certainty.ravel(), kind="mergesort")[:max(1, int(round(coverage*certainty.size)))]
    return f1(flat_truth[keep], flat_predicted[keep])


def previous_boards():
    path = ROOT / "docs/exp135-head-at-frame.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(board["client"], board["seed"]): {arm: board[arm]["board_f1"] for arm in ARMS}
            for board in report.get("boards_detail", []) if board.get("held_out")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def summarise(boards, pooled):
    clients = {}
    for client in REAL_MATCH_CLIENTS_V4:
        if not client.held_out:
            continue
        rows = [board for board in boards if board["client"] == client.name]
        clients[client.name] = {}
        for arm in ARMS:
            entry = [row["arms"][arm] for row in rows]
            clients[client.name][arm] = {
                "boards": len(entry),
                "f1_at_zero_mean": float(np.mean([row["f1_at_zero"] for row in entry])),
                "f1_at_zero_median": float(np.median([row["f1_at_zero"] for row in entry])),
                "auroc_spread_median": float(np.median([row["auroc_spread"] for row in entry
                                                        if row["auroc_spread"] is not None])),
                "auroc_margin_median": float(np.median([row["auroc_margin"] for row in entry
                                                        if row["auroc_margin"] is not None])),
                "f1_at_coverage_spread": float(np.mean([row["f1_at_coverage_spread"] for row in entry])),
                "f1_at_coverage_margin": float(np.mean([row["f1_at_coverage_margin"] for row in entry])),
            }
    totals = {}
    for arm in ARMS:
        mask = np.concatenate(pooled[arm]["error"]).astype(bool)
        spread = np.concatenate(pooled[arm]["spread"])
        margin = np.concatenate(pooled[arm]["margin"])

        def ranks(values):
            order = np.argsort(values, kind="mergesort")
            ranks = np.empty(values.size, dtype=np.float64)
            ranks[order] = np.arange(1, values.size+1)
            return ranks/values.size

        # Declared diagnostic, not part of the bar: a no-fit rank average of the two signals, so the
        # card can say whether the structure signal adds anything at all to the margin already in the
        # read.  Nothing is fitted and nothing is chosen here.
        combined = ranks(margin)+ranks(spread)
        totals[arm] = {"pooled_auroc_combined_ranks": auroc(-combined, mask),
            "cells": int(mask.size),
            "errors": int(mask.sum()),
            "pooled_auroc_spread": auroc(-spread, mask),
            "pooled_auroc_margin": auroc(-margin, mask),
            "pooled_f1_at_zero": f1(np.concatenate(pooled[arm]["truth"]),
                                    np.concatenate(pooled[arm]["predicted"])),
            "pooled_f1_at_coverage_spread": f1(
                np.concatenate([t.ravel() for t in pooled[arm]["truth_keep_spread"]]),
                np.concatenate([p.ravel() for p in pooled[arm]["predicted_keep_spread"]])),
            "pooled_f1_at_coverage_margin": f1(
                np.concatenate([t.ravel() for t in pooled[arm]["truth_keep_margin"]]),
                np.concatenate([p.ravel() for p in pooled[arm]["predicted_keep_margin"]])),
        }
    return clients, totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp137-refusal-head.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    previous = previous_boards()
    started = time.perf_counter()
    keys = ("spread", "margin", "error", "truth", "predicted",
            "truth_keep_spread", "predicted_keep_spread", "truth_keep_margin", "predicted_keep_margin")
    pooled = {arm: {key: [] for key in keys} for arm in ARMS}
    boards = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            pixels = np.asarray(drawn.image.convert("RGB"), dtype=np.float64)
            truth = truth_grid(drawn.state)
            truth_frame = lattice_dict(drawn.state.board.lattice)
            own = occupancy_at_frame(model, drawn.image, None)
            granted = {"own": None,
                       "corrected": (None if own["lattice"] is None
                                     else corrected(lattice_dict(own["lattice"]))),
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed,
                      "occupied": int(truth.sum()), "arms": {}}
            for arm in ARMS:
                cells = (own if arm == "own" else occupancy_at_frame(model, drawn.image, granted[arm]))
                visible = cells["visible"].numpy()
                logits = cells["logits"].numpy()
                predicted = (logits > 0) & visible
                frame = lattice_dict(cells["lattice"]) if cells["lattice"] is not None else None
                spread = interior_std(pixels, frame) if frame is not None else np.zeros((20, 10))
                error = (predicted != truth) & visible
                margin = np.abs(logits)
                keep_spread = spread >= np.quantile(spread[visible], 1.0-COVERAGE)
                keep_margin = margin >= np.quantile(margin[visible], 1.0-COVERAGE)
                record["arms"][arm] = {
                    "f1_at_zero": f1(truth, predicted),
                    "auroc_spread": auroc(-spread[visible], error[visible]),
                    "auroc_margin": auroc(-margin[visible], error[visible]),
                    "f1_at_coverage_spread": f1(truth[keep_spread], predicted[keep_spread]),
                    "f1_at_coverage_margin": f1(truth[keep_margin], predicted[keep_margin]),
                    "spread_mean_on_error": (float(spread[error].mean()) if error.any() else None),
                    "spread_mean_on_correct": float(spread[visible & ~error].mean()),
                }
                pooled[arm]["spread"].append(spread[visible])
                pooled[arm]["margin"].append(margin[visible])
                pooled[arm]["error"].append(error[visible])
                pooled[arm]["truth"].append(truth[visible])
                pooled[arm]["predicted"].append(predicted[visible])
                pooled[arm]["truth_keep_spread"].append(truth[keep_spread])
                pooled[arm]["predicted_keep_spread"].append(predicted[keep_spread])
                pooled[arm]["truth_keep_margin"].append(truth[keep_margin])
                pooled[arm]["predicted_keep_margin"].append(predicted[keep_margin])
            boards.append(record)
        print(f"  {client.name} {arguments.boards}/{arguments.boards}", flush=True)

    differences = []
    if previous is not None:
        for board in boards:
            reference = previous.get((board["client"], board["seed"]))
            if reference is None:
                continue
            for arm in ARMS:
                differences.append(abs(reference[arm]-board["arms"][arm]["f1_at_zero"]))
    admission = {"boards": len(boards), "arms": len(ARMS),
                 "held_out_only": all(board["held_out"] for board in boards),
                 "reproduced_exp135_baseline": bool(differences and max(differences) <= 1e-9),
                 "max_absolute_difference": (max(differences) if differences else None),
                 "compared": len(differences)}

    clients, totals = summarise(boards, pooled)
    shipped = totals[BAR["frame"]]
    board_medians = [board["arms"][BAR["frame"]]["auroc_spread"] for board in boards
                     if board["arms"][BAR["frame"]]["auroc_spread"] is not None]
    checks = {
        "pooled_auroc_spread": shipped["pooled_auroc_spread"],
        "board_median_auroc_spread": float(np.median(board_medians)),
        "pooled_auroc_margin": shipped["pooled_auroc_margin"],
        "margin_advantage": shipped["pooled_auroc_spread"]-shipped["pooled_auroc_margin"],
    }
    clears = (checks["pooled_auroc_spread"] >= BAR["pooled_auroc_spread_min"]
              and checks["board_median_auroc_spread"] >= BAR["board_median_auroc_spread_min"]
              and checks["margin_advantage"] >= BAR["margin_advantage_min"])
    report = {"experiment": "EXP-137", "git": git_state(),
              "question": ("is the interior-structure signal a usable uncertainty head for the "
                           "occupancy read, or does it fail like the shipped margin?"),
              "bar": BAR, "checks": checks,
              "verdict": "clears" if clears else "refused",
              "admission": admission, "clients": clients, "totals": totals,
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
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"admission": admission, "checks": checks, "verdict": report["verdict"],
                      "totals": totals}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
