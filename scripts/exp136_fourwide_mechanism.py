"""EXP-136: why the exact frame is the best frame by median and the worst by mean.

EXP-135 measured a split it could not explain: on the `120` held-out boards the renderer's exact
frame holds the best median board F1 (`0.577352`) and not the best mean (`0.438463`), and
`realmatch_fourwide` collapses under it (`0.066923` against `0.318111` own and `0.374848` corrected)
while `realmatch_fourtris` and `realmatch_blueprint` improve.  This card does not add a mechanism; it
measures the sampled content that each frame puts under a cell, so the split is accounted for rather
than asserted.

For every board and arm the card records, beside EXP-135's own figures (which it must reproduce
per board to `1e-9`):

* ``interior_std``  - the standard deviation of the pixels inside each cell's interior (a 5x5 lattice
  of samples at ``0.15``..``0.85`` of the cell).  A flat-filled piece on a grid-less skin is uniform
  inside, so this is the structure a per-cell read can use at that frame;
* ``std_auroc``     - how well that pixel statistic separates occupied from empty cells on the board,
  a deterministic *instrument* for the frame's sampled information (never an inference path);
* ``logit_auroc``   - the head's own per-cell ranking on the same board, so ranking and pixel content
  can be compared arm by arm;
* ``board_bound``   - the board's label-chosen crossing, so a bias is never read as a ranking.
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

ARMS = ("own", "corrected", "truth")
BOARDS = 40
FRACTIONS = (0.15, 0.325, 0.5, 0.675, 0.85)


def interior_std(pixels, lattice):
    """The pixel spread inside each cell, at the frame the read was given."""
    origin, u, v = (np.asarray(lattice[key], dtype=np.float64) for key in ("origin", "u", "v"))
    spread = np.zeros((20, 10))
    for row in range(20):
        for column in range(10):
            values = []
            for a in FRACTIONS:
                for b in FRACTIONS:
                    point = origin+(column+a)*u+(row+b)*v
                    x = int(np.clip(round(point[0]), 0, pixels.shape[1]-1))
                    y = int(np.clip(round(point[1]), 0, pixels.shape[0]-1))
                    values.append(pixels[y, x])
            spread[row, column] = np.asarray(values, dtype=np.float64).std(axis=0).mean()
    return spread


def auroc(score, labels):
    """Rank-based probability that an occupied cell scores above an empty one."""
    score, labels = np.asarray(score, dtype=np.float64).ravel(), np.asarray(labels).ravel()
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(score.size, dtype=np.float64)
    ranks[order] = np.arange(1, score.size+1)
    for value in np.unique(score):
        tied = score == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[labels].sum()-positives*(positives+1)/2)/(positives*negatives))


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


def summarise(boards):
    clients = {}
    for client in REAL_MATCH_CLIENTS_V4:
        if not client.held_out:
            continue
        rows = [board for board in boards if board["client"] == client.name]
        clients[client.name] = {}
        for arm in ARMS:
            entry = [row["arms"][arm] for row in rows]
            occupied = [row["interior_std_occupied_mean"] for row in entry
                        if row["interior_std_occupied_mean"] is not None]
            clients[client.name][arm] = {
                "boards": len(entry),
                "f1_at_zero_mean": float(np.mean([row["f1_at_zero"] for row in entry])),
                "f1_at_zero_median": float(np.median([row["f1_at_zero"] for row in entry])),
                "board_bound_median": float(np.median([row["board_bound"] for row in entry])),
                "pitch_median": float(np.median([row["pitch"] for row in entry])),
                "interior_std_occupied_mean": float(np.mean(occupied)) if occupied else None,
                "interior_std_empty_mean": float(np.mean([row["interior_std_empty_mean"] for row in entry])),
                "std_auroc_median": float(np.median([row["std_auroc"] for row in entry
                                                     if row["std_auroc"] is not None])),
                "logit_auroc_median": float(np.median([row["logit_auroc"] for row in entry
                                                       if row["logit_auroc"] is not None])),
                "zero_boards": sum(1 for row in entry if row["f1_at_zero"] == 0.0),
            }
    return clients


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp136-fourwide-mechanism.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    previous = previous_boards()
    started = time.perf_counter()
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
                masked = logits[visible]
                record["arms"][arm] = {
                    "f1_at_zero": f1(truth, predicted),
                    "pitch": float(np.linalg.norm(np.asarray(frame["u"]))) if frame else None,
                    "interior_std_occupied_mean": float(spread[truth].mean()) if truth.any() else None,
                    "interior_std_empty_mean": float(spread[~truth].mean()),
                    "std_auroc": auroc(spread, truth),
                    "logit_auroc": auroc(masked, truth[visible]),
                    "board_bound": (threshold_study(masked, truth[visible])["label_chosen_f1"]
                                    if masked.size else 0.0),
                }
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

    clients = summarise(boards)
    report = {"experiment": "EXP-136", "git": git_state(),
              "question": ("why is the exact frame the best by median board F1 and the worst by mean, "
                           "and why does realmatch_fourwide collapse under it?"),
              "admission": admission, "clients": clients, "boards_detail": boards,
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
    keys = ("f1_at_zero_mean", "board_bound_median", "pitch_median", "interior_std_occupied_mean",
            "interior_std_empty_mean", "std_auroc_median", "logit_auroc_median")
    print(json.dumps({"admission": admission,
                      "clients": {name: {arm: {key: clients[name][arm][key] for key in keys}
                                         for arm in ARMS} for name in clients}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
