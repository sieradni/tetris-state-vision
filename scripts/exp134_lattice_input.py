"""EXP-134: the frame the read is told, and what it settles when it is unsure.

EXP-132 measured the shipped read at `0.371` per-cell F1 on six corpus clients declared from the
owner's captures, with `0` exact boards, and it could not score a frame correction at all: the read
had no lattice hook, so its corrected arms resampled pixels and its own identity arm refused that
instrument.  `runtime.ImageParser.parse_image(..., lattice=...)` now hands the four numbers that fix
a board's rectangle to the sampling itself, so this card scores the frame as an input.

Five arms, one frozen checkpoint, the same 240 boards as EXP-132 (its seeds, its clients):

* ``own``       - the read as shipped, at its own predicted lattice;
* ``corrected`` - the read at EXP-131B's four-number correction of its own lattice
  (`s = 1.2136`, `o = (+0.818, -0.818)` cells), fitted on `115` real captures and decided on `51`;
* ``truth``     - the read at the renderer's own lattice: the ceiling of any frame repair here;
* ``inverted``  - the control in the opposite direction (`1/s`, `-o`): if the gain is tuning on
  "any change helps", this clears the floor too;
* ``doubled``   - the same four numbers doubled (`s^2`, `2o`): the mechanism overdone.  A first
  smoke run showed the read's lattice is a client-level constant, so "another board's frame" is the
  same frame and cannot control anything; a magnitude control can, and it separates "the measured
  correction" from "a bigger box helps".

Each arm also reports the abstention object the checkpoint's second gap needs: the read's own
occupancy logit per cell, the shipped visibility refusal, the AUROC of `|logit|` for its own cell
error, and per-cell F1 on the cells that survive an abstention of the lowest-confidence cells.  No
threshold enters the read: the selector is the measurement.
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
from tetris_vision.play import ARCHETYPES, simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, read_cells
from tetris_vision.state import Lattice
from exp129_frame_audit import frame_terms

ARCHETYPE_ORDER = tuple(sorted(ARCHETYPES))
CORRECTION = {"scale": 1.2136, "offset": (0.818, -0.818)}
ARMS = ("own", "corrected", "truth", "inverted", "doubled")
COVERAGE = (1.0, 0.95, 0.90, 0.85, 0.80)


def truth_grid(state):
    return np.array([[bool(cell.occupied) for cell in line] for line in state.board.rows])


def document_grid(state):
    return np.array([[bool(cell.occupied) for cell in line] for line in state.board.rows])


def lattice_dict(lattice):
    return {"origin": list(map(float, lattice.origin)), "u": list(map(float, lattice.u)),
            "v": list(map(float, lattice.v))}


def corrected(lattice, scale=CORRECTION["scale"], offset=CORRECTION["offset"]):
    """EXP-131B's four numbers in the lattice's own units: `u' = s u`, `origin' = o + o_x u + o_y v`."""
    origin, u, v = (np.asarray(lattice[key], dtype=np.float64) for key in ("origin", "u", "v"))
    shifted = origin+offset[0]*u+offset[1]*v
    return Lattice(tuple(shifted.tolist()), tuple((scale*u).tolist()), tuple((scale*v).tolist()))


def f1(truth, predicted):
    truth, predicted = truth.ravel(), predicted.ravel()
    hit = int((truth & predicted).sum())
    precision = hit/predicted.sum() if predicted.sum() else 0.0
    recall = hit/truth.sum() if truth.sum() else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def ranks(values):
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start
        while end+1 < len(values) and sorted_values[end+1] == sorted_values[start]:
            end += 1
        result[order[start:end+1]] = (start+end)/2.0+1.0
        start = end+1
    return result


def auroc(confidence, error):
    """P(a wrongly decided cell has a lower `|logit|` than a correctly decided one)."""
    positive = int(error.sum())
    negative = int(error.size-positive)
    if not positive or not negative:
        return None
    ordered = ranks(confidence)
    return float((ordered[error].sum()-positive*(positive+1)/2.0)/(positive*negative))


def arm_terms(truth, state, cells, truth_lattice):
    """One arm's accuracy, frame, refusal and coverage, from one forward pass."""
    grid = document_grid(state)
    visible = cells["visible"].numpy()
    confidence = np.abs(cells["logits"].numpy())
    positive = cells["logits"].numpy() > 0
    predicted = positive & visible
    error = predicted != truth
    terms = {"f1": f1(truth, predicted), "exact": bool((grid == truth).all()),
             "refused": int((~visible).sum()),
             "frame_error": (frame_terms(lattice_dict(state.board.lattice), truth_lattice)
                             ["frame_error_cells"] if state.board.lattice is not None else None),
             "registered": state.board.lattice is not None,
             "coverage": {}, "auroc_error": None}
    mask = visible.ravel()
    if mask.any():
        terms["auroc_error"] = auroc(confidence.ravel()[mask], error.ravel()[mask])
    flat_truth, flat_predicted = truth.ravel(), predicted.ravel()
    visible_index = np.flatnonzero(mask)
    order = visible_index[np.argsort(-confidence.ravel()[visible_index], kind="mergesort")]
    for fraction in COVERAGE:
        keep = np.zeros_like(mask)
        keep[order[:max(1, int(round(fraction*visible_index.size)))]] = True
        key = f"{fraction:.2f}"
        terms["coverage"][key] = ({"f1": f1(flat_truth[keep], flat_predicted[keep]),
                                   "covered": int(keep.sum())} if keep.any() else None)
    return terms


def summarise(entries):
    if not entries:
        return None
    frames = [entry["frame_error"] for entry in entries if entry["frame_error"] is not None]
    aurocs = [entry["auroc_error"] for entry in entries if entry["auroc_error"] is not None]
    return {"boards": len(entries),
            "f1": float(np.mean([entry["f1"] for entry in entries])),
            "exact_boards": sum(1 for entry in entries if entry["exact"]),
            "exact_rate": float(np.mean([entry["exact"] for entry in entries])),
            "refused_cells_median": float(np.median([entry["refused"] for entry in entries])),
            "refused_cells_mean": float(np.mean([entry["refused"] for entry in entries])),
            "registered_rate": float(np.mean([entry["registered"] for entry in entries])),
            "frame_error_median": float(np.median(frames)) if frames else None,
            "auroc_error_median": float(np.median(aurocs)) if aurocs else None,
            "coverage_f1": {f"{fraction:.2f}": float(np.mean([
                entry["coverage"][f"{fraction:.2f}"]["f1"] for entry in entries
                if entry["coverage"][f"{fraction:.2f}"] is not None]))
                for fraction in COVERAGE}}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def previous_stage():
    path = ROOT / "docs/exp132-real-client-match.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(board["client"], board["seed"]): board["stage"]["f1"]
            for board in report.get("boards_detail", [])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=40)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp134-lattice-input.json")
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    previous = previous_stage()
    started = time.perf_counter()
    boards, clients = [], {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        own_states, own_lattices, seeds, images, truths, lattices = [], [], [], [], [], []
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            seeds.append(seed)
            images.append(drawn.image)
            truths.append(truth_grid(drawn.state))
            lattices.append(lattice_dict(drawn.state.board.lattice))
            state, cells = read_cells(model, drawn.image, None)
            own_states.append((state, cells))
            own_lattices.append(None if state.board.lattice is None
                                else lattice_dict(state.board.lattice))
        for index, (seed, image, truth, truth_lattice) in enumerate(zip(seeds, images, truths, lattices)):
            own = own_lattices[index]
            scale, (offset_x, offset_y) = CORRECTION["scale"], CORRECTION["offset"]
            granted = {"own": None,
                       "corrected": None if own is None else corrected(own),
                       "truth": Lattice(*(tuple(truth_lattice[key]) for key in ("origin", "u", "v"))),
                       "inverted": (None if own is None else corrected(
                           own, scale=1.0/scale, offset=(-offset_x, -offset_y))),
                       "doubled": (None if own is None else corrected(
                           own, scale=scale*scale, offset=(2*offset_x, 2*offset_y)))}
            record = {"client": client.name, "held_out": client.held_out, "seed": seed,
                      "occupied": int(truth.sum()), "arms": {}}
            for arm in ARMS:
                if arm == "own":
                    state, cells = own_states[index]
                else:
                    state, cells = read_cells(model, image, granted[arm])
                record["arms"][arm] = arm_terms(truth, state, cells, truth_lattice)
            boards.append(record)
        print(f"  {client.name} {arguments.boards}/{arguments.boards}", flush=True)
        for arm in ARMS:
            clients.setdefault(client.name, {"held_out": client.held_out, "arms": {}})
            clients[client.name]["arms"][arm] = summarise(
                [board["arms"][arm] for board in boards if board["client"] == client.name])
    seconds = time.perf_counter()-started

    groups = {"training": [board for board in boards if not board["held_out"]],
              "held_out": [board for board in boards if board["held_out"]]}
    groups["all"] = boards
    arms = {name: {arm: summarise([board["arms"][arm] for board in entries]) for arm in ARMS}
            for name, entries in groups.items()}
    for name in arms:
        for arm in ARMS:
            arms[name][arm]["delta_vs_own"] = arms[name][arm]["f1"]-arms[name]["own"]["f1"]

    reproduced = None
    if previous is not None:
        differences = [abs(previous[(board["client"], board["seed"])]-board["arms"]["own"]["f1"])
                       for board in boards if (board["client"], board["seed"]) in previous]
        reproduced = {"compared": len(differences),
                      "max_absolute_difference": max(differences) if differences else None}

    held = arms["held_out"]
    floor = 0.020
    frame = {"corrected_gain": held["corrected"]["f1"]-held["own"]["f1"],
             "truth_gain": held["truth"]["f1"]-held["own"]["f1"],
             "inverted_gain": held["inverted"]["f1"]-held["own"]["f1"],
             "doubled_gain": held["doubled"]["f1"]-held["own"]["f1"]}
    frame["admitted"] = bool(frame["corrected_gain"] >= floor and frame["truth_gain"] >= floor
                             and frame["inverted_gain"] < floor and frame["doubled_gain"] < floor)
    if frame["corrected_gain"] >= floor and not frame["admitted"]:
        frame["reason"] = "a control arm clears the floor too, so the gain is not the frame's"
    elif not frame["admitted"]:
        frame["reason"] = "the corrected frame does not buy 0.020 F1 on the held-out clients"
    coverage = {"own": held["own"]["coverage_f1"], "corrected": held["corrected"]["coverage_f1"],
                "truth": held["truth"]["coverage_f1"]}
    coverage["gain_at_90"] = coverage["truth"]["0.90"]-coverage["truth"]["1.00"]
    coverage["auroc_error_median"] = held["truth"]["auroc_error_median"]
    coverage["admitted"] = bool(coverage["gain_at_90"] >= floor
                                and (coverage["auroc_error_median"] or 0.0) >= 0.60)

    report = {"experiment": "EXP-134",
              "question": ("what is the read worth when it is told the frame, and can it abstain into "
                           "a better read?"),
              "git": git_state(), "checkpoint": str(arguments.checkpoint.relative_to(ROOT)),
              "correction": CORRECTION, "arms": arms, "clients": clients,
              "reproduction": reproduced, "frame": frame, "coverage": coverage,
              "admission": {"boards": len(boards), "arms": len(ARMS),
                            "reproduced_exp132_own_arm": bool(reproduced is not None
                                                             and reproduced["max_absolute_difference"] <= 1e-9)},
              "seconds": round(seconds, 3), "boards_detail": boards,
              "scope": ("Six corpus clients declared from the owner's measured groups; nothing is trained. "
                        "The frame is an input to the sampling, never a resample, and the abstention curve "
                        "is a measurement on the read's own logits, not a threshold in the read.")}
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"admission": report["admission"], "frame": frame, "coverage": coverage,
                      "held_out": {arm: {"f1": held[arm]["f1"],
                                         "frame": held[arm]["frame_error_median"]} for arm in ARMS},
                      "seconds": report["seconds"]}, indent=1))
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
