"""EXP-135: the occupancy head at the frame the read is told.

The head is the checkpoint's own `Linear(dim, 1)` occupancy read-out, which is scored from the
per-cell logits the document thresholds.  EXP-134 admitted a frame for that read: EXP-131B's
four-number correction, fitted on the owner's captures and applied unfitted to corpus clients, buys
`+0.100004` F1 on the held-out clients.  This card asks the head question at that frame and grades it
against the head's recorded ceiling.

Three arms, one frozen checkpoint, the three held-out real-match clients only (`120` boards, the same
seeds EXP-132 used, so the `own` arm is a direct re-measurement):

* ``own``       - the head at the read's own predicted frame: the occupancy baseline;
* ``corrected`` - the head at EXP-131B's correction of that frame, through the granted-lattice entry
  (`parse_image(..., lattice=)`), so the cells the head decides are the cells the read sampled;
* ``truth``     - the head at the renderer's own frame: this population's exact-frame reference.

Per arm the report carries per-board F1 at the shipped `0.0` crossing, the pooled F1 at `0.0`, exact
boards, per-cell error, the pooled label-chosen bound (the best global crossing on these boards) and
the bound under EXP-040's `0.05` per-cell error constraint; the per-board bound is reported as a
distribution.  The ceiling `0.862637` was measured on fifteen boards of a different population at the
stage lattice (EXP-040), so the report states that difference rather than implying a like-for-like
comparison, and gives this population's own bound beside it.

Nothing is fitted here: the correction is EXP-131B's, the threshold study is a label-chosen
*ceiling* (a bound on the head, never a product rule), and the shipped read keeps its `0.0` crossing.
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
from tetris_vision.runtime import ImageParser, occupancy_at_frame
from tetris_vision.state import Lattice
from exp129_frame_audit import frame_terms

ARCHETYPE_ORDER = tuple(sorted(ARCHETYPES))
CORRECTION = {"scale": 1.2136, "offset": (0.818, -0.818)}
ARMS = ("own", "corrected", "truth")
CEILING = 0.862637
BOARDS = 40
ERROR_FLOOR = 0.05


def truth_grid(state):
    return np.array([[bool(cell.occupied) for cell in line] for line in state.board.rows])


def lattice_dict(lattice):
    return {"origin": list(map(float, lattice.origin)), "u": list(map(float, lattice.u)),
            "v": list(map(float, lattice.v))}


def corrected(lattice):
    origin, u, v = (np.asarray(lattice[key], dtype=np.float64) for key in ("origin", "u", "v"))
    scale, (offset_x, offset_y) = CORRECTION["scale"], CORRECTION["offset"]
    shifted = origin+offset_x*u+offset_y*v
    return Lattice(tuple(shifted.tolist()), tuple((scale*u).tolist()), tuple((scale*v).tolist()))


def f1(truth, predicted):
    truth, predicted = truth.ravel(), predicted.ravel()
    hit = int((truth & predicted).sum())
    precision = hit/predicted.sum() if predicted.sum() else 0.0
    recall = hit/truth.sum() if truth.sum() else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def threshold_study(logits, truth, error_floor=ERROR_FLOOR):
    """Every crossing the pooling supports, so a label-chosen bound is exact rather than a grid.

    The cells are sorted once; cutting after position `i` says "positive above this value", and the
    suffix sums give that cut's true positives, false positives and false negatives in one pass.  The
    bound is therefore over every distinct gap between the read's own values, with no threshold grid,
    no fitted weight and no prevalence input.
    """
    order = np.argsort(logits, kind="mergesort")
    values = logits[order]
    hits = truth[order].astype(np.int64)
    cells = logits.size
    positives = int(hits.sum())
    suffix = np.concatenate((np.cumsum(hits[::-1])[::-1], [0]))
    positions = np.arange(cells+1)
    predicted = cells-positions
    true_positive = suffix
    false_positive = predicted-true_positive
    false_negative = positives-true_positive
    precision = np.divide(true_positive, predicted, out=np.zeros(cells+1), where=predicted > 0)
    recall = true_positive/positives if positives else np.zeros(cells+1)
    f1_curve = np.divide(2*precision*recall, precision+recall,
                         out=np.zeros(cells+1), where=(precision+recall) > 0)
    error = (false_positive+false_negative)/cells
    best = int(np.argmax(f1_curve))
    eligible = np.flatnonzero(error <= error_floor)
    constrained = (int(eligible[np.argmax(f1_curve[eligible])]) if eligible.size else None)
    def crossing(index):
        if index <= 0:
            return float(values[0])-1e-6
        return float(values[index-1])+1e-9
    return {"label_chosen_f1": float(f1_curve[best]),
            "label_chosen_threshold": crossing(best),
            "label_chosen_error": float(error[best]),
            "error_floor": error_floor,
            "bound_at_error_floor": (None if constrained is None else float(f1_curve[constrained])),
            "threshold_at_error_floor": (None if constrained is None else crossing(constrained)),
            "error_at_bound": (None if constrained is None else float(error[constrained]))}


def summarise(entries, arm):
    frames = [entry[arm]["frame_error"] for entry in entries]
    boards = [entry[arm]["board_f1"] for entry in entries]
    bounds = [entry[arm]["board_bound"] for entry in entries]
    return {"boards": len(entries),
            "board_f1_mean": float(np.mean(boards)),
            "board_f1_median": float(np.median(boards)),
            "board_f1_p10": float(np.percentile(boards, 10)),
            "board_f1_min": float(np.min(boards)),
            "board_f1_max": float(np.max(boards)),
            "board_f1_zero_boards": sum(1 for value in boards if value == 0.0),
            "pooled_f1_at_zero": float(entries[0][arm]["pooled_f1_at_zero"]),
            "pooled_error_at_zero": float(entries[0][arm]["pooled_error_at_zero"]),
            "exact_boards": sum(1 for entry in entries if entry[arm]["exact"]),
            "frame_error_median": float(np.median(frames)),
            "board_bound_median": float(np.median(bounds)),
            "board_bound_mean": float(np.mean(bounds)),
            "label_chosen": entries[0][arm]["label_chosen"],
            "ceiling": CEILING,
            "ceiling_gap": float(entries[0][arm]["pooled_f1_at_zero"])-CEILING}


def write_report(path, report, overwrite=False):
    """Write this run's report, refusing to replace another head's without saying so (V-362).

    A re-issue is the normal move when a source moves, and it writes the same path; that silently
    destroyed the first run's report once. The previous report is evidence, so a report recording a
    different head is only replaced on an explicit `--overwrite-existing`, and the caller is told to
    keep a copy of what is being replaced.
    """
    if path.is_file() and not overwrite:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        recorded = (previous.get("git") or {}).get("head")
        if recorded and recorded != report["git"]["head"]:
            raise SystemExit(
                f"refusing to overwrite a report written at {recorded} with one from "
                f"{report['git']['head']}: copy the previous report somewhere it is retained, then "
                f"pass --overwrite-existing (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def previous_boards():
    path = ROOT / "docs/exp132-real-client-match.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(board["client"], board["seed"]): board["stage"]["f1"]
            for board in report.get("boards_detail", []) if board.get("held_out")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp135-head-at-frame.json")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--overwrite-existing", action="store_true",
                        help="replace a report this script wrote at another head (V-362)")
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    previous = previous_boards()
    started = time.perf_counter()
    boards, pooled = [], {arm: {"logits": [], "truth": []} for arm in ARMS}
    clients = {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            truth_lattice = lattice_dict(drawn.state.board.lattice)
            own_cells = occupancy_at_frame(model, drawn.image, None)
            granted = {"own": None,
                       "truth": Lattice(*(tuple(truth_lattice[key]) for key in ("origin", "u", "v"))),
                       "corrected": (None if own_cells["lattice"] is None
                                     else corrected(lattice_dict(own_cells["lattice"])))}
            record = {"client": client.name, "held_out": True, "seed": seed,
                      "occupied": int(truth.sum())}
            for arm in ARMS:
                cells = (own_cells if arm == "own"
                         else occupancy_at_frame(model, drawn.image, granted[arm]))
                visible = cells["visible"].numpy()
                logits = cells["logits"].numpy()
                predicted = (logits > 0) & visible
                masked_truth = truth[visible]
                masked_logits = logits[visible]
                pooled[arm]["logits"].append(masked_logits)
                pooled[arm]["truth"].append(masked_truth)
                record[arm] = {"board_f1": f1(truth, predicted),
                               "board_bound": (threshold_study(masked_logits, masked_truth)
                                               ["label_chosen_f1"]
                                               if masked_logits.size else 0.0),
                               "exact": bool((predicted == truth).all()),
                               "refused": int((~visible).sum()),
                               "frame_error": (frame_terms(lattice_dict(cells["lattice"]),
                                                           truth_lattice)["frame_error_cells"]
                                               if cells["lattice"] is not None else None),
                               "pooled_f1_at_zero": 0.0, "pooled_error_at_zero": 0.0,
                               "label_chosen": None}
            boards.append(record)
        print(f"  {client.name} {arguments.boards}/{arguments.boards}", flush=True)

    for arm in ARMS:
        logits = np.concatenate(pooled[arm]["logits"])
        truth = np.concatenate(pooled[arm]["truth"])
        predicted = logits > 0
        study = threshold_study(logits, truth)
        for record in boards:
            record[arm]["pooled_f1_at_zero"] = f1(truth, predicted)
            record[arm]["pooled_error_at_zero"] = float((predicted != truth).mean())
            record[arm]["label_chosen"] = study

    seconds = time.perf_counter()-started
    for client in REAL_MATCH_CLIENTS_V4:
        if not client.held_out:
            continue
        rows = [board for board in boards if board["client"] == client.name]
        clients[client.name] = {
            "boards": len(rows),
            "per_arm": {arm: {"board_f1_mean": float(np.mean([row[arm]["board_f1"] for row in rows])),
                              "board_f1_median": float(np.median([row[arm]["board_f1"] for row in rows])),
                              "zero_boards": sum(1 for row in rows if row[arm]["board_f1"] == 0.0),
                              "board_bound_median": float(np.median([row[arm]["board_bound"] for row in rows])),
                              "frame_error_median": float(np.median([row[arm]["frame_error"] for row in rows
                                                                     if row[arm]["frame_error"] is not None]))}
                       for arm in ARMS}}
    arms = {arm: summarise(boards, arm) for arm in ARMS}
    for arm in ARMS:
        arms[arm]["delta_vs_own"] = arms[arm]["pooled_f1_at_zero"]-arms["own"]["pooled_f1_at_zero"]
        arms[arm]["board_f1_delta_vs_own"] = arms[arm]["board_f1_mean"]-arms["own"]["board_f1_mean"]

    reproduced = None
    if previous is not None:
        differences = [abs(previous[(board["client"], board["seed"])]-board["own"]["board_f1"])
                       for board in boards if (board["client"], board["seed"]) in previous]
        reproduced = {"source": "docs/exp132-real-client-match.json",
                      "compared": len(differences),
                      "max_absolute_difference": max(differences) if differences else None}

    floor = 0.020
    delta = arms["corrected"]["pooled_f1_at_zero"]-arms["own"]["pooled_f1_at_zero"]
    if delta >= floor:
        verdict = "help"
    elif delta <= -floor:
        verdict = "hurt"
    else:
        verdict = "tie"
    bound = arms["corrected"]["label_chosen"]["label_chosen_f1"]
    constrained = arms["corrected"]["label_chosen"]["bound_at_error_floor"]
    report = {"experiment": "EXP-135",
              "question": ("what does the frozen occupancy head read at the corrected framing, and how "
                           "far is it from its recorded ceiling?"),
              "git": git_state(), "checkpoint": str(arguments.checkpoint.relative_to(ROOT)),
              "correction": CORRECTION, "arms": arms,
              "clients": clients,
              "ceiling": {"value": CEILING,
                          "measured_on": "fifteen held-out boards at the stage lattice (EXP-040)",
                          "comparability": ("a different population and disclosure than this card's "
                                            "three held-out real-match clients: the figure is compared "
                                            "across populations and this population's own bound is "
                                            "reported beside it, never substituted for it")},
              "frame_verdict": {"verdict": verdict, "delta": float(delta), "floor": floor,
                                "note": ("the pooled held-out F1 change at the shipped 0.0 crossing, "
                                         "which is the only crossing the read ships")},
              "head_verdict": {"label_chosen_f1": bound,
                               "bound_at_error_floor": constrained,
                               "ceiling_gap_at_zero": arms["corrected"]["ceiling_gap"],
                               "ceiling_gap_at_bound": bound-CEILING,
                               "meets_ceiling": bool(bound >= CEILING)},
              "reproduction": reproduced,
              "admission": {"boards": len(boards), "arms": len(ARMS),
                            "held_out_only": all(board["held_out"] for board in boards),
                            "reproduced_exp132_baseline": bool(
                                reproduced is not None
                                and reproduced["max_absolute_difference"] <= 1e-9)},
              "seconds": round(seconds, 3), "boards_detail": boards,
              "scope": ("Three held-out real-match corpus clients, forty boards each, one frozen "
                        "checkpoint, nothing trained and nothing fitted. The label-chosen numbers are "
                        "bounds on the head, never a product decision rule; the shipped read keeps its "
                        "0.0 crossing and its refusals.")}
    write_report(arguments.report, report, arguments.overwrite_existing)
    print(json.dumps({"admission": report["admission"], "frame_verdict": report["frame_verdict"],
                      "head_verdict": report["head_verdict"],
                      "arms": {arm: {"pooled": arms[arm]["pooled_f1_at_zero"],
                                     "board_mean": arms[arm]["board_f1_mean"],
                                     "bound": arms[arm]["label_chosen"]["label_chosen_f1"],
                                     "bound_5pct": arms[arm]["label_chosen"]["bound_at_error_floor"],
                                     "exact": arms[arm]["exact_boards"],
                                     "frame": arms[arm]["frame_error_median"]} for arm in ARMS},
                      "seconds": report["seconds"]}, indent=1))
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
