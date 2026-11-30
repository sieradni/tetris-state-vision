"""EXP-113: settle V-333 by execution - what the committed decoder does on partial masks, and its exact scope.

V-333 recorded that `scripts/exact_decode.py:solve` has no bound on a board whose known-cell mask is partial: the
admissible-bound prune is vacuous when the remaining cells carry zero weight, so the frontier grows until the job's
memory cap kills it. EXP-112 met it on a real census row and, to get any number at all, never sent a partial-mask
board to the decoder.

This instrument does three things, in order, and reports all three:

1. **Execute the committed algorithm on real partial-mask census boards** and measure its frontier, with the
   pruning bound exactly as committed. It is a faithful copy (`solve_pinned` with nothing pinned) and that is
   checked against `exact_decode.decode_exact` on real full-mask boards before any partial number is used.
2. **Prove the boundary and decode inside it.** On a partial mask the maximum of `sum(margin)` over supported
   boards is attained by exponentially many boards (every admissible completion of the unlabelled cells is
   co-optimal, and the per-cell metric never looks at them), so "the" exact board is not defined without a
   completion rule. EXP-047's support descent has always *been* the completion rule: its docstring says unknown
   cells "carry `margin == 0` and are never scored, but may be used as support". So the decoder is run with those
   cells pinned to the descent's values - the declared completion - and the DP is exact over the labelled cells.
3. **Reconcile every row** into decoded or undecodable-with-reason, and report the interval on whatever decodes.

No threshold, claim status or decision rule moves: the requirement, the metric, the support invariant and the
descent are the committed ones, imported unchanged.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
from exact_decode import canonical, decode_exact, NEG  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402
import exp104_enlarged_fit as harness  # noqa: E402
import exp112_variance as census  # noqa: E402
import exp111_admission as prev  # noqa: E402

CARD = "EXP-113"
CELLS = price.CELLS
W = price.COLUMNS
H = price.ROWS
MODEL = ROOT / "runs" / "exp111" / "model.npz"
FRONTIER_CAP = 150000
EVIDENCE_BOARDS = 12
PREV_LOWER = 0.000849379
PREV_UPPER = 0.001061330
REQUIREMENT = prev.REQUIREMENT


class FrontierExceeded(RuntimeError):
    def __init__(self, cell, width):
        super().__init__(f"frontier exceeded the cap at cell {cell} with {width} states")
        self.cell = cell
        self.width = width


def say(message):
    print(message, flush=True)


def solve_pinned(margin, floor, pinned, cap=FRONTIER_CAP):
    """`exact_decode.solve`, with cells in `pinned` fixed to their value and a hard frontier cap.

    The DP, the canonicalisation, the admissible prune and the backtrack are the committed ones; `pinned` only
    removes the branch that contradicts a declared completion, and `cap` turns an unbounded frontier into a
    recorded refusal instead of a job-killing allocation.
    """
    weights = list(margin)
    suffix = [0.0] * (CELLS + 1)
    for index in range(CELLS - 1, -1, -1):
        suffix[index] = suffix[index + 1] + max(0.0, weights[index])
    states = {tuple([0] * W): 0.0}
    parents = []
    widest = 0
    for row in range(H):
        for column in range(W):
            nxt, trace = {}, {}
            cell = row * W + column
            weight = weights[cell]
            pinned_value = pinned.get(cell)
            for profile, score in states.items():
                left = profile[column - 1] if column > 0 else 0
                up = profile[column]
                if pinned_value is not False:
                    empty = list(profile)
                    empty[column] = 0
                    if up and not any(abs(value) == abs(up) for value in empty) and not up > 0:
                        empty = None
                    if empty is not None:
                        key = canonical(empty)
                        if nxt.get(key, NEG) < score:
                            nxt[key] = score
                            trace[key] = (profile, 0)
                if pinned_value is not True:
                    filled = list(profile)
                    if left and up:
                        a, b = abs(left), abs(up)
                        grounded = (left > 0) or (up > 0)
                        if a != b:
                            for index, value in enumerate(filled):
                                if abs(value) == b:
                                    filled[index] = a if grounded else -a
                        for index, value in enumerate(filled):
                            if abs(value) == a:
                                filled[index] = a if grounded else -a
                        filled[column] = a if grounded else -a
                    elif left or up:
                        source = left or up
                        a = abs(source)
                        grounded = (source > 0) or (row == 0)
                        for index, value in enumerate(filled):
                            if abs(value) == a:
                                filled[index] = a if grounded else -a
                        filled[column] = a if grounded else -a
                    else:
                        grounded = row == 0
                        filled[column] = (100 + column) if grounded else -(100 + column)
                    key = canonical(filled)
                    if nxt.get(key, NEG) < score + weight:
                        nxt[key] = score + weight
                        trace[key] = (profile, 1)
            if floor > -1e17 and len(nxt) > 64:
                bound = floor - 1e-9
                nxt = {key: value for key, value in nxt.items() if value + suffix[cell + 1] >= bound}
            if len(nxt) > cap:
                raise FrontierExceeded(cell, len(nxt))
            widest = max(widest, len(nxt))
            states = nxt
            parents.append(trace)
    best_key, best = None, NEG
    for profile, score in states.items():
        if all(value == 0 or value > 0 for value in profile) and score > best:
            best_key, best = profile, score
    if best_key is None:
        raise SystemExit("no supported board survived the DP")
    board = [0] * CELLS
    key = best_key
    for step in range(CELLS - 1, -1, -1):
        previous, value = parents[step][key]
        board[step] = value
        key = previous
    return best, board, widest


def descent(margin):
    return price.decode_support(margin, [True] * CELLS)


def decode_partial(margin, known):
    """Exact over the labelled cells, with the unlabelled cells pinned to EXP-047's support descent."""
    walk = descent(margin)
    pinned = {cell: bool(walk[cell]) for cell in range(CELLS) if not known[cell]}
    floor = sum(margin[cell] for cell in range(CELLS) if walk[cell])
    try:
        score, board, widest = solve_pinned(margin, floor, pinned)
    except FrontierExceeded as exc:
        return {"status": "undecodable", "reason": "frontier-exceeded", "detail": str(exc)}
    board = np.asarray(board, dtype=bool)
    if not price.supported(list(board)):
        return {"status": "undecodable", "reason": "completion-unsupported",
                "detail": "the pinned completion is not a supported board"}
    return {"status": "decoded", "board": board, "score": score, "pinned": len(pinned), "widest": widest}


def margins(store, index):
    features = np.asarray(store["features_granted"][index], dtype=np.float32)
    logits = channel.apply_mlp(model_global, features)
    known = np.asarray(store["known"][index], dtype=bool)
    return harness.margin_of(logits, known), known


def load_model():
    import torch
    with np.load(MODEL, allow_pickle=False) as stored:
        return {"mean": stored["mean"], "scale": stored["scale"],
                "state": {name[len("state/"):]: torch.tensor(stored[name])
                          for name in stored.files if name.startswith("state/")}}


def evidence(output):
    """What the committed algorithm does today on real partial-mask census boards, and on full-mask controls."""
    import torch
    prev.base.single_thread(torch)
    store = census.open_census()
    total = census.BOARDS
    partial, full = [], []
    for index in range(total):
        (full if int(np.count_nonzero(store["known"][index])) == CELLS else partial).append(index)
        if len(partial) >= EVIDENCE_BOARDS and len(full) >= EVIDENCE_BOARDS:
            break
    say(f"census rows: {total}; sampling {len(partial)} partial-mask and {len(full)} full-mask boards")

    fidelity = []
    for index in full[:12]:
        margin, known = margins(store, index)
        committed_score, committed_board, _, _ = decode_exact(margin)
        walk = descent(margin)
        floor = sum(margin[cell] for cell in range(CELLS) if walk[cell])
        copy_score, copy_board, widest = solve_pinned(margin, floor, {})
        fidelity.append({"row": index, "same_score": bool(abs(copy_score - committed_score) < 1e-12),
                         "same_board": bool(np.array_equal(np.asarray(copy_board, dtype=bool),
                                                           np.asarray(committed_board, dtype=bool))),
                         "frontier": widest})
    say(f"copy fidelity on {len(fidelity)} full-mask boards: "
        f"{sum(1 for row in fidelity if row['same_score'] and row['same_board'])}/{len(fidelity)} identical")

    def run(indices):
        out = []
        for index in indices:
            margin, known = margins(store, index)
            walk = descent(margin)
            floor = sum(margin[cell] for cell in range(CELLS) if walk[cell])
            started = time.monotonic()
            try:
                score, board, widest = solve_pinned(margin, floor, {})
                out.append({"row": index, "known": int(known.sum()), "outcome": "terminated",
                            "frontier": widest, "seconds": round(time.monotonic() - started, 3),
                            "supported": bool(price.supported(list(board)))})
            except FrontierExceeded as exc:
                out.append({"row": index, "known": int(known.sum()), "outcome": "frontier-exceeded",
                            "frontier": exc.width, "cell": exc.cell,
                            "seconds": round(time.monotonic() - started, 3)})
        return out

    partial_rows = run(partial)
    full_rows = run(full)
    exceeded = sum(1 for row in partial_rows if row["outcome"] == "frontier-exceeded")
    report = {
        "instrument": "exp113-partial-decode", "phase": "evidence", "card": CARD,
        "cap": FRONTIER_CAP,
        "copy_fidelity": {"boards": len(fidelity), "identical": sum(1 for row in fidelity
                                                                   if row["same_score"] and row["same_board"]),
                          "rows": fidelity},
        "partial": {"boards": len(partial_rows), "frontier_exceeded": exceeded,
                    "widest_terminated": max([row["frontier"] for row in partial_rows
                                              if row["outcome"] == "terminated"], default=None),
                    "rows": partial_rows},
        "full": {"boards": len(full_rows), "frontier_exceeded": sum(1 for row in full_rows
                                                                   if row["outcome"] == "frontier-exceeded"),
                 "widest": max(row["frontier"] for row in full_rows),
                 "rows": full_rows},
        "note": "the committed algorithm, with its own admissible bound, on real census boards; the cap turns an "
                "unbounded frontier into a recorded refusal instead of a job-killing allocation",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"evidence: partial exceeded cap on {exceeded}/{len(partial_rows)} boards; full worst frontier "
        f"{report['full']['widest']}")
    say(f"report {path.as_posix()}")


def reconcile(output, declared_ceiling):
    """Classify every census row as decoded or undecodable-with-reason, then re-run the decode over what decodes."""
    import torch
    prev.base.single_thread(torch)
    started = time.monotonic()
    store = census.open_census()
    total = census.BOARDS
    rows, unlabelled, unsupported, undecodable = [], [], [], []
    bounded = 0
    widest = 0
    for index in range(total):
        known = np.asarray(store["known"][index], dtype=bool)
        labelled = int(np.count_nonzero(known))
        if labelled == 0:
            # Proved boundary, executed in the evidence phase: the objective is identically zero, every supported
            # board is co-optimal (34,507 profiles at the end of the DP), and the metric weights the row 0/0.
            unlabelled.append({"row": index, "group": int(store["group"][index]),
                               "view": int(store["view"][index]), "client": str(store["client"][index]),
                               "reason": "no-labelled-cells",
                               "detail": "objective identically zero; 34,507 co-optimal supported boards; "
                                         "the per-cell metric has no cell to score"})
            continue
        margin, _ = margins(store, index)
        if labelled == CELLS:
            _, board, _, _ = decode_exact(margin)
            board = np.asarray(board, dtype=bool)
        else:
            result = decode_partial(margin, known)
            if result["status"] != "decoded":
                undecodable.append({"row": index, "group": int(store["group"][index]),
                                    "view": int(store["view"][index]), "known": labelled,
                                    "reason": result["reason"], "detail": result.get("detail", "")})
                continue
            board = result["board"]
            bounded += 1
            widest = max(widest, result["widest"])
        labels = np.asarray(store["labels"][index], dtype=bool)
        wrong = int(np.sum((board != labels) & known))
        supported = bool(store["truth_supported"][index])
        rows.append({"group": int(store["group"][index]), "view": int(store["view"][index]),
                     "client": str(store["client"][index]), "wrong_after": wrong, "known": labelled,
                     "exact": bool(wrong == 0), "truth_supported": supported})
        if not supported:
            unsupported.append(index)
        if (index + 1) % 512 == 0:
            say(f"reconciled {index + 1}/{total} rows")

    scored = [row for row in rows if row["truth_supported"]]
    interval = census.clustered(scored, census.CENSUS_GROUPS)
    half = (interval["upper"] - interval["lower"]) / 2
    moved = {"lower": interval["lower"] - PREV_LOWER, "upper": interval["upper"] - PREV_UPPER,
             "point": interval["point"] - 0.000953568}
    say(f"reconciled: {total} rows = {len(rows)} decoded ({len(scored)} scored, {len(unsupported)} decoded with an "
        f"unsupported truth) + {len(unlabelled)} no-labelled-cells + {len(undecodable)} other undecodable")
    report = {
        "instrument": "exp113-partial-decode", "phase": "reconcile", "card": CARD,
        "model": str(MODEL.relative_to(ROOT)).replace("\\", "/"),
        "reconciliation": {
            "rows_total": total,
            "decoded_full_mask": len(rows) - bounded,
            "decoded_bounded_partial": bounded,
            "decoded_with_unsupported_truth": len(unsupported),
            "undecodable_no_labelled_cells": len(unlabelled),
            "undecodable_other": len(undecodable),
            "unexplained": total - len(rows) - len(unlabelled) - len(undecodable),
            "scored_boards": len(scored),
        },
        "decoded_error": (sum(row["wrong_after"] for row in scored) / sum(row["known"] for row in scored)),
        "decoded_exact_boards": sum(1 for row in scored if row["exact"]),
        "interval": interval,
        "variance": {"half_width": half, "previous_half_width": 0.00010597544283124895,
                     "changed_from_exp112": moved},
        "widest_frontier": widest,
        "undecodable_rows": (unlabelled[:5] + undecodable[:5]),
        "undecodable_reasons": {"no-labelled-cells": len(unlabelled), "other": len(undecodable)},
        "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"interval {interval['point']:.9f} [{interval['lower']:.9f}, {interval['upper']:.9f}] over "
        f"{interval['clusters']} states / {interval['boards']} boards")
    say(f"report {path.as_posix()}")


model_global = None


def main():
    global model_global
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("evidence", "reconcile"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=2800)
    args = parser.parse_args()
    require_bounded_job()
    model_global = load_model()
    if args.phase == "evidence":
        evidence(args.output)
        return
    reconcile(args.output, args.declared_ceiling)


if __name__ == "__main__":
    main()
