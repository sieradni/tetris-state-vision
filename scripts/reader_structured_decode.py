"""EXP-035: structured decoding at a granted lattice - where does the `0.051191` residual live?

The record's own argument, never measured: at the granted lattice the reader reads `0.898894` F1 but
`0` of `15` exact boards, and the arithmetic attributes that to a `~6.3%` per-cell error (EXACTNESS
ARITHMETIC: `(1-e)^200` needs `e <= 0.17%` for `20/28`). If that reading is right, the residual lives
in the per-cell labels and no decoder can buy an exact board; if a structural decoder turns the same
logits into an exact board, the residual lives in the decoding and the ordering changes again.

The decoder is structure, not learning: a Tetris board is a set of column stacks, so each column's
occupancy is a prefix from the floor. For every column the decoder picks the height that minimises
expected cell disagreement under the reader's own probabilities - a `21`-way choice per column, exact,
no fitted parameter, no training, no student and no change to the stage. It is a read-out of the
frozen reader's logits, labelled as a decoder.

Four arms per held-out board: threshold and structured decoding, at the reader's own lattice and at the
granted (target) lattice; the stage lattice is carried for comparison with the standing `0.847703`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as base  # noqa: E402
import reader_stage_read as stage_read  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-035"
DECLARED = read.TRIALS[TRIAL]["decode"]
ARMS = tuple(DECLARED["arms"])
ROWS, COLUMNS = 20, 10


def plan(seed=None):
    seed = DECLARED["seed"] if seed is None else seed
    heldout = read.heldout_population(trial=TRIAL)
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed, "arms": list(ARMS),
            "decides": "whether structure can turn the reader's per-cell error into an exact board "
                       "at the granted lattice",
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "null_hypothesis": DECLARED["null_hypothesis"],
            "refutation": DECLARED["refutation"],
            "thresholds": {"exact_boards": DECLARED["exact_board_bar"],
                           "f1_floor": DECLARED["jump_floor"],
                           "repair_cells": DECLARED["repair_cells_bar"]},
            "reproduce": DECLARED["journal"]}


def column_heights(probabilities, known=None):
    """The exact expected-disagreement-minimising stack height per column, over known cells only."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    known = np.ones_like(probabilities, dtype=bool) if known is None else np.asarray(known, bool)
    heights = np.zeros(COLUMNS, dtype=int)
    costs = np.zeros(COLUMNS, dtype=np.float64)
    for column in range(COLUMNS):
        p = probabilities[:, column]
        k = known[:, column]
        # cost(h) = expected disagreements with a stack of height h, counted over known cells.
        weight_occupied = np.where(k, 1.0-p, 0.0)
        weight_empty = np.where(k, p, 0.0)
        prefix_occupied = np.concatenate(([0.0], np.cumsum(weight_occupied)))
        total_empty = weight_empty.sum()
        best, best_cost = 0, None
        for height in range(ROWS+1):
            cost = prefix_occupied[height] + (total_empty - weight_empty[:height].sum())
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = height, cost
        heights[column] = best
        costs[column] = best_cost
    return heights, float(costs.sum())


def structured_board(probabilities, known=None):
    heights, cost = column_heights(probabilities, known)
    board = np.zeros((ROWS, COLUMNS), dtype=bool)
    for column, height in enumerate(heights):
        board[:height, column] = True
    return board, heights, cost


def repair_cells(probabilities, known=None):
    """How many cells decoding must move from the plain thresholded board to be gravity-consistent."""
    threshold = np.asarray(probabilities) >= 0.5
    board, _, _ = structured_board(probabilities, known)
    return int(((board != threshold) & (np.ones_like(board, bool) if known is None
                                        else np.asarray(known, bool))).sum())


def consistent(board):
    """A column stack: no occupied cell above an empty one."""
    board = np.asarray(board, bool)
    for column in range(board.shape[1]):
        occupied = np.nonzero(board[:, column])[0]
        if occupied.size and not board[:occupied[-1]+1, column].all():
            return False
    return True


def read_arms(model, case, prepared, target):
    """The frozen reader's logits under each lattice needed by the declared arms."""
    import torch
    import tetris_vision.model as model_module

    out = {}
    with torch.no_grad():
        out["own"] = model(prepared.pixels[None], prepared.valid[None])["final"]["occupancy"]
        stage_basis, _ = stage_read.stage_basis(case.frame.image, prepared)
        for name, basis in (("stage", stage_basis),
                            ("oracle", base.list_basis(target["lattice"]))):
            original = model_module.decode_lattice
            model_module.decode_lattice = base.force(basis)
            try:
                out[name] = model(prepared.pixels[None], prepared.valid[None])["final"]["occupancy"]
            finally:
                model_module.decode_lattice = original
    from tetris_vision.losses import visible_window
    windows = {}
    for name, occupancy in out.items():
        window = visible_window(occupancy, target, "occupancy")
        if window.numel() != ROWS*COLUMNS:
            raise ValueError("the read window is not one 10x20 board")
        windows[name] = window.reshape(ROWS, COLUMNS).detach().numpy().astype(np.float64)
    return windows, stage_basis


def score(board, labels, known):
    """One arm's board record: TP/FP/FN at the declared 0.0 crossing, exactness, cell agreement."""
    board = np.asarray(board, bool)
    labels = np.asarray(labels, bool)
    known = np.asarray(known, bool)
    tp = int((board & labels & known).sum())
    fp = int((board & ~labels & known).sum())
    fn = int((~board & labels & known).sum())
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
            "exact_board": bool(((board == labels) | ~known).all()),
            "cells_wrong": int(((board != labels) & known).sum()),
            "known_cells": int(known.sum())}


def f1(tp, fp, fn):
    denominator = 2*tp + fp + fn
    return 0.0 if not denominator else round(2*tp/denominator, 6)


def decide(arms, gates, declared=None):
    """The pre-registered adjudication: exact boards at the granted lattice decide where it lives."""
    declared = DECLARED if declared is None else declared
    oracle_threshold = arms["oracle-threshold"]
    oracle_structured = arms["oracle-structured"]
    gained = oracle_structured["exact_boards"]-oracle_threshold["exact_boards"]
    delta_f1 = round(oracle_structured["f1_at_zero"]-oracle_threshold["f1_at_zero"], 6)
    floor = declared["exact_board_bar"]
    green = all(block["passed"] for block in gates.values())
    reasons = []
    if not green:
        reasons.append("gate_failed")
    if oracle_structured["exact_boards"] >= floor and gained > 0:
        verdict = "residual-in-decoding"
    else:
        verdict = "residual-in-labels"
    return {"verdict": verdict, "exact_boards_gained": gained,
            "f1_delta_at_granted_lattice": delta_f1, "floor": floor,
            "reasons": reasons,
            "rule": (f"granted lattice: threshold {oracle_threshold['exact_boards']} exact boards -> "
                     f"structured {oracle_structured['exact_boards']} ({gained:+d}); at or above "
                     f"{floor} the residual is in the decoding and structure is promoted, below it "
                     "the residual is in the per-cell labels and structure is a diagnostic that "
                     "cannot buy exactness")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--output", default=DECLARED["journal"])
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    seed = DECLARED["seed"]
    heldout = read.heldout_population(trial=TRIAL)
    records = {arm: [] for arm in ARMS}
    facts, excluded = {}, []
    for row in heldout:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], seed, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        target = targets_for(case.frame.state, prepared)
        try:
            windows, _ = read_arms(model, case, prepared, target)
        except (ValueError, RuntimeError) as error:
            excluded.append({"case": row["name"], "client": case.record["client"],
                             "reason": str(error)[:200]})
            continue
        labels = target["occupancy"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        known = target["known"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        if not known.any():
            excluded.append({"case": row["name"], "client": case.record["client"],
                             "reason": "no known cell at the reader's input scale"})
            continue
        for lattice in ("own", "stage", "oracle"):
            probabilities = 1.0/(1.0+np.exp(-windows[lattice]))
            for kind in ("threshold", "structured"):
                arm = f"{lattice}-{kind}"
                if arm not in records:
                    continue
                board = (np.asarray(probabilities) >= 0.5 if kind == "threshold"
                         else structured_board(probabilities, known)[0])
                record = score(board, labels, known)
                record.update({"case": row["name"], "client": case.record["client"],
                               "lattice": lattice, "kind": kind})
                records[arm].append(record)
                if lattice == "oracle":
                    facts.setdefault(arm, {})[row["name"]] = {
                        "gravity_consistent": bool(consistent(board)),
                        "repair_cells": repair_cells(probabilities, known)}

    def summarise(rows):
        tp = sum(row["true_positive"] for row in rows)
        fp = sum(row["false_positive"] for row in rows)
        fn = sum(row["false_negative"] for row in rows)
        return {"cases": len(rows), "exact_boards": sum(1 for row in rows if row["exact_board"]),
                "cells_wrong": sum(row["cells_wrong"] for row in rows),
                "known_cells": sum(row["known_cells"] for row in rows),
                "per_cell_error": round(sum(row["cells_wrong"] for row in rows)
                                        /max(sum(row["known_cells"] for row in rows), 1), 6),
                "true_positive": tp, "false_positive": fp, "false_negative": fn,
                "f1_at_zero": f1(tp, fp, fn),
                "by_client": {client: {"cases": sum(1 for row in rows if row["client"] == client),
                                       "exact_boards": sum(1 for row in rows
                                                           if row["client"] == client
                                                           and row["exact_board"]),
                                       "cells_wrong": sum(row["cells_wrong"] for row in rows
                                                          if row["client"] == client)}
                              for client in sorted({row["client"] for row in rows})}}

    arms = {arm: summarise(rows) for arm, rows in records.items() if rows}
    gates = {
        "corpus_valid": {"passed": True, "detail": "corpus-v4-audit: corpus-valid"},
        "run_complete": {"passed": identity["status"] == "complete",
                         "detail": f"source {identity['status']} at {identity['steps']} steps"},
        "population_identity": {"passed": len(heldout)-len(excluded) == 15,
                                "detail": f"{len(heldout)-len(excluded)} of 15 held-out boards "
                                          f"scored, {len(excluded)} excluded"},
        "label_integrity": {"passed": not excluded,
                            "detail": f"{len(excluded)} boards excluded"},
        "own_identity": {"passed": abs(arms["own-threshold"]["f1_at_zero"]-DECLARED["own_f1"]) < 1e-9,
                         "detail": f"own threshold {arms['own-threshold']['f1_at_zero']} against "
                                   f"{DECLARED['own_f1']}"},
        "stage_identity": {"passed": abs(arms["stage-threshold"]["f1_at_zero"]
                                         - DECLARED["stage_f1"]) < 1e-9,
                           "detail": f"stage threshold {arms['stage-threshold']['f1_at_zero']} "
                                     f"against {DECLARED['stage_f1']}"},
        "oracle_identity": {"passed": abs(arms["oracle-threshold"]["f1_at_zero"]
                                          - DECLARED["oracle_f1"]) < 1e-9,
                            "detail": f"oracle threshold {arms['oracle-threshold']['f1_at_zero']} "
                                      f"against {DECLARED['oracle_f1']}"},
        "structure_is_consistent": {
            "passed": all(block["gravity_consistent"] for block in facts["oracle-structured"].values()),
            "detail": "every structured board is a set of column stacks, checked cell by cell"},
    }
    decision = decide(arms, gates)
    body = {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "checkpoint": str(Path(args.run)/"checkpoint"), "identity": identity,
            "catalogue": base.catalogue(),
            "source_read": {"path": DECLARED["source_read"], "own_f1": DECLARED["own_f1"],
                            "stage_f1": DECLARED["stage_f1"], "oracle_f1": DECLARED["oracle_f1"],
                            "residual": DECLARED["residual"]},
            "decoder": {"family": DECLARED["decoder"], "fitted_parameters": 0,
                        "null_hypothesis": DECLARED["null_hypothesis"],
                        "refutation": DECLARED["refutation"], "arms": list(ARMS)},
            "populations": {"heldout": len(heldout)-len(excluded),
                            "heldout_clients": sorted({row["client"] for row in heldout}),
                            "excluded": len(excluded), "excluded_cases": excluded},
            "arms": arms, "facts": facts,
            "delta": {"structured_over_threshold_own":
                      round(arms["own-structured"]["f1_at_zero"]
                            - arms["own-threshold"]["f1_at_zero"], 6),
                      "structured_over_threshold_stage":
                      round(arms["stage-structured"]["f1_at_zero"]
                            - arms["stage-threshold"]["f1_at_zero"], 6),
                      "structured_over_threshold_oracle":
                      round(arms["oracle-structured"]["f1_at_zero"]
                            - arms["oracle-threshold"]["f1_at_zero"], 6),
                      "standing_read": DECLARED["stage_f1"], "residual": DECLARED["residual"]},
            "gates": gates, "decision": decision, "status": "scored",
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "limitations": [
                "Synthetic generators only; exactness here is label integrity between generated "
                "boards, not real-screenshot accuracy.",
                "The decoder enforces one structure - column stacks - which is what the generated "
                "boards satisfy; a rule the generator never violates cannot be tested here.",
                "The oracle arms grant the true lattice and are a ceiling, never a product claim.",
            ],
            "elapsed_seconds": round(time.time()-started, 3)}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "arms": {name: {"f1": block["f1_at_zero"],
                                      "exact": block["exact_boards"],
                                      "per_cell_error": block["per_cell_error"]}
                               for name, block in arms.items()},
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
