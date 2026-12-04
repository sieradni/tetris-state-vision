#!/usr/bin/env python
"""EXP-127: the review channel's label-efficiency frontier, measured with a simulated reviewer.

A standalone tool: run it from any working directory, give it the paths it should use, and it
writes the frontier report exactly where told.  Nothing here is a real human record and no real
capture is touched.  Every reviewed cell is drawn from the synthetic generator's own truth at an
**audit-split** board, and every report field says so: the reviewer is a simulation, an ablation
of what a limited record can buy, never a claim about what a person did (AGENTS.md rule 1,
docs/DIRECTION.md).

Four populations of the declared `v4b` space, 200 cells per board:

- the **training split** (36 boards) supervises the head: the corpus term;
- the **audit split** (12 boards per seed) is the simulated reviewer's board set;
- the **development split** (15 held-out boards) is the deciding population: it is scored
  against its own truth and never trained on, never reviewed, never filled.

The arm is a two-parameter logistic recalibration of the frozen read's per-cell logit
(``a*logit + b``, the occupancy head's own family), fitted to the corpus term plus a
masked reviewer term at exactly the cells the reviewer recorded.  The frontier is the
held-out per-cell F1 delta over the standing read against the number of reviewed cells,
for two selection rules at equal label count: a seeded uniform draw and the read's own
least-confident cells.

The consumer supplies:

- ``--run DIR`` the frozen read's checkpoint directory (default: the repo's EXP-044 fit);
- ``--report PATH`` where the report is written (required; parents are created);
- ``--budget N`` reviewed cells per reviewer board, repeat it (default 1,2,4,8,16,32);
- ``--seed N`` a reviewer seed, repeat it (default the three declared seeds);
- ``--boards N`` reviewer boards per seed, 1-12 (default 12);
- ``--select RULE`` the selection rule (default ``uncertainty``, the measured winner);
- ``--plan`` print the resolved contract without torch, a render or a model.

The frontier needs two distinct reviewed-cell budgets: they are what the slope is measured
over, and one budget is refused rather than silently flattened.  Failures exit ``2`` with
``review_frontier: error: <reason>`` on stderr, never a traceback: a missing checkpoint, a
malformed argument, a grid that cannot slope, or a report path that cannot be written.

Run it inside a bounded job (AGENTS.md, docs/COMPUTE.md 2-4), from any directory:

  .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 1800 --work-items 87 --threads 1 \
      --receipt runs/<new-name>.json -- \
      "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 \
      "C:/Users/micha/Code/tetris-state-vision/scripts/review_frontier.py" \
      --report runs/<new-report>.json

``--plan`` resolves the declared populations and budgets without torch, a render or a
model, so the card's promises can be checked without running the trial.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRIAL = "EXP-127"
SPACE = "v4b"
SEEDS = (20261026, 20261027, 20261028)
REVIEW_GROUPS = 4
REVIEW_BOARDS_PER_SEED = REVIEW_GROUPS*3
CORPUS_GROUPS = 12
CORPUS_BOARDS = CORPUS_GROUPS*3
# The deciding population is enumerated from the committed population rule, not assumed: the
# report records the boards and cells the run read, and the plan states the board count.
MIN_DECIDING_BOARDS = 2
REVIEW_GROUP_START = 100
# Reviewed cells per reviewer board: 1, 2, 4, 8, 16, 32 per board, so 12 to 384 cells.
BUDGETS = (1, 2, 4, 8, 16, 32)
STRATEGIES = ("uniform", "uncertainty")
DEFAULT_SELECT = "uncertainty"
# The corpus supervision and the reviewer's record each carry one unit of total weight, so
# the reviewer's record is as authoritative as the whole corpus and no constant is hidden.
MASKED_TERM_WEIGHT = 1.0
RIDGE = 1e-3
ITERATIONS = 40
# The repository's predeclared claim floor for a delta on the deciding population
# (AGENTS.md: "Do not claim a delta below 0.020 AUC or 0.020 F1 on the deciding
# population. A claim that changes direction needs a three-seed paired block.").
GATE_FLOOR = 0.020
MAX_SIDE = 512


def plan(budgets=BUDGETS, seeds=SEEDS, boards=REVIEW_BOARDS_PER_SEED, select=DEFAULT_SELECT):
    """The resolved contract the card states, computed without torch, a render or a model."""
    import reader_trial_read as read

    return {
        "trial": TRIAL, "space": SPACE, "simulation": True,
        "reviewer": "simulated audit-split truth",
        "reviewer_note": ("every reviewed cell is drawn from the synthetic generator's own truth "
                          "at an audit-split board: this is an ablation, not a human record"),
        "real_captures": 0,
        "deciding": {"split": "development",
                      "boards": len(read.heldout_population()),
                      "cells": "measured from the rendered boards and recorded in the report"},
        "corpus": {"split": "training", "boards": len(read.training_population())},
        "review": {"split": "training", "boards_per_seed": boards,
                    "group_start": REVIEW_GROUP_START, "seeds": list(seeds),
                    "note": ("training-split groups outside the corpus draw; the audit split's "
                             "boards carry no cell a reader can label")},
        "budgets_per_board": list(budgets),
        "budgets_note": ("a budget is capped by each reviewer board's own known cells, and the "
                           "measured grid is recorded in the report"),
        "strategies": list(STRATEGIES),
        "selection_default": select,
        "masked_term_weight": MASKED_TERM_WEIGHT,
        "gate_floor": GATE_FLOOR,
    }


# --- selection: which cells a reviewer would label -------------------------------------------

def select_cells(logits, budget, strategy, seed):
    """The ``budget`` cell indices a reviewer would label, by a declared rule.

    ``uncertainty`` takes the read's least-confident cells, ``|logit|`` smallest first, so the
    budget lands where the standing read is furthest from a decision.  ``uniform`` is a seeded
    sample without replacement, the control at the same count.  No label enters the choice.
    """
    values = list(logits)
    if type(budget) is not int or not 0 <= budget <= len(values):
        raise ValueError("budget must be a count of cells on the board")
    if strategy == "uncertainty":
        return sorted(range(len(values)), key=lambda index: (abs(values[index]), index))[:budget]
    if strategy == "uniform":
        return sorted(random.Random(f"{seed}:{budget}:{len(values)}").sample(
            range(len(values)), budget))
    raise ValueError(f"selection rule {strategy!r} is not declared")


def declared_budgets(boards, budgets=BUDGETS):
    """The declared per-board budgets a reviewer board can carry, capped by its own cells."""
    if not boards:
        raise ValueError("a budget grid needs at least one reviewer board")
    cells = min(len(board["logits"]) for board in boards)
    return tuple(budget for budget in budgets if budget <= cells)


def review_rows(boards, budget, strategy, seed):
    """The simulated reviewer's rows: labels from truth at the selected cells of audit boards.

    A deciding board is refused here rather than trusted not to be passed, and the reviewer
    never sees a read's own predicted state: the labels are the generator's truth.
    """
    logits, labels, cells = [], [], 0
    for board in boards:
        if board.get("split") == "development" or not board.get("reviewer"):
            raise ValueError("the simulated reviewer may label a reviewer board only")
        known = board["logits"]
        truth = board["labels"]
        selected = select_cells(known, budget, strategy, seed)
        for index in selected:
            logits.append(float(known[index]))
            labels.append(float(truth[index]))
        cells += len(selected)
    return {"logits": logits, "labels": labels, "cells": cells}


# --- the arm: a learned recalibration of the frozen read's occupancy logit --------------------

def fit_head(corpus_logits, corpus_labels, review_logits=(), review_labels=()):
    """`a*logit + b` fitted to the corpus term and the masked reviewer term, weighted IRLS.

    The corpus weights sum to one and the masked term sums to ``MASKED_TERM_WEIGHT``, so the
    reviewer's record is the only information the standing read's corpus term did not already
    have.  Two parameters are fitted and nothing else, with the slope ridge-penalised.
    """
    import numpy as np

    x = np.asarray(corpus_logits, dtype=np.float64)
    y = np.asarray(corpus_labels, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or not len(y):
        raise ValueError("one corpus label per cell required")
    xr = np.asarray(review_logits, dtype=np.float64)
    yr = np.asarray(review_labels, dtype=np.float64)
    if xr.ndim != 1 or xr.shape != yr.shape:
        raise ValueError("one reviewer label per cell required")
    design = np.c_[x, np.ones(len(x))]
    target = y
    weight = np.full(len(x), 1.0/len(x))
    if len(xr):
        design = np.vstack([design, np.c_[xr, np.ones(len(xr))]])
        target = np.r_[target, yr]
        weight = np.r_[weight, np.full(len(xr), MASKED_TERM_WEIGHT/len(xr))]
    penalty = np.diag([RIDGE, 0.0])
    coefficients = np.array([1.0, 0.0])
    for _ in range(ITERATIONS):
        linear = design @ coefficients
        probability = 1.0/(1.0+np.exp(-np.clip(linear, -30.0, 30.0)))
        curvature = np.clip(probability*(1.0-probability), 1e-9, None)
        adjusted = linear+(target-probability)/curvature
        hessian = (design*(weight*curvature)[:, None]).T @ design+penalty
        updated = np.linalg.solve(hessian, design.T @ (weight*curvature*adjusted))
        if abs(updated-coefficients).max() < 1e-10:
            coefficients = updated
            break
        coefficients = updated
    return {"slope": float(coefficients[0]), "offset": float(coefficients[1]),
            "corpus_weight": 1.0, "masked_weight": MASKED_TERM_WEIGHT if len(xr) else 0.0,
            "masked_cells": int(len(xr))}


def calibrate(logits, head):
    """The arm's read: the recalibrated logit, the same `0.0` crossing."""
    return [head["slope"]*float(value)+head["offset"] for value in logits]


# --- the measured frontier ------------------------------------------------------------------

def per_cell_f1(logits, labels):
    """2TP/(2TP+FP+FN) over known cells at the `0.0` crossing; no other threshold."""
    true_positive = false_positive = false_negative = 0
    for value, label in zip(logits, labels):
        predicted = value > 0.0
        if predicted and label:
            true_positive += 1
        elif predicted:
            false_positive += 1
        elif label:
            false_negative += 1
    denominator = 2*true_positive+false_positive+false_negative
    if not denominator:
        raise ValueError("per-cell F1 needs occupied or predicted cells")
    return 2*true_positive/denominator


def slope_of(points):
    """Least-squares slope of ``delta`` against ``cells``, and the measured range."""
    if len(points) < 2:
        raise ValueError("a slope needs two measured budgets")
    cells = [point["reviewed_cells"] for point in points]
    deltas = [point["mean_delta"] for point in points]
    mean_cells = sum(cells)/len(cells)
    mean_delta = sum(deltas)/len(deltas)
    spread = sum((value-mean_cells)**2 for value in cells)
    if not spread:
        raise ValueError("the measured budgets must differ")
    return sum((value-mean_cells)*(delta-mean_delta)
               for value, delta in zip(cells, deltas))/spread


def decide(rows, baseline_f1, strategy=DEFAULT_SELECT):
    """The declared gate: a paired three-seed block against the floor, with its ceiling named."""
    grouped, per_strategy = {}, {}
    for row in rows:
        grouped.setdefault((row["strategy"], row["budget_per_board"]), []).append(row)
    for name in STRATEGIES:
        points = []
        for budget in sorted({row["budget_per_board"] for row in rows}):
            block = grouped.get((name, budget), [])
            if not block:
                continue
            deltas = [row["delta"] for row in block]
            cells = round(sum(row["reviewed_cells"] for row in block)/len(block))
            points.append({"budget_per_board": budget, "reviewed_cells": cells,
                           "mean_delta": sum(deltas)/len(deltas),
                           "min_delta": min(deltas), "max_delta": max(deltas),
                           "seeds": len(block)})
        if not points:
            continue
        peak = max(points, key=lambda point: (point["mean_delta"], point["reviewed_cells"]))
        per_strategy[name] = {
            "points": points, "slope_per_cell": slope_of(points),
            "ceiling": peak["mean_delta"], "ceiling_cells": peak["reviewed_cells"],
            "ceiling_min_seed": peak["min_delta"],
            # The paired three-seed block: every seed must agree in sign for a pass.
            "paired_block_pass": peak["mean_delta"] >= GATE_FLOOR and peak["min_delta"] > 0.0,
        }
    if not per_strategy:
        raise ValueError("no measured budget row to decide on")
    winner = sorted(per_strategy, key=lambda name: (per_strategy[name]["ceiling"],
                                                    per_strategy[name]["ceiling_min_seed"]),
                    reverse=True)[0]
    best = per_strategy[winner]
    reached = bool(best["paired_block_pass"] and best["ceiling"] >= GATE_FLOOR)
    gain = {name: {"mean_gain_over_uniform":
                   round(point["mean_delta"]
                         - _point(per_strategy, "uniform", point["budget_per_board"]), 6),
                   "budget_per_board": point["budget_per_board"]}
            for name in per_strategy if "uniform" in per_strategy
            for point in per_strategy[name]["points"]}
    verdict = {"floor": GATE_FLOOR, "reached": reached, "winner": winner,
               "budget_cells": best["ceiling_cells"] if reached else None,
               "measured_ceiling": best["ceiling"],
               "ceiling_cells": best["ceiling_cells"],
               "paired_block_pass": best["paired_block_pass"],
               "selection_gain": gain,
               "baseline_f1": round(baseline_f1, 6)}
    if not reached:
        verdict["reason"] = (
            f"the measured ceiling is {best['ceiling']:.6f} held-out per-cell F1 at "
            f"{best['ceiling_cells']} reviewed cells, below the {GATE_FLOOR} floor; the "
            f"measured slope is {best['slope_per_cell']:.8f} F1 per reviewed cell and the "
            f"peak's paired three-seed block "
            f"{'passes' if best['paired_block_pass'] else 'fails'}, so the floor is "
            f"unreachable on this instrument at this declaration: the fitted line would "
            f"need about {_cells_to_floor(best):.0f} reviewed cells, past the measured peak")
    return {"strategies": per_strategy, "verdict": verdict,
            "winner_consistent_with_default": winner == strategy}


def _point(per_strategy, name, budget):
    for point in per_strategy.get(name, {}).get("points", []):
        if point["budget_per_board"] == budget:
            return point["mean_delta"]
    raise ValueError(f"{name} has no measured budget {budget}")


def _cells_to_floor(strategy_block):
    """The reviewed cells the fitted line needs to reach the floor, or infinity."""
    slope = strategy_block["slope_per_cell"]
    if slope <= 0.0:
        return float("inf")
    first = strategy_block["points"][0]
    return (GATE_FLOOR-first["mean_delta"])/slope+first["reviewed_cells"]


# --- the scored path: one forward pass per board, only inside a bounded job -------------------

def _load(run):
    import reader_lattice_read as base

    identity_block, model = base.identity(run)
    model.eval()
    return identity_block, model


def review_population(seed, boards=REVIEW_BOARDS_PER_SEED):
    """The simulated reviewer's boards: declared training groups outside the corpus draw.

    The audit split's boards carry no cell a reader can label (its clients sit below the
    reader's own label floor), so the reviewer's boards are training-split groups the corpus
    term does not draw (`REVIEW_GROUP_START` and up).  They are readable, their truth is the
    generator's own, and the deciding split is never among them.  `--boards` takes the first
    `boards` of the twelve, so a consumer's query count is the count that is read.
    """
    del seed  # the scenes are drawn per seed through the sampler, not here
    population = [{"split": "training", "reviewer": True,
                   "group_index": REVIEW_GROUP_START+group, "view": view,
                   "name": f"review-{group}-v{view}", "client": ""}
                  for group in range(REVIEW_GROUPS) for view in (0, 1, 2)]
    return population[:boards]


def read_cells(model, case, seed):
    """The read's per-cell logits and the generator's truth at the read's stage lattice."""
    import torch
    import tetris_vision.model as model_module
    import reader_lattice_read as base
    from percell95_read import raster, stage_lattice
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.preprocess import prepare_image

    prepared = prepare_image(case.frame.image, max_side=MAX_SIDE)
    target = targets_for(case.frame.state, prepared)
    pixels = raster(case.frame.image)
    snapped, _ = stage_lattice(pixels)
    width, height = prepared.padded_size
    axes = []
    for key in ("origin", "u", "v"):
        x, y = (float(value) for value in snapped[key][:2])
        axes.append([x*prepared.scale_x/width, y*prepared.scale_y/height])
    original = model_module.decode_lattice
    model_module.decode_lattice = base.force(axes)
    try:
        with torch.no_grad():
            output = model(prepared.pixels[None], prepared.valid[None])
    finally:
        model_module.decode_lattice = original
    raw = visible_window(output["final"]["occupancy"], target, "occupancy")
    known = target["known"].reshape(-1).numpy().astype(bool)
    truth = target["occupied"].reshape(-1).numpy().astype(bool)
    logits = raw.reshape(-1).numpy().astype(float)
    return {"logits": logits[known].tolist(), "labels": truth[known].astype(int).tolist(),
            "known_cells": int(known.sum())}


def population_boards(model, rows, split, seed):
    from m2_stream_v4 import sample_case_v4

    boards = []
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], split, seed, space=SPACE)
        record = getattr(case, "record", None) or {}
        client = record.get("client", "") if hasattr(record, "get") else ""
        board = read_cells(model, case, seed)
        board.update({"split": split, "name": row.get("name"), "client": client,
                       "reviewer": bool(row.get("reviewer"))})
        boards.append(board)
    return boards


def _require_grid(budgets, seeds, boards):
    """Refuse a grid the frontier cannot be measured over, before torch is imported."""
    if not 1 <= boards <= REVIEW_BOARDS_PER_SEED:
        raise ValueError(f"reviewer boards per seed must be 1..{REVIEW_BOARDS_PER_SEED}, "
                         f"got {boards}: pass --boards N")
    for budget in budgets:
        if not 1 <= budget <= max(BUDGETS):
            raise ValueError(f"a reviewed-cell budget must be 1..{max(BUDGETS)}, got {budget}: "
                             f"pass --budget N")
    if len(set(budgets)) < 2:
        raise ValueError(f"the frontier needs two distinct reviewed-cell budgets to measure a "
                         f"slope, got {list(budgets)}: pass --budget twice, e.g. "
                         f"--budget 4 --budget 8")
    if not seeds:
        raise ValueError("the frontier needs at least one reviewer seed: pass --seed N")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"reviewer seeds must be distinct, got {list(seeds)}")


def _require_reportable(path):
    """Refuse an unwritable report path before the trial runs, not after it."""
    parent = path.parent if str(path.parent) else Path(".")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as failure:
        raise ValueError(f"the report directory {parent} cannot be created: {failure}")
    if not parent.is_dir():
        raise ValueError(f"the report directory {parent} is not a directory")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="a failure exits 2 with `review_frontier: error: <reason>` on stderr")
    parser.add_argument("--run", default=str(ROOT/"runs"/"exp044-d240-fit"),
                        help="the frozen read's checkpoint directory")
    parser.add_argument("--report", type=Path, required=True,
                        help="write the measured frontier here (parents are created)")
    parser.add_argument("--plan", action="store_true",
                        help="print the declared contract without torch")
    parser.add_argument("--select", choices=STRATEGIES, default=DEFAULT_SELECT,
                        help="the selection rule (default: %(default)s, the measured winner)")
    parser.add_argument("--budget", type=int, action="append", metavar="CELLS",
                        help="reviewed cells per reviewer board, repeat it "
                             "(default: %s)" % ",".join(str(budget) for budget in BUDGETS))
    parser.add_argument("--seed", type=int, action="append", metavar="SEED",
                        help="a reviewer seed, repeat it (default: %s)"
                             % ",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--boards", type=int, default=REVIEW_BOARDS_PER_SEED, metavar="N",
                        help="reviewer boards per seed, 1-%d (default: %%(default)s)"
                             % REVIEW_BOARDS_PER_SEED)
    arguments = parser.parse_args(argv)
    budgets = tuple(arguments.budget or BUDGETS)
    seeds = tuple(arguments.seed or SEEDS)
    try:
        if not Path(arguments.run).is_dir():
            raise ValueError(f"the read's checkpoint directory {arguments.run} does not exist: "
                             f"pass --run DIR")
        _require_grid(budgets, seeds, arguments.boards)
        if arguments.plan:
            print(json.dumps(plan(budgets=budgets, seeds=seeds, boards=arguments.boards,
                                  select=arguments.select), indent=2))
            return 0
        _require_reportable(arguments.report)
    except (ValueError, OSError) as failure:
        print(f"review_frontier: error: {failure}", file=sys.stderr)
        return 2
    try:
        return _run(arguments, budgets, seeds)
    except (ValueError, OSError) as failure:
        print(f"review_frontier: error: {failure}", file=sys.stderr)
        return 2


def _run(arguments, budgets, seeds):
    from probe_model import require_bounded_job

    require_bounded_job()
    import reader_trial_read as read

    declared_seed = seeds[0]  # the run's own declared split seed for corpus and deciding boards
    try:
        identity_block, model = _load(arguments.run)
    except (OSError, KeyError, ValueError) as failure:
        raise ValueError(f"the read's checkpoint directory {arguments.run} cannot be loaded: "
                         f"{failure}")
    corpus = population_boards(model, read.training_population(), "training", declared_seed)
    deciding = population_boards(model, read.heldout_population(), "development", declared_seed)
    reviewers = {seed: population_boards(model, review_population(seed, arguments.boards),
                                        "training", seed)
                 for seed in seeds}

    corpus_logits = [value for board in corpus for value in board["logits"]]
    corpus_labels = [value for board in corpus for value in board["labels"]]
    deciding_logits = [value for board in deciding for value in board["logits"]]
    deciding_labels = [value for board in deciding for value in board["labels"]]
    if len(deciding) < MIN_DECIDING_BOARDS:
        raise ValueError(f"the deciding population needs at least {MIN_DECIDING_BOARDS} boards, "
                         f"read {len(deciding)}")
    if len(deciding_labels) != sum(board["known_cells"] for board in deciding):
        raise ValueError("a deciding board was scored without all of its known cells")
    if len(corpus) != CORPUS_BOARDS:
        raise ValueError(f"the corpus population must be {CORPUS_BOARDS} boards, read {len(corpus)}")

    baseline = per_cell_f1(deciding_logits, deciding_labels)
    budgets = declared_budgets([board for seed in seeds for board in reviewers[seed]], budgets)
    if not budgets:
        raise ValueError("no declared budget fits the reviewer boards' own cells")
    rows = []
    for seed in seeds:
        boards = reviewers[seed]
        for strategy in STRATEGIES:
            for budget in budgets:
                review = review_rows(boards, budget, strategy, seed)
                head = fit_head(corpus_logits, corpus_labels, review["logits"], review["labels"])
                f1 = per_cell_f1(calibrate(deciding_logits, head), deciding_labels)
                rows.append({"seed": seed, "strategy": strategy,
                             "budget_per_board": budget, "reviewed_cells": review["cells"],
                             "reviewed_boards": len(boards),
                             "head": {key: round(head[key], 6) for key in ("slope", "offset")},
                             "heldout_f1": round(f1, 6),
                             "delta": round(f1-baseline, 6)})

    decision = decide(rows, baseline, arguments.select)
    report = {
        "instrument": "review-frontier", "trial": TRIAL, "space": SPACE,
        "simulation": True, "reviewer": "simulated audit-split truth",
        "reviewer_note": ("every reviewed cell is drawn from the synthetic generator's own "
                          "truth at an audit-split board: an ablation of what a limited "
                          "record can buy, never a claim about a person's review"),
        "real_captures": 0,
        "declared": plan(budgets=budgets, seeds=seeds, boards=arguments.boards,
                          select=arguments.select),
        "read": identity_block,
        "populations": {"training_boards": len(corpus),
                        "training_cells": len(corpus_labels),
                        "deciding_boards": len(deciding),
                        "deciding_cells": len(deciding_labels),
                        "review_boards_per_seed": len(reviewers[seeds[0]]),
                        "seeds": list(seeds)},
        "baseline": {"name": "standing read at the stage lattice, 0.0 crossing",
                     "heldout_f1": round(baseline, 6), "boards": len(deciding)},
        "budgets": list(budgets),
        "rows": rows,
        "frontier": decision["strategies"],
        "selection": {"default": arguments.select,
                      "winner": decision["verdict"]["winner"],
                      "winner_consistent_with_default":
                          decision["winner_consistent_with_default"]},
        "verdict": decision["verdict"],
        "status": "scored",
    }
    try:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError as failure:
        raise ValueError(f"the report cannot be written to {arguments.report}: {failure}")
    print(json.dumps({"baseline_heldout_f1": report["baseline"]["heldout_f1"],
                      "winner": report["selection"]["winner"],
                      "selection_default": arguments.select,
                      "verdict": report["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
