"""EXP-040: what the checkpoint's occupancy head can reach, and the price of the head it lacks.

The lattice line is closed on measurement (EXP-037, EXP-038, EXP-039), so the recorded next hypothesis
is the reader's occupancy head: the residual is per-cell label error (EXP-035), not registration. This
card does not fit anything, because the one population it may be scored on is the one it may not fit:

- **What the checkpoint exposes.** `runs/exp026-fit` is `TetrisStateNet-M2` with
  `component_capacity: 0`: one `Linear(dim, 1)` cell-wise occupancy head over the axial decoder, with
  `semantic` and `observability` beside it and no component structure. A different head would be new
  parameters trained on a population other than the scored one, which this card refuses.
- **What it measures instead.** The head's own logits on the `15` held-out boards, scored twice: the
  declared `0.0` crossing (identity, must reproduce `0.847703` to `1e-9`) and the best decision
  threshold those logits admit. The second is an **oracle bound, never a claim**: it picks the
  threshold with the labels, so it bounds what any decision rule on this head could do, and it is not
  cited as a read.
- **The mechanism diagnostic.** Error rate by `|logit|` bucket. Errors that are as confident as the
  correct cells are the signature of a head that cannot express the cell; errors bunched at `0` would
  be a decision point the read could move.
- **Rule (declared before the run).** `readout-saturated` iff the oracle bound is under
  `0.847703 + 0.02 = 0.867703`; otherwise `readout-shortfall`, with `bound - identity` as the gap a
  decision rule could win.

Read-only: no training, no weights written, no threshold fitted on a board and applied to another.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-040"
DECLARED = read.TRIALS[TRIAL]["occupancy"]
JOURNAL = DECLARED["journal"]
BUCKETS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, float("inf")))


def pooled(records):
    """Every scored cell on the population, as arrays, with the board index kept for per-board reads."""
    import numpy as np

    logits = np.concatenate([np.asarray(row["logits"], dtype=np.float64) for row in records])
    labels = np.concatenate([np.asarray(row["labels"], dtype=bool) for row in records])
    board = np.concatenate([np.full(len(row["logits"]), index) for index, row in enumerate(records)])
    return logits, labels, board


def counts(logits, labels, threshold):
    """`(tp, fp, fn, tn)` for `decide logit > threshold`."""
    decided = logits > threshold
    tp = int((decided & labels).sum())
    fp = int((decided & ~labels).sum())
    fn = int((~decided & labels).sum())
    tn = int((~decided & ~labels).sum())
    return tp, fp, fn, tn


def sweep(logits, labels):
    """The best decision threshold the head's own logits admit, and its score.

    Sweeping every distinct logit value makes this an exact bound over threshold rules: any threshold
    elsewhere reuses one of these partitions. The threshold is chosen with the labels, which is why the
    number is reported as an oracle bound and never as a read.
    """
    import numpy as np

    order = np.argsort(logits, kind="mergesort")
    z, y = logits[order], labels[order]
    total_pos = int(y.sum())
    best = {"f1": None, "threshold": None, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for cut in range(len(z)-1, -1, -1):
        # A threshold just below z[cut] decides the whole tie run at z[cut] together, which is the
        # only partition a threshold can make; evaluating every index keeps the run's first index.
        threshold = z[cut] - (abs(z[cut])*1e-9 + 1e-12)
        tp = int(y[cut:].sum())
        fp = len(z) - cut - tp
        fn = total_pos - tp
        tn = len(z) - tp - fp - fn
        value = read.f1(tp, fp, fn)
        if value is not None and (best["f1"] is None or value > best["f1"] + 1e-12
                                  or (abs(value-best["f1"]) <= 1e-12
                                      and abs(threshold) < abs(best["threshold"] or 0.0))):
            best = {"f1": round(float(value), 6), "threshold": float(threshold),
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    return best


def confidence(logits, labels):
    """Error rate by the head's own confidence: the signature of a head that cannot express a cell."""
    import numpy as np

    wrong = (logits > 0) != labels
    rows = []
    for low, high in BUCKETS:
        inside = (np.abs(logits) >= low) & (np.abs(logits) < high)
        cells = int(inside.sum())
        misses = int((inside & wrong).sum())
        rows.append({"low": low, "high": (None if math.isinf(high) else high), "cells": cells,
                     "errors": misses, "error_rate": (None if not cells
                                                      else round(misses/cells, 6))})
    return rows


def block(records, threshold):
    """The committed read's own summary shape, so the bound is directly comparable to the floor."""
    logits, labels, _board = pooled(records)
    tp, fp, fn, tn = counts(logits, labels, threshold)
    known = tp + fp + fn + tn
    value = read.f1(tp, fp, fn)
    # The committed read's own precision: the identity gate compares six decimals, so a raw float
    # would refuse a reproduction that is exact at the precision every published number uses (V-258).
    rounded = None if value is None else round(float(value), 6)
    return {"f1_at_zero": None if threshold != 0.0 else rounded,
            "f1": rounded,
            "cell_error": round((fp+fn)/known, 6) if known else None,
            "exact_boards": sum(1 for row in records
                                if all((value > threshold) == label
                                       for value, label in zip(row["logits"], row["labels"]))),
            "boards": len(records), "known_cells": known}


def decide(identity_f1, bound_f1, baseline=None, jump=None):
    baseline = DECLARED["baseline_f1"] if baseline is None else baseline
    jump = DECLARED["jump_floor"] if jump is None else jump
    bar = round(baseline+jump, 6)
    gap = None if bound_f1 is None else round(bound_f1-baseline, 6)
    rule = (f"readout-saturated only when every threshold on this head's logits stays under {bar}; "
            f"otherwise readout-shortfall with the gap a decision rule could win")
    if bound_f1 is not None and bound_f1 >= bar:
        return {"verdict": "readout-shortfall", "bar": bar, "gap": gap, "rule": rule}
    return {"verdict": "readout-saturated", "bar": bar, "gap": gap,
            "margin": None if bound_f1 is None else round(bar-bound_f1, 6), "rule": rule}


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "decides": ("whether any decision rule on the checkpoint's occupancy head can reach "
                        "0.867703 without a new head"),
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout}),
                            "fit": 0},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "bar": DECLARED["baseline_f1"]+DECLARED["jump_floor"],
            "oracle_bound": DECLARED["oracle_bound"],
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["readout-saturated", "readout-shortfall"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--output", default=str(JOURNAL))
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    seed = DECLARED["seed"]
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    heldout = read.heldout_population(trial=TRIAL)

    records, dropped = [], []
    for number, row in enumerate(heldout, 1):
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            record, _facts = convention.score_case(model, row, case, "stage")
        except (ValueError, RuntimeError) as error:
            dropped.append({"case": row["name"], "reason": str(error)[:200]})
            continue
        records.append(record)
        print(f"[{TRIAL}] {number}/{len(heldout)} {row['name']} {record['known_cells']} cells",
              flush=True)

    logits, labels, board = pooled(records)
    best = sweep(logits, labels)
    arms = {"identity": block(records, 0.0), "ceiling": block(records, best["threshold"])}
    arms["identity"].pop("f1", None)
    arms["ceiling"].pop("f1_at_zero", None)

    per_board = []
    for index, record in enumerate(records):
        inside = board == index
        local = {"case": record["name"], "client": record["client"],
                 "identity_f1": None, "ceiling_f1": None,
                 "identity_exact": record["exact"],
                 "ceiling_exact": all((value > best["threshold"]) == label
                                      for value, label in zip(record["logits"], record["labels"]))}
        for key, threshold in (("identity_f1", 0.0), ("ceiling_f1", best["threshold"])):
            tp, fp, fn, _tn = counts(logits[inside], labels[inside], threshold)
            value = read.f1(tp, fp, fn)
            local[key] = None if value is None else round(float(value), 6)
        per_board.append(local)

    gates = {
        "identity": {"passed": arms["identity"]["f1_at_zero"] is not None
                     and abs(arms["identity"]["f1_at_zero"]-DECLARED["baseline_f1"]) < 1e-9,
                     "detail": f"identity arm {arms['identity']['f1_at_zero']} against "
                               f"{DECLARED['baseline_f1']}"},
        "population": {"passed": len(records) == len(heldout) and not dropped,
                       "detail": f"{len(records)} of {len(heldout)} boards read, "
                                 f"{len(dropped)} excluded"},
        "bound": {"passed": best["f1"] is not None and best["f1"] <= DECLARED["oracle_bound"] + 0.02,
                  "detail": f"bound {best['f1']} against the declared no-instrument-error ceiling "
                            f"{round(DECLARED['oracle_bound']+0.02, 6)}"},
    }
    decision = decide(arms["identity"]["f1_at_zero"], best["f1"]) \
        if all(gate["passed"] for gate in gates.values()) else {
            "verdict": "refused", "reasons": [n for n, g in gates.items() if not g["passed"]],
            "rule": "a correctness gate failed, so no metric is claimable"}
    body = {"trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": seed,
            "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                           "steps": identity.get("steps"), "status": identity.get("status"),
                           "model": "TetrisStateNet-M2", "component_capacity": 0},
            "head": {"module": "occupancy", "form": "Linear(dim, 1) over the axial decoder",
                     "component_capacity": 0, "separate_heads": ["semantic", "observability"],
                     "fit": "joint with the trunk, 1,024 steps on the training mix; nothing fitted here"},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "oracle_bound": DECLARED["oracle_bound"],
            "arms": arms, "threshold": {"oracle": best["threshold"], "f1": best["f1"],
                                        "counts": {key: best[key] for key in ("tp", "fp", "fn", "tn")}},
            "confidence": confidence(logits, labels), "boards": per_board,
            "exact_at_ceiling": arms["ceiling"]["exact_boards"],
            "populations": {"heldout": len(heldout)}, "dropped": dropped, "gates": gates,
            "decision": decision, "elapsed_seconds": round(time.time()-started, 3),
            "limitations": ("Synthetic generators only, one checkpoint, one raster per board, one seed. "
                            "The oracle bound picks its threshold with the labels and is never a read; "
                            "the identity arm is the only scored number, and nothing is fitted.")}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "arms": arms, "verdict": decision["verdict"],
                      "margin": decision.get("margin"), "gap": decision.get("gap"),
                      "threshold": best["threshold"],
                      "gates": {k: v["passed"] for k, v in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
