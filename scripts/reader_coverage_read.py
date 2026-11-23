"""EXP-036: the coverage product on the standing stage read - does abstention separate wrong?

The plan's ranked item after EXP-035 ("coverage product first"). The standing read is the
deterministic stage's lattice under the frozen reader: `0.847703` F1 at the declared `0.0` crossing on
the `15` held-out boards, `6.3%` per-cell error, `0` exact boards. Its board-level confidence is
label-free - the gap between the lowest occupied-side logit and the highest empty-side logit on the
board's own read (`reader_lattice_read.board_record`) - so abstaining on the low-gap boards costs no
label and changes no threshold.

This measures the curve the plan asked for and nothing else: one condition (`stage`), the declared
logit floors from `reader_trial_read.COVERAGE_FLOORS`, the same population, detector and crossing that
produced `0.847703`.  The `0.0` floor is the identity gate: at full coverage the pooled F1 must
reproduce the standing read to `1e-9`, or the card is void.  The product's claim lives at the declared
retention floor: retained pooled F1 against the standing read plus the programme's `0.02` floor.

Read-only: no training, no fitted threshold, no weights written, no target used by the decision.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-036"
DECLARED = read.TRIALS[TRIAL]["coverage"]
CONDITION = DECLARED["condition"]
FLOORS = tuple(DECLARED["floors"])
JOURNAL = DECLARED["journal"]


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed, "condition": CONDITION,
            "decides": "whether a declared label-free floor retains a read that beats the standing one",
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "retention_floor": DECLARED["retention_floor"], "floors": list(FLOORS),
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["coverage-confirmed", "coverage-null"]}


def point(records, floor):
    """Coverage and the pooled `0.0`-crossing F1 over the boards a floor retains."""
    kept = [row for row in records if not row["degenerate"] and row["confidence"] >= floor]
    if not kept:
        return {"floor": floor, "coverage": 0.0, "boards": 0, "f1": None, "cell_error": None,
                "exact_boards": 0, "known_cells": 0}
    # The declared 0.0 crossing (population_report's `f1_at_zero`), not each board's own
    # label-free crossing: the identity gate compares like with like against 0.847703.
    counts = read._pooled(kept, 0.0)
    value = read.f1(*counts)
    known = sum(row["known_cells"] for row in kept)
    return {"floor": floor, "coverage": round(len(kept)/len(records), 6), "boards": len(kept),
            "f1": None if value is None else round(value, 6),
            "cell_error": round((counts[1]+counts[2])/known, 6) if known else None,
            "exact_boards": sum(1 for row in kept if row["exact"]), "known_cells": known}


def curve(records, floors=FLOORS):
    return [point(records, floor) for floor in floors]


def decide(points, baseline=None, retention=None, jump=None):
    """The pre-registered rule: a declared floor, a declared retention, one verdict."""
    baseline = DECLARED["baseline_f1"] if baseline is None else baseline
    retention = DECLARED["retention_floor"] if retention is None else retention
    jump = DECLARED["jump_floor"] if jump is None else jump
    eligible = [row for row in points
                if row["coverage"] is not None and row["coverage"] >= retention and row["f1"] is not None]
    best = max(eligible, key=lambda row: (row["f1"], row["coverage"])) if eligible else None
    bar = round(baseline+jump, 6)
    if best is not None and best["f1"] >= bar:
        return {"verdict": "coverage-confirmed", "best": best, "bar": bar,
                "gain_over_standing": round(best["f1"]-baseline, 6),
                "rule": (f"confirmed only when a floor retaining at least {retention} of the boards "
                         f"reads at {bar} or better against the standing {baseline}")}
    return {"verdict": "coverage-null", "best": best, "bar": bar,
            "shortfall": None if best is None else round(bar-best["f1"], 6),
            "rule": (f"null unless a floor retaining at least {retention} of the boards reads at "
                     f"{bar} or better against the standing {baseline}")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--output", default=str(JOURNAL))
    parser.add_argument("--limit", type=int, default=0,
                        help="score only the first N boards (a smoke check, never a claim)")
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
    population = read.heldout_population(trial=TRIAL)
    if args.limit:
        population = population[:args.limit]
    records, dropped = [], []
    for row in population:
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            record, _facts = convention.score_case(model, row, case, CONDITION)
        except (ValueError, RuntimeError) as error:
            dropped.append({"case": row["name"], "client": row.get("client"),
                            "reason": str(error)[:200]})
            continue
        records.append(record)

    points = curve(records)
    full = points[0]
    gates = {
        "identity": {"passed": full["f1"] is not None
                     and abs(full["f1"]-DECLARED["baseline_f1"]) < 1e-9,
                     "detail": f"full-coverage F1 {full['f1']} against the standing "
                               f"{DECLARED['baseline_f1']}"},
        "population": {"passed": len(records) == len(population) and not dropped,
                       "detail": f"{len(records)} of {len(population)} boards read, "
                                 f"{len(dropped)} excluded"},
    }
    decision = decide(points) if all(gate["passed"] for gate in gates.values()) else {
        "verdict": "refused", "reasons": [name for name, gate in gates.items() if not gate["passed"]],
        "rule": "a correctness gate failed, so no metric is claimable"}
    body = {"trial": TRIAL, "condition": CONDITION, "space": read.SPACE, "seed": seed,
            "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                           "steps": identity.get("steps"), "status": identity.get("status")},
            "baseline_f1": DECLARED["baseline_f1"], "retention_floor": DECLARED["retention_floor"],
            "jump_floor": DECLARED["jump_floor"], "curve": points,
            "populations": {"heldout": len(population)}, "gates": gates, "decision": decision,
            "elapsed_seconds": round(time.time()-started, 3), "records": records,
            "dropped": dropped,
            "limitations": ("Synthetic generators only, one checkpoint, one raster per board, one seed. "
                            "Board-level abstention only; the retained population is smaller than 15, "
                            "and its F1 is never presented as the full-population read.")}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "best": decision.get("best"), "gates": {k: v["passed"] for k, v in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
