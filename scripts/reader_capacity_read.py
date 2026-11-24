#!/usr/bin/env python
"""EXP-041: does the capacity lever at the priced budget replace the occupancy read?

Two bars, never conflated. `0.862637` is AGENTS clause 5's replacement rule - the best read the head
being replaced can produce - and `0.867703` is the bar for a claim. A best threshold is reported only
as a label-chosen bound: it can never be the verdict.

    .venv/Scripts/python.exe scripts/reader_capacity_read.py --plan
    .venv/Scripts/python.exe scripts/reader_capacity_read.py --run runs/exp041-fit --output runs/exp041-read.json

Read-only: no training, no weights written, no board's label used to set another board's threshold.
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
import reader_occupancy_read as occ  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-041"
DECLARED = read.TRIALS[TRIAL]["capacity"]
JOURNAL = ROOT/DECLARED["journal"]


def decide(f1, bound, reference_f1=None):
    """Verdict against the two bars. `replaced` is not a claim, and never becomes one."""
    if f1 is None:
        return {"verdict": "refused", "reasons": ["no board produced a scored F1"]}
    f1 = float(f1)
    if f1 >= DECLARED["claim_bar"]:
        verdict = "claimed"
    elif f1 >= DECLARED["replacement_bar"]:
        verdict = "replaced"
    else:
        verdict = "refused"
    return {
        "verdict": verdict,
        "identity_f1": round(f1, 6),
        "replacement_bar": DECLARED["replacement_bar"],
        "claim_bar": DECLARED["claim_bar"],
        "vs_replacement": round(f1-DECLARED["replacement_bar"], 6),
        "vs_claim": round(f1-DECLARED["claim_bar"], 6),
        "bound": None if bound is None else round(float(bound), 6),
        "reference_f1": reference_f1,
        "rule": ("claimed at or above 0.867703; replaced at or above 0.862637 without a claim; "
                 "refused below 0.862637"),
        "bound_is_never_a_claim": ("the best threshold is chosen with the scored labels, so it is reported "
                                   "for mechanism only and never as the read"),
    }


def plan():
    heldout = read.heldout_population(trial=TRIAL)
    fit = read.training_population()
    return {
        "trial": TRIAL, "space": read.SPACE, "seed": DECLARED["seed"],
        "population": {"heldout": len(heldout), "fit": len(fit),
                       "clients": sorted({row["client"] for row in heldout})},
        "bars": {"replacement": DECLARED["replacement_bar"], "claim": DECLARED["claim_bar"],
                 "instrument_ceiling": DECLARED["instrument_ceiling"]},
        "capacity": DECLARED["component_capacity"], "budgets": read.TRIALS[TRIAL]["budgets"],
        "verdicts": ["claimed", "replaced", "refused"],
        "declared": DECLARED,
        "reference_run": DECLARED["reference_run"],
    }


def score_run(run):
    """Score every held-out board at the stage lattice; the read path is the reference's own."""
    from m2_stream_v4 import sample_case_v4

    identity, model = base.identity(run)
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
    return identity, records, dropped


def arms(records, bound_threshold):
    def block(threshold):
        logits, labels, _board = occ.pooled(records)
        tp, fp, fn, tn = occ.counts(logits, labels, threshold)
        value = read.f1(tp, fp, fn)
        return {"threshold": threshold,
                "f1": None if value is None else round(float(value), 6),
                "cell_error": round((fp+fn)/max(1, tp+fp+fn+tn), 6),
                "exact_boards": sum(1 for row in records if row["exact"]),
                "known_cells": tp+fp+fn+tn}
    return {"identity": block(0.0), "bound": block(bound_threshold)}


def main(argv=None):
    global TRIAL, DECLARED, JOURNAL
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--trial", default=TRIAL,
                        choices=tuple(sorted(name for name, entry in read.TRIALS.items()
                                             if "capacity" in entry)))
    parser.add_argument("--run", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    TRIAL = args.trial
    DECLARED = read.TRIALS[TRIAL]["capacity"]
    JOURNAL = ROOT/DECLARED["journal"]
    args.run = args.run or DECLARED["source_run"]
    args.reference = args.reference or DECLARED["reference_run"]
    args.output = args.output or str(JOURNAL)
    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    started = time.time()
    reference_identity, reference_records, reference_dropped = score_run(args.reference)
    reference_logits, reference_labels, _ = occ.pooled(reference_records)
    reference_arm = arms(reference_records, 0.0)["identity"]
    identity, records, dropped = score_run(args.run)

    logits, labels, board = occ.pooled(records)
    best = occ.sweep(logits, labels)
    measured = arms(records, best["threshold"])
    decision = decide(measured["identity"]["f1"], best["f1"], reference_arm["f1"])

    per_board = []
    for index, record in enumerate(records):
        inside = board == index
        local = {"case": record["name"], "client": record["client"],
                 "identity_f1": None, "bound_f1": None, "identity_exact": record["exact"]}
        for key, threshold in (("identity_f1", 0.0), ("bound_f1", best["threshold"])):
            tp, fp, fn, _tn = occ.counts(logits[inside], labels[inside], threshold)
            value = read.f1(tp, fp, fn)
            local[key] = None if value is None else round(float(value), 6)
        per_board.append(local)

    summary = read._summary(args.run)
    config = summary.get("config") or {}
    arguments = summary.get("arguments") or {}
    architecture = read.identity(args.run).get("architecture")
    gates = {
        "population": {"passed": len(records) == len(read.heldout_population(trial=TRIAL)) and not dropped,
                       "detail": f"{len(records)} of 15 boards read, {len(dropped)} excluded"},
        "reference": {"passed": reference_arm["f1"] is not None
                      and abs(reference_arm["f1"]-DECLARED["reference_f1"]) < 1e-9 and not reference_dropped,
                      "detail": f"reference {args.reference} read {reference_arm['f1']} against "
                                f"{DECLARED['reference_f1']}"},
        "capacity": {"passed": config.get("component_capacity") == DECLARED["component_capacity"]
                     and identity.get("steps") == read.TRIALS[TRIAL]["steps"]
                     and arguments.get("seed") == DECLARED["seed"]
                     and (arguments.get("corpus") or "v3") == DECLARED["corpus"],
                     "detail": f"capacity {config.get('component_capacity')}, steps {identity.get('steps')}, "
                               f"seed {arguments.get('seed')}, corpus {arguments.get('corpus') or 'v3 (default)'}"},
        "bound": {"passed": best["f1"] is not None and best["f1"] <= DECLARED["instrument_ceiling"],
                  "detail": f"bound {best['f1']} against the declared instrument ceiling "
                            f"{DECLARED['instrument_ceiling']}"},
    }
    if DECLARED.get("native_capture"):
        recovery = summary.get("recovery_contract") or {}
        side = DECLARED["capture_max_side"]
        seen = summary.get("max_input_pixels_seen")
        gates["native"] = {
            "passed": (bool(arguments.get("native_capture")) and bool(recovery.get("native_capture"))
                       and arguments.get("capture_max_side") == side and isinstance(seen, int)
                       and 0 < seen <= side**2),
            "detail": (f"native_capture {arguments.get('native_capture')}/{recovery.get('native_capture')}, "
                       f"side {arguments.get('capture_max_side')}, max input pixels {seen} <= {side**2}")}
    if not all(gate["passed"] for gate in gates.values()):
        decision = {"verdict": "refused", "reasons": [name for name, gate in gates.items()
                                                     if not gate["passed"]],
                    "rule": "a correctness gate failed, so no metric is claimable"}

    body = {
        "trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": DECLARED["seed"],
        "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                       "steps": identity.get("steps"), "status": identity.get("status"),
                       "model": architecture,
                       "component_capacity": config.get("component_capacity"),
                       "corpus": identity.get("corpus")},
        "reference": {"run": args.reference, "weights_sha256": reference_identity.get("weights_sha256"),
                      "f1": reference_arm["f1"], "threshold": 0.0},
        "head": {"module": "occupancy", "form": "Linear(dim, 1) over the axial decoder",
                 "component_capacity": config.get("component_capacity"),
                 "beside": ["semantic", "observability", "components"],
                 "fit": (f"joint with the trunk and the component decoders, {read.TRIALS[TRIAL]['steps']} "
                         f"steps on the {DECLARED['corpus']} training mix")},
        "bars": {"replacement": DECLARED["replacement_bar"], "claim": DECLARED["claim_bar"],
                 "instrument_ceiling": DECLARED["instrument_ceiling"]},
        "arms": measured,
        "threshold": {"bound": best["threshold"], "f1": best["f1"],
                      "counts": {key: best[key] for key in ("tp", "fp", "fn", "tn")}},
        "confidence": occ.confidence(logits, labels), "boards": per_board,
        "exact_probability_at_identity": round((1-measured["identity"]["cell_error"])**200, 8),
        "populations": {"heldout": len(records), "fit": len(read.training_population())},
        "dropped": dropped, "gates": gates, "decision": decision,
        "elapsed_seconds": round(time.time()-started, 3),
        "limitations": ("Synthetic generators only, one fresh fit, one raster per board, one seed. The "
                        "capacity lever cannot inherit the M2 trunk, so the comparison is not like-for-like "
                        "and the confound is declared in the card. The bound picks its threshold with the "
                        "labels and is never a read."),
    }
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "arms": measured, "decision": decision,
                      "reference": reference_arm["f1"],
                      "gates": {name: gate["passed"] for name, gate in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
