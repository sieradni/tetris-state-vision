#!/usr/bin/env python
"""Write EXP-042's aggregate from its committed read.

The read journal is the evidence; this script copies its numbers, records the card's
predicted-versus-measured row, and states the object the measured branch names. Nothing is
recomputed.

    .venv/Scripts/python.exe scripts/exp042_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ = ROOT / "runs" / "exp042-read.json"
READ_RECEIPT = ROOT / "runs" / "exp042-read-job.json"
OUT = ROOT / "docs" / "evidence" / "exp042-v4native" / "result.json"

TRIAL = "EXP-042"
PREDICTED = {"verdict": "refused", "range": [0.55, 0.80]}


def next_object(decision):
    if decision["verdict"] in ("claimed", "replaced"):
        return {
            "object": "the standard gate path at the new baseline",
            "reason": ("the v4-native capacity fit reached the head it replaces, so the baseline "
                       "moves and later cards score against the measured number"),
            "price": {"fit_steps": 256, "fit_seconds": 1600, "gate": "its own corpus gate"},
        }
    return {
        "object": "a declared trunk-width lever, with the v4-native path kept as the standing capture policy",
        "reason": ("the lever is refused in the space it scores in, so the shortfall is the head rather "
                   "than the space: capacity 64 leaves the one Linear(dim, 1) occupancy head unchanged "
                   "(V-082), and only a head with more capacity can move it"),
        "price": {"width_lever": "a declared trunk-width lever that capacity cannot express",
                  "keep": "the native capture policy and its corpus gate are the standing v4 training recipe",
                  "fit_steps": 256, "fit_seconds": 1600},
        "requires": "its own pre-registered card, scored against 0.862637 on the same fifteen boards",
    }


def build(read, receipt, verification):
    decision = read["decision"]
    identity = read["arms"]["identity"]
    bound = read["arms"]["bound"]
    f1 = identity["f1"]
    held = PREDICTED["range"]
    return {
        "aggregate": "exp042-v4native",
        "trial": TRIAL,
        "space": read.get("space", "v4b"),
        "seed": read["seed"],
        "question": ("with capture, training and scoring all in v4, does a component-capacity fit at "
                     "the pilot budget replace the occupancy read at 0.862637 or claim at 0.867703?"),
        "answer": (
            f"{decision['verdict']}: the fitted head reads {f1} at the 0.0 crossing "
            f"({identity['cell_error']} per-cell error) against a replacement bar of "
            f"{decision['replacement_bar']} and a claim bar of {decision['claim_bar']}; its "
            f"label-chosen bound is {bound['f1']} and is never a read. Capture, training and scoring "
            "all happen in v4 through the native capture path, so no cross-space confound is part of "
            "this result."),
        "bars": {"replacement": decision["replacement_bar"], "claim": decision["claim_bar"]},
        "arms": {"identity": identity, "bound": bound},
        "decision": decision,
        "reference": read["reference"],
        "checkpoint": read["checkpoint"],
        "threshold": read["threshold"],
        "gates": read["gates"],
        "populations": read["populations"],
        "confidence": read["confidence"],
        "exact_probability_at_identity": read["exact_probability_at_identity"],
        "boards": read["boards"],
        "card_outcome": {
            "predicted_verdict": PREDICTED["verdict"],
            "predicted_range": held,
            "measured_f1": f1,
            "measured_verdict": decision["verdict"],
            "prediction_held": decision["verdict"] == PREDICTED["verdict"] and held[0] <= f1 <= held[1],
            "contradiction": (None if held[0] <= f1 <= held[1]
                              else "the measured F1 falls outside the pre-registered range"),
        },
        "next_object": next_object(decision),
        "limitations": [
            "Synthetic generators only, one fresh fit, one raster per board, one seed, 256 steps: this "
            "is a pilot of the v4-native path and the lever at that budget, not a claim about longer "
            "schedules.",
            "The native capture redraws a client at the model side, so its pixels are drawn at a smaller "
            "cell than its own saved capture; that is a declared capture policy, and its per-case record "
            "names the redraw.",
            "The arm starts fresh because the M3 chain is a v3-space artifact; it cannot inherit the M2 "
            "trunk, so the comparison is against the head, not a warm start.",
            "The bound picks its threshold with the labels and is never a read.",
        ],
        "receipts": {
            "read": {"path": "runs/exp042-read-job.json",
                     "head": receipt["git_head"][:7], "status": receipt["status"],
                     "exit_code": receipt["exit_code"], "elapsed_seconds": receipt["elapsed_seconds"]},
            "fit": {"path": "runs/exp042-fit-job.json"},
            "profile": {"path": "runs/exp042-profile-r2-job.json"},
        },
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    read = json.loads(READ.read_text(encoding="utf-8"))
    receipt = json.loads(READ_RECEIPT.read_text(encoding="utf-8"))
    body = build(read, receipt, {} if args.check else {})
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    if args.check:
        if OUT.is_file() and json.loads(OUT.read_text(encoding="utf-8")) != body:
            print("stale aggregate", file=sys.stderr)
            return 1
        print("current")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
