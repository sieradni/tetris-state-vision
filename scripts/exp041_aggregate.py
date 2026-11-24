#!/usr/bin/env python
"""Write EXP-041's aggregate from its committed read.

The read journal is the evidence; this script copies its numbers, writes the card's predicted-versus-
measured row, and states the next object the measured branch names. Nothing is recomputed.

    .venv/Scripts/python.exe scripts/exp041_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ = ROOT / "runs" / "exp041-read.json"
READ_RECEIPT = ROOT / "runs" / "exp041-read-r3-job.json"
OUT = ROOT / "docs" / "evidence" / "exp041-capacity" / "result.json"

TRIAL = "EXP-041"
SOURCE_HEAD = None  # filled by the closing writer from the read receipt


def next_object(decision):
    if decision["verdict"] in ("claimed", "replaced"):
        return {
            "object": "the standard gate path at the new baseline",
            "reason": ("the capacity fit reached the bar it was tested against, so the baseline moves "
                       "and every later card is scored against the new read"),
            "price": {"fit_steps": 1024, "fit_seconds": 3200,
                      "fit_receipt": "runs/exp041-fit-job.json",
                      "gate": "its own corpus gate at the head it lands on",
                      "population": "the training mix, disjoint from the scored boards"},
            "requires": "AGENTS clause 5's baseline updated to the measured number",
        }
    return {
        "object": "a v4-native capture path for the capacity lever, plus a declared trunk-width lever",
        "reason": ("the lever was refused in its own space at 16x the tested budget, and it cannot be "
                   "trained on the replacement's corpus at all (V-261), so the next object is the "
                   "missing pipeline and then a real width lever, which capacity cannot express (V-082)"),
        "price": {"pipeline": "a v4 capture path that preserves native pixels, or a v4 render at or below "
                              "512 with full validity, plus its own corpus gate",
                  "width_lever": "a declared trunk-width lever; capacity 64 cannot express it (V-082)",
                  "fit_steps": 1024,
                  "fit_seconds": 3200},
        "requires": "its own pre-registered card; no further capacity arm on v3 may claim a "
                    "like-for-like replacement test",
    }


def build(read, receipt, verification):
    decision = read["decision"]
    identity = read["arms"]["identity"]
    bound = read["arms"]["bound"]
    return {
        "aggregate": "exp041-capacity",
        "trial": TRIAL,
        "space": read.get("space", "v4b"),
        "seed": read["seed"],
        "question": ("does the capacity lever the checkpoint exposes, trained at the priced budget, "
                     "replace the occupancy read at 0.862637 or claim at 0.867703?"),
        "answer": (
            "{verdict}: the fitted head reads {f1} at the 0.0 crossing ({error} per-cell error) against "
            "a replacement bar of {replacement} and a claim bar of {claim}; its label-chosen bound is "
            "{bound} and is never a read. The arm trains in the v3 space and is scored in v4b, so the "
            "cross-space confound is part of the result.".format(
                verdict=decision["verdict"], f1=identity.get("f1"),
                error=identity.get("cell_error"), replacement=read["bars"]["replacement"],
                claim=read["bars"]["claim"], bound=bound.get("f1"))),
        "checkpoint": read["checkpoint"],
        "reference": read["reference"],
        "bars": read["bars"],
        "arms": read["arms"],
        "threshold": read["threshold"],
        "confidence": read["confidence"],
        "exact_probability_at_identity": read["exact_probability_at_identity"],
        "boards": read["boards"],
        "populations": read["populations"],
        "decision": decision,
        "next_object": next_object(decision),
        "card_outcome": {
            "predicted_verdict": "refused",
            "predicted_range": [0.45, 0.75],
            "measured_verdict": decision["verdict"],
            "measured_f1": identity.get("f1"),
            "prediction_held": decision["verdict"] == "refused"
                               and identity.get("f1") is not None
                               and 0.45 <= identity["f1"] <= 0.75,
            "contradiction": None,
        },
        "limitations": [
            "The arm cannot inherit the M2 trunk: the trainer refuses a config/seed mismatch, so the fit "
            "continues the curated M3 start instead, and the comparison is not like-for-like.",
            "It trains in the v3 stream space and is scored on the v4b held-out boards, so a refusal "
            "measures the lever and the space together; the card declares this before the fit.",
            "The label-chosen bound is reported for mechanism only and never decides the verdict.",
            "One seed, one fit; no interval is claimed and no three-seed block was run.",
        ],
        "limitations_insufficient_scale_to_claim": [
            "A single 1,024-step continuation cannot separate 'capacity does not help' from 'this "
            "objective does not transfer'; only a v4-native path (V-261) would.",
            "The 15 held-out boards are the same population EXP-040 read, so board-level differences "
            "are comparable but not independent.",
        ],
        "source_read": {
            "path": "runs/exp041-read.json",
            "receipt": "runs/exp041-read-job.json",
            "head": SOURCE_HEAD,
            "status": receipt.get("status"),
            "exit_code": receipt.get("exit_code"),
            "git_dirty": receipt.get("git_dirty"),
            "elapsed_seconds": read["elapsed_seconds"],
        },
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    read = json.loads(READ.read_text(encoding="utf-8"))
    receipt = json.loads(READ_RECEIPT.read_text(encoding="utf-8"))
    verification = {}
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding="utf-8")).get("verification")
        if previous:
            verification = previous
    document = build(read, receipt, verification)
    document["source_read"]["head"] = receipt.get("git_head", "")[:7]
    text = json.dumps(document, indent=1, sort_keys=True) + "\n"
    if args.check:
        assert OUT.read_text(encoding="utf-8") == text, "aggregate is stale; rerun without --check"
        print("aggregate is current")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
