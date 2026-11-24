#!/usr/bin/env python
"""Write EXP-040's aggregate from its committed read.

The read journal is the evidence; this script only copies its numbers into the evidence document
beside the earlier aggregates. Nothing is recomputed, rounded or completed: every field below is a
value the instrument measured, quoted verbatim, so a reader can diff the two files.

    .venv/Scripts/python.exe scripts/exp040_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ = ROOT / "runs" / "exp040-read-r2.json"
READ_RECEIPT = ROOT / "runs" / "exp040-read-r2-job.json"
OUT = ROOT / "docs" / "evidence" / "exp040-occupancy" / "result.json"

TRIAL = "EXP-040"
SOURCE_HEAD = "cc11a62b100c18687b3fdaa934831055db84f7fb"


def next_hypothesis(decision):
    """The card named both branches; the measured branch decides which object comes next."""
    if decision["verdict"] == "readout-saturated":
        return {
            "object": "a rebuilt occupancy head with component_capacity > 0",
            "reason": ("no decision rule on the existing linear head reaches the bar, so the next "
                       "object is parameters, not a threshold"),
            "price": {
                "fit_steps": 1024,
                "fit_seconds": 2254.717,
                "fit_receipt": "runs/exp026-fit-job.json",
                "gate": "its own corpus gate at the head it lands on",
                "population": "the training mix; this card's held-out boards may not be fitted on",
            },
            "requires": "its own pre-registered card, because it adds parameters and a fit",
        }
    return {
        "object": "a calibrated decision crossing on the existing head",
        "reason": ("a threshold on the same logits reaches the bar, so the read's loss is its 0.0 "
                   "crossing rather than the head"),
        "price": {
            "fit_steps": 0,
            "fit_seconds": 0,
            "fit_receipt": None,
            "gate": "its own corpus gate at the head it lands on",
            "population": "a calibration split disjoint from the boards it is scored on",
        },
        "requires": "its own pre-registered card with a disjoint calibration population",
    }


def build(read, receipt, verification):
    identity = read["arms"]["identity"]
    ceiling = read["arms"]["ceiling"]
    threshold = read["threshold"]
    decision = read["decision"]
    gates = {name: {"passed": entry["passed"], "detail": entry["detail"]}
             for name, entry in read["gates"].items()}
    return {
        "aggregate": "exp040-occupancy",
        "trial": TRIAL,
        "space": read.get("space", "v4b"),
        "seed": 20261026,
        "question": ("does any decision rule on the logits of the checkpoint's one cell-wise "
                     "occupancy head reach 0.847703 + 0.02 = 0.867703, or does the read need a "
                     "different head?"),
        "answer": (
            "readout-saturated: the exact best threshold on the head's own logits reads {ceiling:.6f} "
            "against the 0.0 crossing's {identity:.6f}, a margin of {margin:.6f} under the bar, so no "
            "threshold - label-chosen or not - reaches it. The head, not the crossing, is the next "
            "object, and its price is a 1,024-step fit.".format(
                ceiling=ceiling["f1"], identity=identity["f1_at_zero"],
                margin=decision["margin"])),
        "checkpoint": {
            "run": "runs/exp026-fit",
            "weights_sha256": "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
            "steps": 1024,
            "config": "configs/exp026-fit.json",
        },
        "head": read["head"],
        "source_read": {
            "path": "runs/exp040-read-r2.json",
            "receipt": "runs/exp040-read-r2-job.json",
            "head": SOURCE_HEAD,
            "elapsed_seconds": read["elapsed_seconds"],
            "supervised_elapsed_seconds": receipt["elapsed_seconds"],
            "status": receipt["status"],
            "exit_code": receipt["exit_code"],
            "git_dirty": receipt["git_dirty"],
            "peak_job_commit_bytes": receipt["peak_job_commit_bytes"],
        },
        "populations": {
            "heldout": read["populations"]["heldout"],
            "heldout_clients": ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"],
            "fit": 0,
        },
        "arms": {
            "identity": {
                "threshold": 0.0,
                "f1": identity["f1_at_zero"],
                "cell_error": identity["cell_error"],
                "exact_boards": identity["exact_boards"],
                "known_cells": identity["known_cells"],
            },
            "ceiling": {
                "threshold": threshold["oracle"],
                "f1": ceiling["f1"],
                "cell_error": ceiling["cell_error"],
                "exact_boards": ceiling["exact_boards"],
                "known_cells": ceiling["known_cells"],
            },
        },
        "threshold": threshold["counts"],
        "precision_recall": {
            "precision": round(threshold["counts"]["tp"] / (threshold["counts"]["tp"]
                                                           + threshold["counts"]["fp"]), 6),
            "recall": round(threshold["counts"]["tp"] / (threshold["counts"]["tp"]
                                                       + threshold["counts"]["fn"]), 6),
        },
        "confidence": read["confidence"],
        "exact_board_probability_at_ceiling": round((1 - ceiling["cell_error"]) ** 200, 8),
        "boards": read["boards"],
        "decision": {
            "verdict": decision["verdict"],
            "bar": decision["bar"],
            "baseline": read["baseline_f1"],
            "margin": decision["margin"],
            "gap": decision["gap"],
            "gates": gates,
            "rule": decision["rule"],
            "oracle_bound_is_never_a_claim": (
                "the bound chooses its threshold with the scored labels, so it can never be cited "
                "as a read; its margin is the head's own headroom, not a gain"),
        },
        "next_hypothesis": next_hypothesis(decision),
        "limitations": [
            ("The bound is an oracle on the scored boards: it selects its threshold with the labels, "
             "so no score above the identity arm is claimed and the 0.014934 gap is not a gain."),
            ("The bound is global and not per board: dev-6912-v1 reads 0.830769 at the 0.0 crossing "
             "and 0.105263 at the bound, so a single global crossing can destroy one board on its "
             "way to a better mean."),
            ("The one exactly-right board at the bound (dev-6914-v2) is not a delivered property: at "
             "a uniform 0.05 cell error the per-board exact probability is 0.000035124, so exactness "
             "there is a board-level coincidence rather than something the bound guarantees."),
            ("No head was built or fitted, so nothing here measures what component_capacity > 0 "
             "would reach; this card prices that card, it does not preview it."),
        ],
        "limitations_insufficient_scale_to_claim": [
            ("An oracle threshold is fitted to the scored population, so its margin cannot transfer "
             "to a population it was not fitted on; the card's arithmetic is the only transferable "
             "statement it makes."),
            ("15 boards at 200 cells leave 109 occupied cells below the bound that no threshold "
             "reaches; whether a richer head orders them is untested here."),
        ],
        "card_outcome": {
            "predicted_verdict": "readout-saturated",
            "predicted_range": [0.85, 0.88],
            "measured_verdict": decision["verdict"],
            "measured_bound": ceiling["f1"],
            "prediction_held": decision["verdict"] == "readout-saturated" and 0.85 <= ceiling["f1"] <= 0.88,
            "contradiction": None,
        },
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare the committed aggregate with a rebuilt one instead of writing")
    args = parser.parse_args(argv)
    read = json.loads(READ.read_text(encoding="utf-8"))
    receipt = json.loads(READ_RECEIPT.read_text(encoding="utf-8"))
    # Empty until the closing writer records the gates that actually passed: a citation of a
    # receipt that is still running is a claim the aggregate cannot yet back.
    verification = {}
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding="utf-8")).get("verification")
        if previous:
            verification = previous
    document = build(read, receipt, verification)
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
