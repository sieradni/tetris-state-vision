#!/usr/bin/env python
"""Write EXP-043's aggregate from its two arm reads.

The reads are the evidence; this copies their numbers, pairs the arms board by board, applies the
pre-registered accept/reject rule to the declared lever arm, and records whether the declared
prediction held. Nothing is recomputed and no threshold is re-chosen.

    .venv/Scripts/python.exe scripts/exp043_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "exp043-trunkwidth" / "result.json"
TRIAL = "EXP-043"
READS = {"192": ROOT/"runs"/"exp043-read-base.json", "240": ROOT/"runs"/"exp043-read-d240.json"}
READ_JOBS = {"192": ROOT/"runs"/"exp043-read-base-job.json",
             "240": ROOT/"runs"/"exp043-read-d240-job.json"}

sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
import reader_trial_read as read  # noqa: E402

DECLARED = read.TRIALS[TRIAL]["width"]
PREDICTED = DECLARED["predicted"]


def next_object(verdict, delta):
    if verdict in ("claimed", "replaced"):
        return {
            "object": "the standard gate path at the wider baseline",
            "reason": ("the declared width cleared the head it replaces, so 240 becomes the baseline "
                       "and every later card is scored against its read"),
            "price": {"fit_steps": 256, "fit_seconds": 1600, "gate": "its own corpus gate"},
            "requires": "AGENTS clause 5's baseline updated to the measured number",
        }
    if delta > 0:
        return {
            "object": "a longer v4-native schedule at 192 and 240, priced before launch",
            "reason": ("the wider head moved the read by a measurable but sub-bar amount, so the "
                       "remaining question is whether the same two widths separate once the budget "
                       "stops being the binding term"),
            "price": {"fit_steps": 1024, "fit_seconds": 6400, "arms": 2},
            "requires": "a new pre-registered card; no third width and no tuning of this pair",
        }
    return {
        "object": "a matched-start-preserving lever or a data/representation question, not a wider model",
        "reason": ("the wider decision path did not move the read against the control, so at this data "
                   "scale and label regime the residual is not width; the honest next investment is "
                   "data/representation rather than a larger network"),
        "price": {"note": "the width direction is retired at this rung unless a new decomposition "
                          "shows the signal exists"},
        "requires": "its own pre-registered card; EXP-043 is not re-run to look for a better seed",
    }


def build():
    reads = {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in READS.items()}
    jobs = {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in READ_JOBS.items()}
    control, lever = reads["192"], reads["240"]
    identity = {"192": control["arms"]["identity"], "240": lever["arms"]["identity"]}
    bounds = {"192": control["arms"]["bound"], "240": lever["arms"]["bound"]}
    bars = {"replacement": DECLARED["replacement_bar"], "claim": DECLARED["claim_bar"]}

    boards = {}
    for row in control["boards"]:
        boards[row["case"]] = {"client": row["client"], "control_f1": row["identity_f1"],
                               "control_exact": row["identity_exact"]}
    for row in lever["boards"]:
        entry = boards.setdefault(row["case"], {"client": row["client"]})
        entry["lever_f1"] = row["identity_f1"]
        entry["lever_exact"] = row["identity_exact"]
    for entry in boards.values():
        if entry.get("control_f1") is None or entry.get("lever_f1") is None:
            entry["delta"] = None
        else:
            entry["delta"] = round(entry["lever_f1"]-entry["control_f1"], 6)

    delta = round(identity["240"]["f1"]-identity["192"]["f1"], 6)
    verified = all(gate["passed"] for read_body in reads.values()
                   for gate in read_body["gates"].values())
    verdict = lever["decision"]["verdict"] if verified else "refused"
    accepted = verdict in ("claimed", "replaced") and verified
    identical = all(entry.get("delta") == 0 for entry in boards.values() if entry.get("delta") is not None)
    held = (PREDICTED["verdict"] == verdict and PREDICTED["range"][0] <= identity["240"]["f1"]
            <= PREDICTED["range"][1] and PREDICTED["delta"][0] <= delta <= PREDICTED["delta"][1])

    return {
        "aggregate": "exp043-trunkwidth",
        "trial": TRIAL,
        "space": lever.get("space"),
        "seed": DECLARED["seed"],
        "question": ("at a matched fresh start in the v4-native space, does a 240-wide decision path "
                     "reach 0.862637 on the fifteen held-out boards where the 192-wide path did not?"),
        "answer": (
            f"{verdict}: the declared lever reads {identity['240']['f1']} at the 0.0 crossing "
            f"({identity['240']['cell_error']} per-cell error) against {identity['192']['f1']} for the "
            f"control, a paired delta of {delta:+0.6f}. The lever is "
            f"{'accepted' if accepted else 'rejected'} against the pre-registered rule (replacement "
            f"{bars['replacement']}, claim {bars['claim']}); its label-chosen bound is "
            f"{bounds['240']['f1']} and is never a read. Both arms were trained and scored in v4 "
            "through the native capture path."),
        "bars": bars,
        "variable": DECLARED["variable"],
        "values": DECLARED["values"],
        "arms": {"192": {"identity": identity["192"], "bound": bounds["192"],
                         "read": f"runs/exp043-read-base.json",
                         "run": DECLARED["arms"]["192"],
                         "receipt": "runs/exp043-read-base-job.json",
                         "elapsed_seconds": jobs["192"].get("elapsed_seconds")},
                 "240": {"identity": identity["240"], "bound": bounds["240"],
                         "read": f"runs/exp043-read-d240.json",
                         "run": DECLARED["arms"]["240"],
                         "receipt": "runs/exp043-read-d240-job.json",
                         "elapsed_seconds": jobs["240"].get("elapsed_seconds")}},
        "paired": {"delta_f1": delta, "control_f1": identity["192"]["f1"],
                   "lever_f1": identity["240"]["f1"],
                   "identical_on_every_board": identical,
                   "boards_with_positive_delta": sum(1 for e in boards.values()
                                                     if (e.get("delta") or 0) > 0),
                   "boards": len(boards)},
        "decision": {"accepted": accepted, "verdict": verdict,
                     "rule": ("accepted iff the lever's 0.0-crossing F1 reaches 0.862637 (replacement) "
                              "or 0.867703 (claim); otherwise rejected, and the paired delta is "
                              "reported as measured, never as a reason to accept"),
                     "vs_replacement": lever["decision"].get("vs_replacement"),
                     "vs_claim": lever["decision"].get("vs_claim")},
        "boards": boards,
        "reference": {"run": lever["reference"]["run"], "f1": lever["reference"]["f1"],
                      "threshold": lever["reference"]["threshold"], "both_arms": True},
        "checkpoint": {"192": control["checkpoint"], "240": lever["checkpoint"]},
        "gates": {"192": control["gates"], "240": lever["gates"]},
        "populations": {"heldout": lever["populations"]["heldout"], "fit": lever["populations"]["fit"]},
        "card_outcome": {"predicted_verdict": PREDICTED["verdict"],
                         "predicted_range": PREDICTED["range"],
                         "predicted_delta": PREDICTED["delta"],
                         "measured_verdict": verdict, "measured_f1": identity["240"]["f1"],
                         "measured_delta": delta, "prediction_held": held,
                         "contradiction": None if held else "the measured outcome is outside the "
                                                            "pre-registered range"},
        "next_object": next_object(verdict, delta),
        "limitations": [
            "Synthetic generators only, one fresh fit per arm, one raster per board, one seed, 256 "
            "steps: a paired pilot of the width lever at that budget, not a claim about longer "
            "schedules.",
            "Both arms start from the same seeded random initialization, so neither inherits the "
            "curated trunk; the comparison is against the replacement head and the control arm.",
            "The bound picks its threshold with the labels and is never a read.",
        ],
        "receipts": {"read_base": "runs/exp043-read-base-job.json",
                     "read_d240": "runs/exp043-read-d240-job.json",
                     "fit_base": "runs/exp043-base-fit-job.json",
                     "fit_d240": "runs/exp043-d240-fit-job.json",
                     "profile_base": "runs/exp043-base-profile-job.json",
                     "profile_d240": "runs/exp043-d240-profile-job.json"},
        "verification": {},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    body = build()
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    if args.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print("aggregate is stale", file=sys.stderr)
            return 1
        print("current")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
