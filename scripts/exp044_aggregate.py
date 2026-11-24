#!/usr/bin/env python
"""Write EXP-044's aggregate from its two arm reads.

The reads are the evidence; this copies their numbers, pairs the arms board by board, applies the
pre-registered accept/reject rule and the declared width floor, and records whether the prediction
held. Nothing is recomputed and no threshold is re-chosen.

    .venv/Scripts/python.exe scripts/exp044_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "exp044-trunkwidth-longer" / "result.json"
TRIAL = "EXP-044"
READS = {"192": ROOT/"runs"/"exp044-read-base.json", "240": ROOT/"runs"/"exp044-read-d240.json"}
READ_JOBS = {"192": ROOT/"runs"/"exp044-read-base-job.json",
             "240": ROOT/"runs"/"exp044-read-d240-job.json"}
PREVIOUS = {"192": ROOT/"runs"/"exp043-read-base.json",
            "240": ROOT/"runs"/"exp043-read-d240.json"}

sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
import reader_trial_read as read  # noqa: E402

DECLARED = read.TRIALS[TRIAL]["width"]
PREDICTED = DECLARED["predicted"]


def next_object(accepted, delta, floor):
    if accepted:
        return {
            "object": "the standard gate path at the wider baseline",
            "reason": ("the declared width cleared the head it replaces, so 240 becomes the baseline "
                       "and every later card is scored against its read"),
            "price": {"fit_steps": 1024, "fit_seconds": 3200, "gate": "its own corpus gate"},
            "requires": "AGENTS clause 5's baseline updated to the measured number",
        }
    if delta >= floor:
        return {
            "object": "the canonicalizer, scored at the measured 240/1,024 baseline",
            "reason": (f"the paired width signal ({delta:+.6f}) clears the {floor} claim floor while "
                       "the read stays below the bar, so the remaining term is the decision rule or "
                       "the lattice, not the trunk; DIRECTION section 4 ranks the canonicalizer first "
                       "at a 0.242 F1 term, and this read's per-cell error is the measured lattice cost"),
            "price": {"note": "DIRECTION section 4 ranks the canonicalizer first; its term is 0.242 F1"},
            "requires": "a pre-registered card scored at the predicted lattice, with its control arm",
        }
    return {
        "object": "data/representation, not a wider model: the width rung is retired",
        "reason": ("at eight times EXP-043's budget the paired width signal is still below the 0.020 "
                   "floor, so the residual at this data scale is not width"),
        "price": {"note": "the width direction is retired at this rung unless a new decomposition "
                          "shows the signal exists"},
        "requires": "its own pre-registered card; EXP-044 is not re-run to look for a better seed",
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
    floor = DECLARED["width_floor"]
    positive = sum(1 for e in boards.values() if (e.get("delta") or 0) > 0)
    identical = all(entry.get("delta") == 0 for entry in boards.values() if entry.get("delta") is not None)
    previous = {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in PREVIOUS.items()}
    at_256 = {arm: previous[arm]["arms"]["identity"]["f1"] for arm in previous}
    missed = []
    if not PREDICTED["control_range"][0] <= identity["192"]["f1"] <= PREDICTED["control_range"][1]:
        missed.append(f"control {identity['192']['f1']} outside {PREDICTED['control_range']}")
    if not PREDICTED["delta"][0] <= delta <= PREDICTED["delta"][1]:
        missed.append(f"delta {delta:+0.6f} outside {PREDICTED['delta']}")
    if PREDICTED["verdict"] != verdict:
        missed.append(f"verdict {verdict} is not the predicted {PREDICTED['verdict']}")
    if PREDICTED["range"][0] > identity["240"]["f1"] or identity["240"]["f1"] > PREDICTED["range"][1]:
        missed.append(f"lever {identity['240']['f1']} outside {PREDICTED['range']}")
    if positive < PREDICTED["positive_boards"]:
        missed.append(f"{positive} positive boards, predicted at least {PREDICTED['positive_boards']}")
    held = not missed

    return {
        "aggregate": "exp044-trunkwidth-longer",
        "trial": TRIAL,
        "space": lever.get("space"),
        "seed": DECLARED["seed"],
        "steps": read.TRIALS[TRIAL]["steps"],
        "question": ("was EXP-043's +0.019968 a budget artefact? At 1,024 steps in the v4-native "
                     "space, do the 192 and 240 widths separate by more than the 0.020 claim floor, and "
                     "does either reach 0.862637 on the fifteen held-out boards?"),
        "answer": (
            f"{verdict}: the 240 lever reads {identity['240']['f1']} at the 0.0 crossing "
            f"({identity['240']['cell_error']} per-cell error) against {identity['192']['f1']} for the "
            f"192 control at {read.TRIALS[TRIAL]['steps']} steps, a paired delta of {delta:+0.6f} "
            f"({positive} of {len(boards)} boards positive). The lever is "
            f"{'accepted' if accepted else 'rejected'} against the pre-registered rule (replacement "
            f"{bars['replacement']}, claim {bars['claim']}), and the width signal is "
            f"{'above' if delta >= floor else 'below'} the {floor} claim floor. The label-chosen bound "
            f"is {bounds['240']['f1']} and is never a read."),
        "bars": bars,
        "variable": DECLARED["variable"],
        "values": DECLARED["values"],
        "width_floor": floor,
        "arms": {"192": {"identity": identity["192"], "bound": bounds["192"],
                         "read": "runs/exp044-read-base.json",
                         "run": DECLARED["arms"]["192"],
                         "receipt": "runs/exp044-read-base-job.json",
                         "elapsed_seconds": jobs["192"].get("elapsed_seconds")},
                 "240": {"identity": identity["240"], "bound": bounds["240"],
                         "read": "runs/exp044-read-d240.json",
                         "run": DECLARED["arms"]["240"],
                         "receipt": "runs/exp044-read-d240-job.json",
                         "elapsed_seconds": jobs["240"].get("elapsed_seconds")}},
        "paired": {"delta_f1": delta, "control_f1": identity["192"]["f1"],
                   "lever_f1": identity["240"]["f1"],
                   "delta_vs_replacement": round(identity["240"]["f1"]-bars["replacement"], 6),
                   "delta_vs_claim": round(identity["240"]["f1"]-bars["claim"], 6),
                   "identical_on_every_board": identical,
                   "boards_with_positive_delta": positive,
                   "boards": len(boards),
                   "width_signal": "above_floor" if delta >= floor else "below_floor",
                   "at_256_steps": {"control_f1": at_256["192"], "lever_f1": at_256["240"],
                                    "delta_f1": round(at_256["240"]-at_256["192"], 6),
                                    "source": "runs/exp043-read-base.json and -d240.json"},
                   "budget_effect": {"control": round(identity["192"]["f1"]-at_256["192"], 6),
                                     "lever": round(identity["240"]["f1"]-at_256["240"], 6)},
                   "one_step_longer_than": "EXP-043"},
        "decision": {"accepted": accepted, "verdict": verdict,
                     "rule": ("accepted iff the lever's 0.0-crossing F1 reaches 0.862637 (replacement) "
                              "or 0.867703 (claim); separately, the width signal is above_floor iff "
                              "lever - control >= 0.020; a read that misses the bar is rejected "
                              "regardless of the signal"),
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
                         "predicted_control_range": PREDICTED["control_range"],
                         "predicted_delta": PREDICTED["delta"],
                         "predicted_positive_boards": PREDICTED["positive_boards"],
                         "measured_verdict": verdict, "measured_f1": identity["240"]["f1"],
                         "measured_control_f1": identity["192"]["f1"],
                         "measured_delta": delta, "measured_positive_boards": positive,
                         "prediction_held": held, "missed_clauses": missed,
                         "contradiction": None if held else "; ".join(missed)},
        "next_object": next_object(accepted, delta, floor),
        "limitations": [
            "Synthetic generators only, one fresh fit per arm, one raster per board, one seed: a paired "
            "1,024-step pilot of the width lever, not a claim about longer schedules.",
            "Both arms start from the same seeded random initialization, so neither inherits the "
            "curated trunk; the comparison is against the replacement head and the control arm.",
            "The bound picks its threshold with the labels and is never a read.",
        ],
        "receipts": {"read_base": "runs/exp044-read-base-job.json",
                     "read_d240": "runs/exp044-read-d240-job.json",
                     "fit_base": "runs/exp044-base-fit-job.json",
                     "fit_d240": "runs/exp044-d240-fit-job.json",
                     "profile_base": "runs/exp044-base-profile-job.json",
                     "profile_d240": "runs/exp044-d240-profile-job.json"},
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
