#!/usr/bin/env python
"""Write EXP-046's aggregate from the two stage-lattice reads.

The control is EXP-044's committed stage-lattice read of the 240/1,024 fit: the published
`Linear(dim, 1)` occupancy head, `0.756720`. The lever is the same declared fit with a 64-unit
hidden layer between the cell feature and that same output layer, read by
`scripts/reader_head_read.py` at the stage lattice. Nothing here is recomputed: pooled numbers are
copied, per-board rows are paired by case name, and the pre-registered rule is applied.

    .venv/Scripts/python.exe scripts/exp046_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs"/"evidence"/"exp046-occupancy-head"/"result.json"
TRIAL = "EXP-046"
CONTROL_READ = ROOT/"runs"/"exp044-read-d240.json"
CONTROL_JOB = ROOT/"runs"/"exp044-read-d240-job.json"
LEVER_READ = ROOT/"runs"/"exp046-read.json"
LEVER_JOB = ROOT/"runs"/"exp046-read-job.json"
FIT_JOB = ROOT/"runs"/"exp046-fit-r4-job.json"

sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
import reader_trial_read as read  # noqa: E402

DECLARED = read.TRIALS[TRIAL]["head"]
PREDICTED = DECLARED["predicted"]


def pair(control_rows, lever_rows):
    """Join the two conditions board by board on the case name; unpaired rows are reported."""
    control = {row["case"]: row for row in control_rows}
    lever = {row["case"]: row for row in lever_rows}
    boards = {}
    for case in sorted(set(control) | set(lever)):
        left, right = control.get(case), lever.get(case)
        boards[case] = {
            "client": (left or right).get("client"),
            "control_f1": left.get("f1") if left else None,
            "lever_f1": right.get("f1") if right else None,
            "delta": (round(right["f1"]-left["f1"], 6)
                      if left and right and left.get("f1") is not None and right.get("f1") is not None
                      else None),
            "control_exact": left.get("exact") if left else None,
            "lever_exact": right.get("exact") if right else None,
        }
    unpaired = [case for case, row in boards.items()
                if row["control_f1"] is None or row["lever_f1"] is None]
    return boards, unpaired


def prediction_outcome(f1, delta, positive, preference, verdict):
    """The pre-registered clauses, each named when missed rather than re-written."""
    missed = []
    if not PREDICTED["range"][0] <= f1 <= PREDICTED["range"][1]:
        missed.append(f"head {f1} outside {PREDICTED['range']}")
    if not PREDICTED["delta"][0] <= delta <= PREDICTED["delta"][1]:
        missed.append(f"delta {delta:+0.6f} outside {PREDICTED['delta']}")
    if positive < PREDICTED["positive_boards_min"]:
        missed.append(f"{positive} positive boards, predicted at least "
                      f"{PREDICTED['positive_boards_min']}")
    if PREDICTED["preference"] != preference:
        missed.append(f"preference {preference} is not the predicted {PREDICTED['preference']}")
    if PREDICTED["verdict"] != verdict:
        missed.append(f"verdict {verdict} is not the predicted {PREDICTED['verdict']}")
    return {"prediction_held": not missed, "missed_clauses": missed,
            "predicted": PREDICTED,
            "measured": {"head_f1": f1, "delta": delta, "positive_boards": positive,
                         "preference": preference, "verdict": verdict}}


def next_object(decision, delta, per_cell):
    """The pre-declared branch, chosen by the measured rule rather than after the numbers."""
    if decision["verdict"] in ("claimed", "replaced"):
        return {"object": "the release-gate arithmetic at the new head's per-cell error",
                "reason": (f"the head cleared the replacement bar at {per_cell} per-cell error, so the "
                           f"next binding term is exactness: 0.026% or constrained decoding"),
                "requires": "a card priced against the measured per-cell error, not a new head"}
    if delta >= 0:
        return {"object": "a declared spatial occupancy head at the same stage lattice and 240/1,024 budget",
                "reason": (f"added capacity without context moved the read {delta:+0.6f} but stayed "
                           f"below {DECLARED['replacement_bar']}; the head line is not closed until a "
                           f"head that can see neighbouring cells is measured"),
                "requires": "a pre-registered card with the seven answers and its own corpus gate"}
    return {"object": "the wall protocol: a second independent mechanism or a declared capacity bound",
            "reason": (f"the hidden layer moved the read {delta:+0.6f}, so more of the same head "
                       f"capacity is not admitted without a new mechanism (DIRECTION section 5)"),
            "requires": "two independent mechanisms with a measured cause before any further head arm"}


def build():
    control = json.loads(CONTROL_READ.read_text(encoding="utf-8"))
    lever = json.loads(LEVER_READ.read_text(encoding="utf-8"))
    control_rows = [{"case": row["case"], "client": row["client"], "f1": row["identity_f1"],
                     "exact": row["identity_exact"]} for row in control["boards"]]
    lever_rows = lever["per_board"]["stage"]
    boards, unpaired = pair(control_rows, lever_rows)
    identity = lever["stage_geometry"]["f1_at_zero"]
    stage_f1 = identity
    control_f1 = DECLARED["control_f1"]
    delta = round(identity-control_f1, 6)
    positive = sum(1 for row in boards.values() if (row["delta"] or 0) > 0)
    decision = lever["decision"]
    gates = lever["gates"]
    return {
        "aggregate": "exp046-occupancy-head",
        "trial": TRIAL,
        "space": lever.get("space"),
        "seed": DECLARED["seed"],
        "steps": read.TRIALS[TRIAL]["steps"],
        "question": ("at the measured 240/1,024 baseline and the deterministic stage's lattice, does a "
                     "64-unit hidden occupancy head read at or above 0.862637 on the fifteen held-out "
                     "boards?"),
        "answer": (f"{decision['verdict']}: the hidden head reads {identity} at the 0.0 crossing against "
                   f"the published head's {control_f1}, a paired delta of {delta:+0.6f} "
                   f"({positive} of {len(boards)} boards positive), so the rule calls the pair "
                   f"`{decision['preference']}`; against the replacement bar "
                   f"{DECLARED['replacement_bar']} it is {decision['vs_replacement']:+0.6f} and against "
                   f"the claim bar {DECLARED['claim_bar']} it is {decision['vs_claim']:+0.6f}. The "
                   f"granted-lattice read is {lever['oracle']['f1_at_zero']}, a geometry ceiling and "
                   f"never a decision."),
        "variable": "occupancy_head",
        "conditions": {"control": "published Linear(dim, 1)", "lever": "Linear(dim, 64)-GELU-Linear(64, 1)"},
        "trunk_dimension": DECLARED["trunk_dimension"],
        "head_hidden": DECLARED["head_hidden"],
        "arms": {
            "control": {"condition": "published-linear", "f1": control_f1,
                        "exact_boards": sum(1 for row in boards.values() if row["control_exact"]),
                        "read": "runs/exp044-read-d240.json",
                        "receipt": f"runs/{CONTROL_JOB.name}",
                        "elapsed_seconds": json.loads(CONTROL_JOB.read_text()).get("elapsed_seconds")},
            "lever": {"condition": "hidden-64", "f1": identity,
                      "exact_boards": sum(1 for row in boards.values() if row["lever_exact"]),
                      "read": "runs/exp046-read.json",
                      "receipt": f"runs/{LEVER_JOB.name}",
                      "elapsed_seconds": json.loads(LEVER_JOB.read_text(encoding="utf-8")).get(
                          "elapsed_seconds")},
        },
        "paired": {"control_f1": control_f1, "lever_f1": identity, "delta_f1": delta,
                   "boards": len(boards), "unpaired": unpaired,
                   "boards_with_positive_delta": positive,
                   "preference": decision["preference"], "floor": DECLARED["jump_floor"],
                   "paired_initialization": gates.get("paired_initialization", {})},
        "decision": {"accepted": bool(decision.get("accepted")), "verdict": decision["verdict"],
                     "preference": decision["preference"], "rule": decision.get("rule"),
                     "gates_green": decision.get("gates_green")},
        "boards": boards,
        "reference": {"run": DECLARED["control_run"], "control_f1": control_f1,
                      "head_hidden": 0, "read": "runs/exp044-read-d240.json"},
        "oracle": {"f1": lever["oracle"]["f1_at_zero"],
                   "delta_over_control": round(lever["oracle"]["f1_at_zero"]-control_f1, 6),
                   "delta_over_lever": round(lever["oracle"]["f1_at_zero"]-identity, 6),
                   "note": "the granted lattice is a geometry ceiling for this head, never a decision"},
        "arithmetic": lever["arithmetic"],
        "gates": gates,
        "populations": {"heldout": lever["populations"]["heldout"],
                        "fit": len(read.training_population())},
        "card_outcome": prediction_outcome(identity, delta, positive, decision["preference"],
                                           decision["verdict"]),
        "next_object": next_object(decision, delta, lever["arithmetic"]["stage"]["per_cell_error"]),
        "limitations": lever["limitations"],
        "receipts": {"lever_read": f"runs/{LEVER_JOB.name}",
                     "control_read": f"runs/{CONTROL_JOB.name}",
                     "fit": f"runs/{FIT_JOB.name}"},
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
