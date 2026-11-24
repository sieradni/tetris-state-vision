#!/usr/bin/env python
"""Write EXP-045's aggregate from the two committed reads.

The control is EXP-044's 240/1,024 read, which scores the frozen checkpoint at the deterministic
stage's lattice. The lever is the same checkpoint read at its own learned lattice by
`scripts/reader_stage_read.py --trial EXP-045`. Nothing here is recomputed: the pooled numbers are
copied, the per-board rows are paired by case name, and the pre-registered rule is applied.

    .venv/Scripts/python.exe scripts/exp045_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs"/"evidence"/"exp045-canonicalizer"/"result.json"
TRIAL = "EXP-045"
CONTROL_READ = ROOT/"runs"/"exp044-read-d240.json"
CONTROL_JOB = ROOT/"runs"/"exp044-read-d240-job.json"
LEVER_READ = ROOT/"runs"/"exp045-read.json"
LEVER_JOB = ROOT/"runs"/"exp045-read-r3-job.json"
PREVIOUS = {256: ROOT/"runs"/"exp043-read-d240.json", 1024: CONTROL_READ}

sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
import reader_trial_read as read  # noqa: E402

DECLARED = read.TRIALS[TRIAL]["stage"]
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


def prediction_outcome(lever_f1, delta, positive, preference, oracle_f1, verdict):
    missed = []
    if not PREDICTED["range"][0] <= lever_f1 <= PREDICTED["range"][1]:
        missed.append(f"lever {lever_f1} outside {PREDICTED['range']}")
    if not PREDICTED["delta"][0] <= delta <= PREDICTED["delta"][1]:
        missed.append(f"delta {delta:+0.6f} outside {PREDICTED['delta']}")
    if positive > PREDICTED["positive_boards_max"]:
        missed.append(f"{positive} positive boards, predicted at most {PREDICTED['positive_boards_max']}")
    if PREDICTED["preference"] != preference:
        missed.append(f"preference {preference} is not the predicted {PREDICTED['preference']}")
    if oracle_f1 is not None and oracle_f1 < PREDICTED["oracle_min"]:
        missed.append(f"oracle {oracle_f1} below the predicted floor {PREDICTED['oracle_min']}")
    if PREDICTED["verdict"] != verdict:
        missed.append(f"verdict {verdict} is not the predicted {PREDICTED['verdict']}")
    return {"prediction_held": not missed, "missed_clauses": missed,
            "predicted": PREDICTED, "measured": {"verdict": verdict, "lever_f1": lever_f1,
                                                 "delta": delta, "positive_boards": positive,
                                                 "preference": preference, "oracle_f1": oracle_f1}}


def next_object(accepted, preference, oracle_f1, bar):
    if accepted:
        return {"object": "the standard gate path at the learned-lattice baseline",
                "reason": "the learned lattice cleared the head it replaces, so it becomes the read",
                "requires": "AGENTS clause 5's baseline updated to the measured number"}
    if preference == "learned-over-stage":
        return {"object": "a bar-clearing read at the learned lattice: the occupancy head at the "
                          "learned placement",
                "reason": ("the learned lattice beats the stage by more than the floor but the read "
                           "still misses 0.862637, so the remaining term is the head, not the "
                           "canonicalizer"),
                "requires": "a pre-registered head card scored at the learned-lattice baseline"}
    if oracle_f1 is not None and oracle_f1 < bar:
        return {"object": "the occupancy head at the stage lattice, at the 240/1,024 baseline",
                "reason": ("the learned lattice loses to the stage by more than the floor, and the "
                           "granted-lattice ceiling is itself below the bar: even perfect geometry "
                           f"reads {oracle_f1}, {round(oracle_f1-bar, 6):+0.6f} to the bar, so the "
                           "binding term is the head rather than the canonicalizer"),
                "price": {"note": "a head card at the priced 1,024-step v4-native budget"}, 
                "requires": ("a pre-registered card with the seven answers; the deterministic stage "
                             "stays the standing read and the oracle is the head's ceiling")}
    return {"object": "a dedicated lattice-regression head trained on synthetic geometry targets",
            "reason": ("the checkpoint's end-to-end lattice loses to the deterministic stage by more "
                       "than the floor at 4x the pilot budget, so the learned canonicalizer needs its "
                       "own objective rather than the occupancy loss's by-product"),
            "price": {"note": "one fit at the priced 1,024-step v4-native budget, ~2,000 s at 240"},
            "requires": ("a pre-registered card with the seven answers; the deterministic stage stays "
                         "the standing read until it is beaten")}


def build():
    control = json.loads(CONTROL_READ.read_text(encoding="utf-8"))
    lever = json.loads(LEVER_READ.read_text(encoding="utf-8"))
    control_rows = [{"case": row["case"], "client": row["client"], "f1": row["identity_f1"],
                     "exact": row["identity_exact"]} for row in control["boards"]]
    lever_rows = lever["per_board"]["own"]
    boards, unpaired = pair(control_rows, lever_rows)
    stage_rows = {row["case"]: row["f1"] for row in lever["per_board"]["stage"]}

    identity = lever["own"]["f1_at_zero"]
    stage_f1 = lever["stage_geometry"]["f1_at_zero"]
    oracle_f1 = lever["oracle"]["f1_at_zero"]
    delta = round(identity-stage_f1, 6)
    floor = DECLARED["jump_floor"]
    preference = ("learned-over-stage" if delta >= floor else
                  "stage-over-learned" if delta <= -floor else "tie")
    positive = sum(1 for row in boards.values() if (row["delta"] or 0) > 0)

    decision = lever["decision"]
    previous = {steps: json.loads(path.read_text(encoding="utf-8"))["arms"]["identity"]["f1"]
                for steps, path in PREVIOUS.items()}
    return {
        "aggregate": "exp045-canonicalizer",
        "trial": TRIAL,
        "space": lever.get("space"),
        "seed": DECLARED["seed"],
        "steps": read.TRIALS[TRIAL]["steps"],
        "question": ("at the measured 240/1,024 baseline, is the checkpoint's own learned lattice a "
                     "better canonicalizer than the deterministic stage's anchors, and does either "
                     "reach 0.862637 on the fifteen held-out boards?"),
        "answer": (f"{decision['verdict']}: the learned lattice reads {identity} at the 0.0 crossing "
                   f"against the deterministic stage's {stage_f1}, a paired delta of {delta:+0.6f} "
                   f"({positive} of {len(boards)} boards positive), so the rule calls the pair "
                   f"`{preference}`; the lever is "
                   f"{'accepted' if decision.get('accepted') else 'rejected'} against the replacement "
                   f"bar {DECLARED['replacement_bar']} ({decision.get('vs_replacement'):+0.6f}) and the "
                   f"claim bar {DECLARED['claim_bar']} ({decision.get('vs_claim'):+0.6f}). The granted "
                   f"lattice remains the ceiling at {oracle_f1} and never decides."),
        "variable": "canonicalizer",
        "conditions": {"control": "stage", "lever": "own"},
        "arms": {
            "control": {"condition": "stage", "f1": stage_f1,
                        "exact_boards": lever["stage_geometry"]["exact_boards"],
                        "read": "runs/exp044-read-d240.json",
                        "receipt": "runs/exp044-read-d240-job.json",
                        "elapsed_seconds": json.loads(CONTROL_JOB.read_text()).get("elapsed_seconds")},
            "lever": {"condition": "own", "f1": identity,
                      "exact_boards": lever["own"]["exact_boards"],
                      "read": "runs/exp045-read.json",
                      "receipt": "runs/exp045-read-job.json",
                      "elapsed_seconds": json.loads(LEVER_JOB.read_text(encoding="utf-8")).get(
                          "elapsed_seconds")},
        },
        "paired": {"control_f1": stage_f1, "lever_f1": identity, "delta_f1": delta,
                   "delta_vs_replacement": decision.get("vs_replacement"),
                   "delta_vs_claim": decision.get("vs_claim"),
                   "boards": len(boards), "unpaired": unpaired,
                   "boards_with_positive_delta": positive,
                   "preference": preference, "floor": floor,
                   "stage_reproduced": abs(stage_f1-DECLARED["reference_f1"]) < 1e-9,
                   "stage_per_board_matches_live": all(
                       stage_rows.get(case) == row["control_f1"] for case, row in boards.items()
                       if stage_rows.get(case) is not None)},
        "decision": {"accepted": bool(decision.get("accepted")), "verdict": decision["verdict"],
                     "preference": preference, "rule": decision.get("rule"),
                     "gates_green": decision.get("gates_green")},
        "cross_budget": {"stage_at_256": previous[256], "stage_at_1024": previous[1024],
                         "stage_gain_256_to_1024": round(previous[1024]-previous[256], 6),
                         "learned_at_1024": identity,
                         "source": ["runs/exp043-read-d240.json", "runs/exp044-read-d240.json"]},
        "boards": boards,
        "reference": {"run": DECLARED["source_run"], "control_f1": DECLARED["reference_f1"],
                      "weights_sha256": DECLARED["source_weights_sha256"]},
        "gates": lever["gates"],
        "populations": {"heldout": lever["populations"]["heldout"],
                        "fit": len(read.training_population())},
        "oracle": {"f1": oracle_f1, "delta_over_control": round(oracle_f1-stage_f1, 6),
                   "delta_over_lever": round(oracle_f1-identity, 6),
                   "note": "the granted lattice is a ceiling, never a decision"},
        "displacement": lever["displacement"],
        "card_outcome": prediction_outcome(identity, delta, positive, preference, oracle_f1,
                                           decision["verdict"]),
        "next_object": next_object(bool(decision.get("accepted")), preference, oracle_f1,
                                   DECLARED["replacement_bar"]),
        "limitations": [
            "Synthetic generators only, one frozen checkpoint, one seed, one raster per board: a "
            "canonicalizer comparison between two placements of the same weights, not real captures.",
            "The deterministic stage's constants were declared for an earlier population; a loss here "
            "is evidence about this pair at this baseline, not about deterministic detection as a family.",
            "The learned lattice is the checkpoint's own decode_lattice, a by-product of the occupancy "
            "objective rather than a lattice-trained head.",
            "The oracle (granted) arm is a ceiling and never decides.",
        ],
        "receipts": {"lever_read": "runs/exp045-read-r3-job.json",
                     "control_read": "runs/exp044-read-d240-job.json",
                     "fit": "runs/exp044-d240-fit-job.json"},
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
