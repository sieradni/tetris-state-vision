#!/usr/bin/env python
"""Aggregate EXP-077: the column-context arm against the reproduced control.

Reads the two reads taken in one clean pass - the control (EXP-044's 240/1,024 checkpoint at the
stage lattice, which must reproduce `0.756720`) and the arm (the same recipe with
`--occupancy-column 1`) - plus the ghost gate block, and applies the card's pre-registered rule.

    .venv/Scripts/python.exe scripts/exp077_aggregate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT/"runs/exp077-control-read.json"
ARM = ROOT/"runs/exp077-read.json"
GATES = ROOT/"runs/exp077-gate-block.json"
OUT = ROOT/"runs/exp077-result.json"

TRIAL = "EXP-077"
CONTROL_F1 = 0.756720
BAR = 0.862637
CLAIM = 0.867703
FLOOR = 0.020


def counts(block):
    tp = fp = fn = 0
    for row in block.get("by_client", {}).values():
        tp += int(row.get("true_positive", 0))
        fp += int(row.get("false_positive", 0))
        fn += int(row.get("false_negative", 0))
    return tp, fp, fn


def conditions(read):
    """The read stores per-cell counts for own/oracle; the stage condition is per-board only.

    Its F1 is the declared reference, and its per-client values are the mean of its per-board rows,
    which is what the instrument keeps for that condition.
    """
    out = {}
    for name in ("stage", "own", "oracle"):
        block = read.get(name) or {}
        if name == "stage":
            rows = read["per_board"]["stage"]
            by_client = {}
            for row in rows:
                by_client.setdefault(row["client"], []).append(row["f1"])
            out[name] = {
                "f1_at_zero": read["reference"]["f1_at_zero"],
                "known_cells": sum(row["known_cells"] for row in rows),
                "cell_error": None,
                "cell_error_note": "per-cell counts are not stored for the stage condition",
                "exact_boards": sum(1 for row in rows if row["exact"]),
                "board_exact_rate": round(sum(1 for row in rows if row["exact"])/len(rows), 6),
                "by_client": {client: {"f1_at_zero": round(sum(values)/len(values), 6),
                                       "cell_error": None}
                              for client, values in by_client.items()},
            }
            continue
        tp, fp, fn = counts(block)
        cells = tp+fp+fn
        out[name] = {
            "f1_at_zero": block.get("f1_at_zero"),
            "known_cells": cells,
            "cell_error": None if not cells else round((fp+fn)/cells, 6),
            "exact_boards": block.get("exact_boards"),
            "board_exact_rate": block.get("board_exact_rate"),
            "by_client": {client: {"f1_at_zero": row.get("f1_at_zero"),
                                   "cell_error": round(
                                       (row.get("false_positive", 0)+row.get("false_negative", 0))
                                       /max(row.get("known_cells", 1), 1), 6)}
                          for client, row in block.get("by_client", {}).items()},
        }
    return out


def main():
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    arm = json.loads(ARM.read_text(encoding="utf-8"))
    gate_block = json.loads(GATES.read_text(encoding="utf-8"))

    c = conditions(control)
    a = conditions(arm)
    reproduced = c["stage"]["f1_at_zero"] == CONTROL_F1
    if not reproduced:
        raise SystemExit(f"the control did not reproduce {CONTROL_F1}: {c['stage']['f1_at_zero']}")

    paired = []
    control_boards = {row["case"]: row["f1"] for row in control["per_board"]["stage"]}
    for row in arm["per_board"]["stage"]:
        base = control_boards.get(row["case"])
        if base is None or row["f1"] is None:
            continue
        paired.append({"case": row["case"], "client": row.get("client"),
                       "control": base, "arm": row["f1"], "delta": round(row["f1"]-base, 6)})
    deltas = [row["delta"] for row in paired]
    mean_delta = round(sum(deltas)/max(len(deltas), 1), 6)

    f1 = a["stage"]["f1_at_zero"]
    delta = round(f1-CONTROL_F1, 6)
    accepted = bool(f1 >= BAR and delta >= FLOOR)
    gates = {name: bool(block.get("passed")) for name, block in arm["gates"].items()}
    gates["ghost_audit"] = bool(gate_block["passed"] and not gate_block["problems"])
    gates["control_reproduced"] = reproduced

    payload = {
        "trial": TRIAL,
        "rule": (f"accepted only at stage-lattice F1 at or above {BAR} with a paired delta at or "
                 f"above the {FLOOR} floor; refused otherwise"),
        "verdict": "accepted" if accepted else "refused",
        "control": c,
        "arm": a,
        "delta": {"stage_over_control": delta, "mean_paired_delta": mean_delta,
                  "boards_positive": sum(1 for value in deltas if value > 0),
                  "boards": len(deltas), "boards_negative": sum(1 for d in deltas if d < 0)},
        "vs_bar": {"replacement": round(f1-BAR, 6), "claim": round(f1-CLAIM, 6)},
        "gates": gates,
        "paired": paired,
        "prediction_check": {
            "registered": ("refused; stage F1 in 0.746-0.776; paired delta -0.010 to +0.010; "
                           "zero exact boards"),
            "held": {"refused": not accepted, "band": 0.746 <= f1 <= 0.776,
                     "delta_band": -0.010 <= delta <= 0.010,
                     "zero_exact": a["stage"]["exact_boards"] == 0},
        },
        "limitations": ("one fit at seed 20261026, two clients' worth of measured margin inside "
                        "the noise of a single seed; the stage-lattice read is the standing "
                        "instrument, not a product path; no release or held-out claim is made."),
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("verdict", "delta", "vs_bar", "gates",
                                                    "prediction_check")}, indent=2,
                     sort_keys=True))
    print("control stage", c["stage"]["f1_at_zero"], "arm stage", f1,
          "arm cell error", a["stage"]["cell_error"], "control cell error",
          c["stage"]["cell_error"])
    return 0 if accepted or payload["verdict"] == "refused" else 1


if __name__ == "__main__":
    sys.exit(main())
