#!/usr/bin/env python
"""Aggregate EXP-078: the local-evidence read path against the pre-registered kill.

Reads the control read (EXP-044's `240`/`1,024` checkpoint at the stage and granted lattices, which
must reproduce `0.756720` and `0.797222` exactly), the arm read (the same recipe with
`--cell-evidence 1`), and the ghost gate block, and applies the card's rule: **the arm's
granted-lattice label-chosen ceiling must reach `0.862637`, the existing head's own ceiling, or the
read path is refused.** The `0.0` crossing, the stage-lattice read and the per-200 wrong-cell counts
are reported beside it and decide nothing.

    .venv/Scripts/python.exe scripts/exp078_aggregate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT/"runs/exp078-control-read.json"
ARM = ROOT/"runs/exp078-read.json"
GATES = ROOT/"runs/exp078-gate-block.json"
OUT = ROOT/"runs/exp078-result.json"

TRIAL = "EXP-078"
CONTROL_STAGE = 0.756720
CONTROL_GRANTED = 0.797222
BAR = 0.862637          # EXP-040: the existing head's own label-chosen ceiling
PIXEL = 0.974763        # M48: thirty deterministic statistics at the true lattice
REQUIRED_GATES = ("corpus_valid", "run_complete", "population_identity", "label_integrity")


def condition(read, name):
    """One population's read, with the cell error recomputed from its own counts.

    `population_report` stores counts, not a rate, so the rate and the per-200 count are derived
    here from the same block the F1 comes from; nothing is copied from another population. The
    stage condition is stored under `stage_geometry`, and its `0.0` value is the report's own
    reference, which the `source_identity` gate has already compared with the committed constant.
    """
    block = read.get({"stage": "stage_geometry"}.get(name, name)) or {}
    if not block:
        return None
    known = block.get("known_cells")
    errors = int(block.get("false_positive") or 0)+int(block.get("false_negative") or 0)
    error = round(errors/known, 6) if known else None
    at_zero = block.get("f1_at_zero")
    if name == "stage":
        at_zero = (read.get("reference") or {}).get("f1_at_zero", at_zero)
    return {
        "f1_at_zero": at_zero,
        "f1_best_swept": block.get("f1_best_swept"),
        "swept_threshold": block.get("swept_threshold"),
        "per_cell_error": error,
        "wrong_cells_per_200": None if error is None else round(error*200, 2),
        "exact_boards": block.get("exact_boards"),
        "board_exact_rate": block.get("board_exact_rate"),
        "known_cells": block.get("known_cells"),
    }


def main():
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    arm = json.loads(ARM.read_text(encoding="utf-8"))
    gate_block = json.loads(GATES.read_text(encoding="utf-8"))

    c = {name: condition(control, name) for name in ("stage", "own", "oracle")}
    a = {name: condition(arm, name) for name in ("stage", "own", "oracle")}
    reproduced = {
        "stage": c["stage"]["f1_at_zero"] == CONTROL_STAGE,
        "granted": c["oracle"]["f1_at_zero"] == CONTROL_GRANTED,
    }
    if not all(reproduced.values()):
        raise SystemExit(f"the control did not reproduce the committed reads: {reproduced} "
                         f"(stage {c['stage']['f1_at_zero']}, granted {c['oracle']['f1_at_zero']})")

    ceiling = a["oracle"]["f1_best_swept"]
    gates = {name: bool(block.get("passed")) for name, block in arm["gates"].items()}
    gates["ghost_audit"] = bool(gate_block["passed"] and not gate_block["problems"])
    gates["control_reproduced"] = all(reproduced.values())
    accepted = bool(ceiling is not None and ceiling >= BAR
                    and all(gates.get(name, False) for name in REQUIRED_GATES))

    paired = []
    control_boards = {row["case"]: row["f1"] for row in control["per_board"]["stage"]}
    for row in arm["per_board"]["stage"]:
        base = control_boards.get(row["case"])
        if base is None or row["f1"] is None:
            continue
        paired.append({"case": row["case"], "client": row.get("client"),
                       "control": base, "arm": row["f1"], "delta": round(row["f1"]-base, 6)})
    deltas = [row["delta"] for row in paired]

    payload = {
        "trial": TRIAL,
        "rule": (f"accepted only if the arm's granted-lattice label-chosen ceiling reaches {BAR}, "
                 "the existing head's own ceiling, with the identity and population gates green; "
                 "the 0.0 crossing, the stage read and the wrong-cell counts are reported and do "
                 "not decide"),
        "verdict": "accepted" if accepted else "refused",
        "control": c,
        "arm": a,
        "control_reproduced": reproduced,
        "ceiling": {"bar": BAR, "arm_granted_ceiling": ceiling,
                    "delta": None if ceiling is None else round(ceiling-BAR, 6)},
        "pixel_bound": {"f1": PIXEL,
                        "gap_from_arm_ceiling": None if ceiling is None
                        else round(PIXEL-ceiling, 6)},
        "stage_read": {"control": c["stage"]["f1_at_zero"], "arm": a["stage"]["f1_at_zero"],
                       "delta": round(a["stage"]["f1_at_zero"]-CONTROL_STAGE, 6)},
        "granted_read_at_zero": {"control": CONTROL_GRANTED, "arm": a["oracle"]["f1_at_zero"],
                                 "delta": round(a["oracle"]["f1_at_zero"]-CONTROL_GRANTED, 6)},
        "paired_stage": {"mean_delta": round(sum(deltas)/max(len(deltas), 1), 6),
                         "boards_positive": sum(1 for value in deltas if value > 0),
                         "boards_negative": sum(1 for value in deltas if value < 0),
                         "boards": len(deltas)},
        "gates": gates,
        "paired": paired,
        "prediction_check": {
            "registered": ("refused; granted-lattice ceiling in 0.780-0.860; stage 0.0 read in "
                           "0.730-0.790; zero exact boards"),
            "held": {"refused": not accepted,
                     "ceiling_band": ceiling is not None and 0.780 <= ceiling <= 0.860,
                     "stage_band": 0.730 <= a["stage"]["f1_at_zero"] <= 0.790,
                     "zero_exact": a["stage"]["exact_boards"] == 0},
        },
        "limitations": ("one fit at seed 20261026, one arm, one control read; the granted lattice "
                        "is an oracle condition no product may use; the stage-lattice read is the "
                        "standing instrument, not a product path; no release, held-out accuracy or "
                        "real-image claim is made."),
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("verdict", "ceiling", "pixel_bound",
                                                    "stage_read", "granted_read_at_zero",
                                                    "paired_stage", "gates",
                                                    "prediction_check")},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
