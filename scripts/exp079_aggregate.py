#!/usr/bin/env python
"""Aggregate EXP-079: the trunk-frozen fit, against the pre-registered branch rule.

Reads the control read (which must reproduce `0.756720` and `0.797222` exactly), the arm read of
`runs/exp079-fit`, the fit's own summary (for the frozen-trunk report), and applies the card's rule
exactly as pre-registered:

    ceiling >= 0.862637            -> budget-binding
    0.837174 <= ceiling < 0.862637 -> budget-partial
    ceiling <  0.837174            -> overlap-explains

with `void` for a red required gate, a control that does not reproduce, or a frozen trunk that moved
or carried a gradient. Nothing else decides; the `0.0` crossings, the stage read and the wrong-cell
counts are reported beside it.

    .venv/Scripts/python.exe scripts/exp079_aggregate.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT/"runs/exp079-control-read.json"
ARM = ROOT/"runs/exp079-read.json"
# r2 is the evidence run; the first attempt was refused at admission because its job carried the
# wrong declared work-item count, and is retained as non-evidence rather than renamed.
FIT = ROOT/"runs/exp079-fit-r2"
EXP078 = ROOT/"runs/exp078-result.json"
OUT = ROOT/"runs/exp079-result.json"

TRIAL = "EXP-079"
CONTROL_STAGE = 0.756720
CONTROL_GRANTED = 0.797222
BUDGET_BAR = 0.862637   # EXP-078's own kill: the bar the joint arm missed
OVERLAP_BAR = 0.837174  # the control checkpoint's own granted-lattice ceiling
PIXEL = 0.974763        # M48: thirty deterministic statistics at the true lattice
REQUIRED_GATES = ("corpus_valid", "run_complete", "population_identity", "label_integrity")


def condition(read, name):
    """One population's read, with the cell error recomputed from its own counts."""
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


def branch(ceiling):
    """The pre-registered branch, applied to the one deciding number."""
    if ceiling is None:
        return None
    if ceiling >= BUDGET_BAR:
        return "budget-binding"
    if ceiling >= OVERLAP_BAR:
        return "budget-partial"
    return "overlap-explains"


def main():
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    arm = json.loads(ARM.read_text(encoding="utf-8"))
    fit = json.loads((FIT/"summary.json").read_text(encoding="utf-8"))
    earlier = json.loads(EXP078.read_text(encoding="utf-8"))

    c = {name: condition(control, name) for name in ("stage", "own", "oracle")}
    a = {name: condition(arm, name) for name in ("stage", "own", "oracle")}
    reproduced = {"stage": c["stage"]["f1_at_zero"] == CONTROL_STAGE,
                  "granted": c["oracle"]["f1_at_zero"] == CONTROL_GRANTED}
    if not all(reproduced.values()):
        raise SystemExit(f"the control did not reproduce the committed reads: {reproduced} "
                         f"(stage {c['stage']['f1_at_zero']}, granted {c['oracle']['f1_at_zero']})")

    frozen = fit.get("frozen_trunk") or {}
    freeze_held = bool(fit.get("freeze_trunk") == 1 and frozen.get("moved") == []
                       and frozen.get("gradients") == [] and frozen.get("trainable"))
    gates = {name: bool(block.get("passed")) for name, block in arm["gates"].items()}
    gates["control_reproduced"] = all(reproduced.values())
    gates["frozen_trunk_held"] = freeze_held

    ceiling = a["oracle"]["f1_best_swept"]
    selected = branch(ceiling)
    valid = freeze_held and all(gates.get(name, False) for name in REQUIRED_GATES)
    verdict = selected if (selected and valid) else "void"

    paired = []
    control_boards = {row["case"]: row["f1"] for row in control["per_board"]["stage"]}
    for row in arm["per_board"]["stage"]:
        base = control_boards.get(row["case"])
        if base is None or row["f1"] is None:
            continue
        paired.append({"case": row["case"], "client": row.get("client"), "control": base,
                       "arm": row["f1"], "delta": round(row["f1"]-base, 6)})
    deltas = [row["delta"] for row in paired]

    payload = {
        "trial": TRIAL,
        "rule": (f"budget-binding at or above {BUDGET_BAR}; overlap-explains below {OVERLAP_BAR}; "
                 f"budget-partial in [{OVERLAP_BAR}, {BUDGET_BAR}); void on a red required gate, a "
                 "control read that does not reproduce 0.756720/0.797222, or a frozen trunk that "
                 "moved or carried a gradient"),
        "verdict": verdict,
        "deciding_number": {"granted_lattice_ceiling": ceiling, "branches": {
            "budget_binding_at_or_above": BUDGET_BAR,
            "overlap_below": OVERLAP_BAR,
            "budget_partial_band": [OVERLAP_BAR, BUDGET_BAR]}},
        "control": c,
        "arm": a,
        "control_reproduced": reproduced,
        "freeze": {"held": freeze_held, "report": frozen},
        "comparisons": {
            "control_ceilings": {"granted": c["oracle"]["f1_best_swept"],
                                 "stage": c["stage"]["f1_best_swept"]},
            "arm_ceilings": {"granted": ceiling, "stage": a["stage"]["f1_best_swept"]},
            "exp078_arm_ceilings": {"granted": earlier["arm"]["oracle"]["f1_best_swept"],
                                    "stage": earlier["arm"]["stage"]["f1_best_swept"]},
            "exp078_bar": BUDGET_BAR,
            "pixel_bound": PIXEL,
            "head_only_minus_joint_same_trunk": None if ceiling is None
            else round(ceiling-earlier["arm"]["oracle"]["f1_best_swept"], 6),
        },
        "reads": {
            "stage": {"control": c["stage"]["f1_at_zero"], "arm": a["stage"]["f1_at_zero"],
                      "delta": round(a["stage"]["f1_at_zero"]-CONTROL_STAGE, 6)},
            "granted": {"control": CONTROL_GRANTED, "arm": a["oracle"]["f1_at_zero"],
                        "delta": round(a["oracle"]["f1_at_zero"]-CONTROL_GRANTED, 6)},
            "wrong_cells_per_200": {
                "control": {"stage": c["stage"]["wrong_cells_per_200"],
                            "granted": c["oracle"]["wrong_cells_per_200"]},
                "arm": {"stage": a["stage"]["wrong_cells_per_200"],
                        "granted": a["oracle"]["wrong_cells_per_200"]},
                "exp078_arm": {"stage": earlier["arm"]["stage"]["wrong_cells_per_200"],
                               "granted": earlier["arm"]["oracle"]["wrong_cells_per_200"]}},
            "exact_boards": {"control_stage": c["stage"]["exact_boards"],
                             "arm_stage": a["stage"]["exact_boards"]},
        },
        "paired_stage": {"mean_delta": round(sum(deltas)/max(len(deltas), 1), 6),
                         "boards_positive": sum(1 for value in deltas if value > 0),
                         "boards_negative": sum(1 for value in deltas if value < 0),
                         "boards": len(deltas)},
        "gates": gates,
        "paired": paired,
        "prediction_check": {
            "registered": ("overlap-explains; granted-lattice ceiling in 0.720-0.835; stage 0.0 read "
                           "in 0.700-0.760; zero exact boards"),
            "held": {"overlap": verdict == "overlap-explains",
                     "ceiling_band": ceiling is not None and 0.720 <= ceiling <= 0.835,
                     "stage_band": 0.700 <= a["stage"]["f1_at_zero"] <= 0.760,
                     "zero_exact": a["stage"]["exact_boards"] == 0},
        },
        "limitations": ("one fit at seed 20261026, one arm, one control read; the frozen trunk is "
                        "EXP-078's patch-trained trunk, not the control's, so the 0.709210 same-trunk "
                        "delta is the direct capacity measurement and 0.837174 is cross-trunk; the "
                        "granted lattice is an oracle condition no product may use; no release, "
                        "held-out accuracy or real-image claim is made."),
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("verdict", "deciding_number", "comparisons",
                                                    "reads", "paired_stage", "gates", "freeze",
                                                    "prediction_check")},
                     indent=2, sort_keys=True))
    return 0 if verdict != "void" else 2


if __name__ == "__main__":
    sys.exit(main())
