"""EXP-082 audit: the certified support failure, checked off the committed registration.

The exact-decode arm reports `truth_supported 1/28` on the certified population. This audit asks
whether that is a property of the population or a defect in the new `--population certified` path.
It never calls `exact_decode.py` and never uses its population switch:

* certified truth is read straight from `runs/m3-occscale-registration-r2/result.json`'s committed
  ``occupied`` cells and checked by a local floor-reachability BFS - occupied cells reachable from row
  zero through 4-adjacency must equal the occupied set - so the check shares no code with the gate;
* the rejected board names are compared with the report's own list and with the report's floating-cell
  total, and one rejected board is printed row by row with the cells that cannot reach the floor;
* the held-out population is rebuilt through the committed reader path and the gate predicate
  (`exp047_exactness_price.supported`) is compared with the same BFS to show the gate path agrees with
  the independent implementation where it passes;
* the repository helper `corpus_validity.support_stats` is also evaluated, because it reports a
  different number on these boards - its rule accepts a component whose only support is material below
  it inside the same floating component. That difference is recorded here, not hidden.

Read-only: no model forward, no fit, no threshold, no checkpoint.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
import reader_trial_read as read  # noqa: E402
from tetris_vision.corpus_validity import support_stats  # noqa: E402

REGISTRATION = ROOT / "runs" / "m3-occscale-registration-r2" / "result.json"
REPORT = ROOT / "runs" / "exact-decode" / "certified-r2.json"
HELD_OUT_REPORT = ROOT / "runs" / "exact-decode" / "read-r12.json"
ROWS, COLUMNS = 20, 10


def reachable(flat):
    """Floor-reachability BFS, independent of the gate and of corpus_validity."""
    occupied = {(row, column) for row in range(ROWS) for column in range(COLUMNS)
                if flat[row * COLUMNS + column]}
    seen = {cell for cell in occupied if cell[0] == 0}
    stack = list(seen)
    while stack:
        row, column = stack.pop()
        for neighbour in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)):
            if neighbour in occupied and neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return occupied, sorted(occupied - seen)


def draw(grid, rows=7):
    return ["".join("#" if cell else "." for cell in row) for row in grid[:rows]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_bounded_job()

    registration = json.loads(REGISTRATION.read_text())
    rejected, closer_look = [], []
    helper_disagreements = 0
    for case in registration["cases"]:
        flat = [bool(value) for value in case["occupied"]]
        if not any(flat):
            continue
        occupied, missing = reachable(flat)
        helper_unsupported = support_stats(
            [[int(flat[row * COLUMNS + column]) for column in range(COLUMNS)]
             for row in range(ROWS)])["unsupported_components"] > 0
        if missing:
            rejected.append(case["sample_id"])
            helper_disagreements += int(not helper_unsupported)
            closer_look.append({"case": case["sample_id"], "occupied_cells": len(occupied),
                                "unreachable_cells": missing,
                                "rows_bottom_first": draw([[int(flat[row * COLUMNS + column])
                                                            for column in range(COLUMNS)]
                                                           for row in range(ROWS)])})

    report = json.loads(REPORT.read_text())
    report_rejected = {entry["case"] for entry in report["validation"]["unsupported_truth_boards"]}
    report_floating = sum(entry["floating_cells"] for entry in report["validation"]["unsupported_truth_boards"])
    report_boards = {board["case"] for board in report["boards"]}

    import numpy as np
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image
    import percell95_read as instrument

    rows = read.heldout_population(trial=instrument.TRIAL)
    agree = both = 0
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], instrument.SEED,
                              space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        flat = [bool(value) for value in targets_for(case.frame.state, prepared)["occupied"]
                .reshape(-1).numpy()]
        _, missing = reachable(flat)
        gate = price.supported(flat)
        agree += int((not missing) == gate)
        both += int(gate)
    held = json.loads(HELD_OUT_REPORT.read_text())

    certified_floating_total = sum(len(entry["unreachable_cells"]) for entry in closer_look)
    audit = {
        "instrument": "exp082-audit",
        "population_switch_called": False,
        "registration": str(REGISTRATION.relative_to(ROOT)),
        "certified": {
            "boards": len(report_boards),
            "registration_unreachable_boards": len(rejected),
            "registration_unreachable_cells": certified_floating_total,
            "report_unreachable_boards": len(report_rejected),
            "report_unreachable_cells": report_floating,
            "names_equal": sorted(rejected) == sorted(report_rejected),
            "boards_equal_report": len(report_boards) == 28,
            "helper_understates_boards": helper_disagreements,
            "examples": closer_look[:2],
        },
        "held_out": {
            "boards": len(rows),
            "independent_and_gate_agree": agree,
            "gate_reports_supported": both,
            "gate_matches_independent": agree == len(rows),
            "report_gate_passed": held["validation"]["truth_supported"],
        },
        "status": "passed" if (sorted(rejected) == sorted(report_rejected)
                               and certified_floating_total == report_floating
                               and len(report_boards) == 28
                               and agree == len(rows)) else "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items()
                      if key != "certified"}, indent=2))
    compact = {key: audit["certified"][key] for key in audit["certified"] if key != "examples"}
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
