"""EXP-082 audit: the certified support failure, checked off the committed registration.

The exact-decode arm reports `truth_supported 1/28` on the certified population. This audit asks
whether that is a property of the population or a defect in the new `--population certified` path.
It never calls `exact_decode.py` or its population switch:

* certified truth is read straight from `runs/m3-occscale-registration-r2/result.json`'s committed
  ``occupied`` cells, flattened bottom-first, and checked with the independent implementation
  ``corpus_validity.support_stats``;
* the rejected board names are compared with the report's own list, and one board is printed row by
  row with its floating cells named and the empty cell under each of them;
* the held-out population is rebuilt through the committed reader path and checked with both
  implementations - `corpus_validity.support_stats` and `exp047_exactness_price.supported` - to show
  the gate path agrees with an independent implementation where the gate passes.

Read-only: no model, no fit, no threshold, no checkpoint.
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


def grid_from_flat(flat):
    return [[int(bool(flat[row * COLUMNS + column])) for column in range(COLUMNS)]
            for row in range(ROWS)]


def draw(grid, rows=6):
    return ["".join("#" if cell else "." for cell in row) for row in grid[:rows]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_bounded_job()

    registration = json.loads(REGISTRATION.read_text())
    nonempty = []
    for case in registration["cases"]:
        occupied = [bool(value) for value in case["occupied"]]
        known = [bool(value) for value in case["known"]]
        if any(value and key for value, key in zip(occupied, known)):
            nonempty.append((case["sample_id"], case))

    registration_unsupported, details = [], []
    for sample_id, case in nonempty:
        grid = grid_from_flat([bool(value) for value in case["occupied"]])
        stats = support_stats(grid)
        if stats["unsupported_components"]:
            registration_unsupported.append(sample_id)
            floating = []
            for row in range(ROWS):
                for column in range(COLUMNS):
                    if not grid[row][column]:
                        continue
                    visible = grid[row][column]
                    below_empty = row == 0 or not grid[row - 1][column]
                    if below_empty:
                        floating.append({"row": row, "column": column})
            details.append({"case": sample_id, "stats": stats,
                            "occupied_cells": sum(sum(row) for row in grid),
                            "cells_with_empty_below": floating,
                            "rows_bottom_first": draw(grid)})

    report = json.loads(REPORT.read_text())
    report_unsupported = {entry["case"] for entry in report["validation"]["unsupported_truth_boards"]}
    report_boards = {board["case"] for board in report["boards"]}
    registration_boards = {sample_id for sample_id, _ in nonempty}

    held_out = json.loads(HELD_OUT_REPORT.read_text())
    import numpy as np
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image
    import percell95_read as instrument

    rows = read.heldout_population(trial=instrument.TRIAL)
    agree = both = one = 0
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], instrument.SEED,
                              space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        truth = [bool(value) for value in targets_for(case.frame.state, prepared)["occupied"]
                 .reshape(-1).numpy()]
        grid = grid_from_flat(truth)
        independent = support_stats(grid)["unsupported_components"] == 0
        gate = price.supported([bool(value) for value in np.array(grid, dtype=bool).reshape(-1)])
        agree += int(independent == gate)
        both += int(independent and gate)
        one += int(independent or gate)

    audit = {
        "instrument": "exp082-audit",
        "population_switch_called": False,
        "registration": str(REGISTRATION.relative_to(ROOT)),
        "certified": {
            "boards": len(nonempty),
            "registration_unsupported": len(registration_unsupported),
            "report_unsupported": len(report_unsupported),
            "names_equal": sorted(registration_unsupported) == sorted(report_unsupported),
            "boards_equal_report": registration_boards == report_boards,
            "unsupported_cases": details,
        },
        "held_out": {
            "boards": len(rows),
            "independent_and_gate_agree": agree,
            "both_supported": both,
            "either_supported": one,
            "gate_matches_independent": agree == len(rows),
        },
        "status": "passed" if (sorted(registration_unsupported) == sorted(report_unsupported)
                               and registration_boards == report_boards
                               and agree == len(rows)) else "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items()
                      if key != "certified"}, indent=2))
    print(json.dumps({key: audit["certified"][key] for key in
                      ("boards", "registration_unsupported", "report_unsupported",
                       "names_equal", "boards_equal_report")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
