"""EXP-130: does one label-free invariant fix most of the frame?

The `166` boxes prove square cells in every declared group (a `10x20` playfield, aspect
`0.5021` measured where `0.5000` is exact), while the read's own basis is measurably non-square.
So this arm forces

    |u| = |v| = sqrt(|u| |v|)        # geometric mean, directions and signs kept
    origin unchanged

and re-scores EXP-129's ``frame_error_cells``.  Nothing is fitted, no forward pass runs, and no
label is read at inference: the invariant is a property the boxes already establish, and the box
is used only as the metric.

Kill, stated before the run: the arm is refused unless it beats the stage frame error in at
least `5` of the `6` groups and worsens no group by more than `0.25` cells.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from exp129_frame_audit import frame_terms

GROUPS_REQUIRED = 5
WORST_ALLOWED = 0.25


def square_basis(lattice):
    """The same basis with both lengths set to their geometric mean."""
    origin = np.asarray(lattice["origin"], dtype=np.float64)
    u = np.asarray(lattice["u"], dtype=np.float64)
    v = np.asarray(lattice["v"], dtype=np.float64)
    length = float(np.sqrt(np.linalg.norm(u) * np.linalg.norm(v)))
    return {"origin": list(map(float, origin)),
            "u": list(map(float, u / np.linalg.norm(u) * length)),
            "v": list(map(float, v / np.linalg.norm(v) * length))}


def summarise(values):
    return {"boards": len(values), "median": statistics.median(values),
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/exp129-frame-audit.json")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp130-square-basis.json")
    arguments = parser.parse_args(argv)

    audit = json.loads(arguments.audit.read_text(encoding="utf-8"))
    boards = audit["boards"]
    stage, square, per_board = [], [], []
    groups = {}
    for board in boards:
        arm = dict(board)
        arm.update(frame_terms(square_basis(board["read"]), board["label"]))
        stage.append(board["frame_error_cells"])
        square.append(arm["frame_error_cells"])
        entry = {"sample_id": board["sample_id"], "group": board["group"],
                 "stage": board["frame_error_cells"], "square": arm["frame_error_cells"],
                 "stage_pitch_x": board["pitch_error_x"], "stage_pitch_y": board["pitch_error_y"],
                 "square_pitch_x": arm["pitch_error_x"], "square_pitch_y": arm["pitch_error_y"]}
        per_board.append(entry)
        groups.setdefault(board["group"], []).append(entry)

    table, better = {}, []
    for name, entries in sorted(groups.items(), key=lambda pair: -len(pair[1])):
        staged = [entry["stage"] for entry in entries]
        squared = [entry["square"] for entry in entries]
        change = statistics.median(squared) - statistics.median(staged)
        table[name] = {"boards": len(entries), "stage": summarise(staged),
                       "square": summarise(squared), "median_change_cells": change,
                       "boards_improved": sum(1 for entry in entries if entry["square"] < entry["stage"])}
        if change < 0:
            better.append(name)

    worst = max(table[name]["median_change_cells"] for name in table)
    verdict = ("square-basis-admitted"
               if len(better) >= GROUPS_REQUIRED and worst <= WORST_ALLOWED
               else "square-basis-refused")
    report = {
        "experiment": "EXP-130",
        "question": "does forcing |u| = |v| = sqrt(|u||v|) cut the frame error without fitting?",
        "audit": {"path": str(arguments.audit.relative_to(ROOT)), "git": audit["git"],
                  "checkpoint": audit["checkpoint"]},
        "invariant": "|u| = |v| = sqrt(|u| |v|), origin and both signs unchanged",
        "population": {"boards": len(boards), "groups": len(table)},
        "groups": table,
        "overall": {"stage": summarise(stage), "square": summarise(square),
                    "median_change_cells": statistics.median(square) - statistics.median(stage)},
        "kill": {"rule": (f"beats the stage error in at least {GROUPS_REQUIRED} of the groups and "
                          f"worsens none by more than {WORST_ALLOWED} cells"),
                 "groups_improved": better, "worst_group_change_cells": worst,
                 "verdict": verdict},
        "boards": per_board,
        "scope": ("Arithmetic on EXP-129's stored lattices. No forward pass, no fit, no cell label; "
                  "a frame result only."),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in ("overall", "kill")}, indent=1))
    for name, stats in table.items():
        print(f"{name:22s} {stats['boards']:3d} stage {stats['stage']['median']:6.3f} "
              f"square {stats['square']['median']:6.3f} change {stats['median_change_cells']:+6.3f} "
              f"improved {stats['boards_improved']:3d}")
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
