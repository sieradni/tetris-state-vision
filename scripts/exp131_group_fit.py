"""EXP-131: one four-number correction, fitted on one client and decided by the other four.

The correction is applied to the read's own lattice and uses nothing else:

    u' = s_x * u          v' = s_y * v          origin' = origin + o_x*u + o_y*v

It is fitted on the `115` boards of the fit population (`113` `tetrio-singleplayer` plus the
`2` `blueprint` boards, which cannot decide anything) by deterministic coordinate descent on
``frame_error_cells``, then applied **unchanged** to all `166`.  The `51` boards of
`tetrio-tetra-league`, `tetrio-quickplay`, `fourtris` and `fourwide` decide.

The pre-flight arithmetic AGENTS requires is computed and printed before the score is read: the
fitted correction's mean predicted magnitude against the deciding population's already-measured
mean origin offset.  A ratio at or above `2.0` refuses the card before the fit is trusted.

Kill, stated before the run: refused if the held-out `frame_error_cells` misses the `0.05`-cell
improvement on both the stage arm and EXP-130's, or if any held-out group is worse than stage.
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
from exp130_square_basis import square_basis

FIT_GROUPS = ("tetrio-singleplayer", "blueprint")
DECIDING_GROUPS = ("tetrio-tetra-league", "tetrio-quickplay", "fourtris", "fourwide")
MARGIN, RATIO_LIMIT = 0.05, 2.0
GRID = {"s_x": (0.85, 1.35), "s_y": (0.85, 1.35), "o_x": (-3.0, 3.0), "o_y": (-3.0, 3.0)}
PASSES, STEPS = 4, 12


def correct(lattice, parameters):
    origin = np.asarray(lattice["origin"], dtype=np.float64)
    u = np.asarray(lattice["u"], dtype=np.float64)
    v = np.asarray(lattice["v"], dtype=np.float64)
    return {"origin": list(map(float, origin + parameters["o_x"] * u + parameters["o_y"] * v)),
            "u": list(map(float, parameters["s_x"] * u)),
            "v": list(map(float, parameters["s_y"] * v))}


def preflight_arithmetic(parameters, boards):
    """The declared pre-flight, computed entirely in cell units.

    The correction shifts the origin by `(o_x, o_y)` *read cells* by construction, so its
    predicted magnitude is `sqrt(o_x^2 + o_y^2)` cells.  The population's own measured offset is
    `|origin_offset_cells|`, also cells.  Comparing a pixel-space quantity with a cell-space one
    is the defect V-360 records, so both sides are asserted to be cells here.
    """
    predicted = float(np.hypot(parameters["o_x"], parameters["o_y"]))
    measured = float(np.mean([float(np.linalg.norm(np.asarray(board["origin_offset_cells"])))
                              for board in boards]))
    ratio = predicted / measured if measured > 0 else float("inf")
    applied = []
    for board in boards:
        origin = np.asarray(board["read"]["origin"], dtype=np.float64)
        u = np.asarray(board["read"]["u"], dtype=np.float64)
        v = np.asarray(board["read"]["v"], dtype=np.float64)
        length = float(np.linalg.norm(u))
        applied.append(float(np.linalg.norm(parameters["o_x"] * u + parameters["o_y"] * v)
                             / length) ** 2)
    return {"predicted_mean_magnitude_cells": predicted,
            "measured_mean_offset_cells": measured, "ratio": ratio,
            "limit": RATIO_LIMIT, "refused": ratio >= RATIO_LIMIT,
            "rms_origin_shift_cells": float(np.sqrt(np.mean(applied)))}


def score(boards, parameters):
    return float(np.mean([frame_terms(correct(board["read"], parameters), board["label"])
                          ["frame_error_cells"] ** 2 for board in boards]) ** 0.5)


def fit(boards):
    """Deterministic coordinate descent: no seed, no random restart."""
    parameters = {"s_x": 1.0, "s_y": 1.0, "o_x": 0.0, "o_y": 0.0}
    best = score(boards, parameters)
    for _ in range(PASSES):
        for key in ("s_x", "s_y", "o_x", "o_y"):
            low, high = GRID[key]
            for value in np.linspace(low, high, STEPS):
                candidate = dict(parameters, **{key: float(value)})
                value_score = score(boards, candidate)
                if value_score < best - 1e-12:
                    best, parameters = value_score, candidate
    return parameters, best


def summarise(values):
    return {"boards": len(values), "median": statistics.median(values),
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/exp129-frame-audit.json")
    parser.add_argument("--square", type=Path, default=ROOT / "docs/exp130-square-basis.json")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp131-group-fit.json")
    arguments = parser.parse_args(argv)

    audit = json.loads(arguments.audit.read_text(encoding="utf-8"))
    square = json.loads(arguments.square.read_text(encoding="utf-8"))
    square_error = {board["sample_id"]: board["square"] for board in square["boards"]}
    boards = audit["boards"]
    fit_boards = [board for board in boards if board["group"] in FIT_GROUPS]
    deciding = [board for board in boards if board["group"] in DECIDING_GROUPS]

    parameters, fit_score = fit(fit_boards)

    # Pre-flight arithmetic, in one unit, before the held-out score is read (V-360).
    preflight = preflight_arithmetic(parameters, deciding)
    print(json.dumps({"fitted": parameters, "fit_rms": fit_score, "preflight": preflight}, indent=1))

    rows, groups = [], {}
    for board in boards:
        entry = {"sample_id": board["sample_id"], "group": board["group"],
                 "stage": board["frame_error_cells"],
                 "square": square_error[board["sample_id"]],
                 "fit": frame_terms(correct(board["read"], parameters), board["label"])
                        ["frame_error_cells"]}
        rows.append(entry)
        groups.setdefault(board["group"], []).append(entry)

    table, held_improved = {}, []
    for name, entries in sorted(groups.items(), key=lambda pair: -len(pair[1])):
        staged = [entry["stage"] for entry in entries]
        squared = [entry["square"] for entry in entries]
        fitted = [entry["fit"] for entry in entries]
        change = statistics.median(fitted) - statistics.median(staged)
        against_square = statistics.median(fitted) - statistics.median(squared)
        table[name] = {"boards": len(entries), "role": "fit" if name in FIT_GROUPS else "deciding",
                       "stage": summarise(staged), "square": summarise(squared),
                       "fit": summarise(fitted), "change_vs_stage": change,
                       "change_vs_square": against_square}
        if name in DECIDING_GROUPS and change < -MARGIN and against_square < -MARGIN:
            held_improved.append(name)

    held_stage = statistics.median([entry["stage"] for entry in rows if entry["group"] in DECIDING_GROUPS])
    held_square = statistics.median([entry["square"] for entry in rows if entry["group"] in DECIDING_GROUPS])
    held_fit = statistics.median([entry["fit"] for entry in rows if entry["group"] in DECIDING_GROUPS])
    harmed = [name for name in DECIDING_GROUPS if table[name]["change_vs_stage"] > 0]
    verdict = ("refused-preflight" if preflight["refused"] else
               "correction-admitted" if len(held_improved) == len(DECIDING_GROUPS) and not harmed
               else "correction-refused")
    report = {
        "experiment": "EXP-131",
        "question": "does a four-number correction fitted on one client transfer to four it never saw?",
        "inputs": {"audit": str(arguments.audit.relative_to(ROOT)),
                   "square": str(arguments.square.relative_to(ROOT)),
                   "git": audit["git"], "checkpoint": audit["checkpoint"]},
        "correction": "u' = s_x u, v' = s_y v, origin' = origin + o_x u + o_y v",
        "fitted": parameters, "fit_rms_cells": fit_score,
        "preflight": preflight,
        "population": {"fit": len(fit_boards), "deciding": len(deciding),
                       "fit_groups": list(FIT_GROUPS), "deciding_groups": list(DECIDING_GROUPS)},
        "groups": table,
        "heldout": {"stage_median": held_stage, "square_median": held_square,
                    "fit_median": held_fit,
                    "change_vs_stage": held_fit - held_stage,
                    "change_vs_square": held_fit - held_square,
                    "groups_improved_over_both": held_improved, "groups_harmed": harmed},
        "kill": {"rule": (f"must improve the held-out median by more than {MARGIN} cells on both the "
                          f"stage arm and EXP-130's, and harm no held-out group"),
                 "verdict": verdict},
        "boards": rows,
        "scope": ("Arithmetic on EXP-129's stored lattices. No forward pass, no cell label, and the "
                  "fit group decides nothing."),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in ("heldout", "kill")}, indent=1))
    for name, stats in table.items():
        print(f"{name:22s} {stats['role']:8s} {stats['boards']:3d} stage {stats['stage']['median']:6.3f} "
              f"square {stats['square']['median']:6.3f} fit {stats['fit']['median']:6.3f} "
              f"change {stats['change_vs_stage']:+6.3f}")
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
