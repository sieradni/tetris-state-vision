"""EXP-118: the residual under truth - is the floor concentration the read's or the population's?

EXP-117 put the `64`-cell gap in the floor rows and the middle columns, and named what it
could not separate: the floor is also where occupancy is densest. This pass conditions every
wrong cell on its truth class and asks whether the concentration survives.

The record already has two conditional rates, because it has two error classes: of `158,154`
occupied truth cells `314` are read empty, and of `604,246` empty truth cells `413` are read
occupied. A stratum `S` is therefore *predicted by the population* to hold
`expected(S) = N_occupied(S) * 314/158,154 + N_empty(S) * 413/604,246` wrong cells, and its
**excess** `observed(S) - expected(S)` is the part the truth classes do not explain. The
pre-registered verdict is `exp118-residual-read` iff a local stratum's excess reaches the `64`
cells EXP-117 found, else `exp118-residual-population`.

The pass is recompute-only: EXP-113's reconcile path is imported unchanged on EXP-111's frozen
model with `refit: false`, the census is read memory-mapped, and nothing is rendered, fitted or
re-decoded under a different rule. Every "oracle point" is a bound - what the requirement would
read if that stratum's excess were removed for free - never a lever; the client crosses are
separability bounds, never local answers.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import numpy as np  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
import exp112_variance as census  # noqa: E402
import exp111_admission as prev  # noqa: E402
import exp117_cell_residual as residual  # noqa: E402

CARD = "EXP-118"
CARD_COMMIT = "D69FF87"
ROWS = residual.ROWS
COLUMNS = residual.COLUMNS
CELLS = residual.CELLS
REQUIREMENT = residual.REQUIREMENT
TOLERANCE = 1e-6
TOP = 5
GAP = 64
RECORDED = residual.RECORDED
# EXP-117's committed class totals, docs/exp117-cell-residual-r1.json.
RECORDED_117 = {"known": 762400, "wrong": 727, "false_negative": 314, "false_positive": 413,
                "occupied": 158154, "empty": 604246}


def say(message):
    print(message, flush=True)


def close(value, recorded, tolerance=TOLERANCE):
    if recorded == 0:
        return abs(value) <= tolerance
    return abs(value - recorded) <= tolerance * abs(recorded)


class Rates:
    """The population's two measured truth-class rates, and the totals they predict."""

    def __init__(self, occupied_total, empty_total, false_negative, false_positive,
                 total_wrong, known_total, boards):
        self.occupied = occupied_total
        self.empty = empty_total
        self.rate_occupied = false_negative / occupied_total
        self.rate_empty = false_positive / empty_total
        self.total_wrong = total_wrong
        self.known_total = known_total
        self.boards = boards

    def entry(self, name, cells, occupied, empty, observed, false_negative, false_positive):
        expected = occupied * self.rate_occupied + empty * self.rate_empty
        excess = observed - expected
        return {
            "stratum": name, "cells": int(cells),
            "occupied_cells": int(occupied), "empty_cells": int(empty),
            "observed": int(observed), "false_negative": int(false_negative),
            "false_positive": int(false_positive),
            "expected": float(expected), "excess": float(excess),
            "excess_per_board": float(excess) / self.boards,
            "excess_share_of_cells": (float(excess) / cells) if cells else None,
            "rate_occupied": (float(false_negative) / occupied) if occupied else None,
            "rate_empty": (float(false_positive) / empty) if empty else None,
            "excess_in_poisson_units": ((float(excess) / math.sqrt(expected)) if expected else None),
            "oracle_point": float(self.total_wrong - max(0.0, excess)) / self.known_total,
            "repairs_gap": bool(excess >= GAP),
        }

    def listed(self, names, cells, occupied, empty, observed, false_negative, false_positive):
        return [self.entry(str(name), int(cells[index]), int(occupied[index]),
                           int(empty[index]), int(observed[index]),
                           int(false_negative[index]), int(false_positive[index]))
                for index, name in enumerate(names)]

    def by_class(self, names, occupied, empty, false_negative, false_positive):
        """Each name split into its occupied and its empty truth-class stratum."""
        entries = []
        for index, name in enumerate(names):
            occupied_cells, empty_cells = int(occupied[index]), int(empty[index])
            negative, positive = int(false_negative[index]), int(false_positive[index])
            entries.append(self.entry(f"{name}-occupied", occupied_cells, occupied_cells, 0,
                                      negative, negative, 0))
            entries.append(self.entry(f"{name}-empty", empty_cells, 0, empty_cells,
                                      positive, 0, positive))
        return entries


def table(label, entries):
    order = sorted(range(len(entries)), key=lambda index: -entries[index]["excess"])
    return {"family": label, "members": len(entries),
            "best": entries[order[0]],
            "top": [entries[index] for index in order[:TOP]],
            "members_with_positive_excess": int(sum(entry["excess"] > 0 for entry in entries)),
            "excess_sum": float(sum(entry["excess"] for entry in entries))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=900)
    args = parser.parse_args()
    require_bounded_job()
    started = time.monotonic()

    import torch
    prev.base.single_thread(torch)
    residual.recon.model_global = residual.recon.load_model()

    cells = residual.collect()
    wrong, truth, client = cells["wrong"], cells["truth"], cells["client"]
    boards = wrong.shape[0]
    known_total = int(boards * CELLS)
    wrong_total = int(wrong.sum())
    occupied_total = int(truth.sum())
    empty_total = known_total - occupied_total
    false_negative = int((wrong & truth).sum())
    false_positive = int((wrong & ~truth).sum())
    point = wrong_total / known_total
    rates = Rates(occupied_total, empty_total, false_negative, false_positive, wrong_total,
                  known_total, boards)
    say(f"cells: {known_total} known, {wrong_total} wrong ({false_negative} false negatives, "
        f"{false_positive} false positives), point {point:.12f}")
    say(f"conditional rates: occupied {rates.rate_occupied:.9f}, empty {rates.rate_empty:.9f}, "
        f"ratio {rates.rate_occupied / rates.rate_empty:.3f}x")

    interval = census.clustered(cells["scored"], census.CENSUS_GROUPS)
    reproduced = {"point": point, "lower": interval["lower"], "upper": interval["upper"],
                  "boards": boards, "clusters": interval["clusters"],
                  "decoded_exact": cells["exact"], "known": known_total, "wrong": wrong_total,
                  "false_negative": false_negative, "false_positive": false_positive,
                  "occupied": occupied_total, "empty": empty_total}
    control = {"recorded": RECORDED, "recorded_classes": RECORDED_117,
               "reproduced": reproduced, "tolerance": TOLERANCE}
    passes = all(close(reproduced[key], RECORDED[key]) for key in ("point", "lower", "upper"))
    passes = passes and reproduced["boards"] == RECORDED["boards"]
    passes = passes and reproduced["clusters"] == RECORDED["clusters"]
    passes = passes and reproduced["decoded_exact"] == RECORDED["decoded_exact"]
    passes = passes and reproduced["known"] == RECORDED["known"]
    passes = passes and reproduced["wrong"] == RECORDED["wrong"]
    passes = passes and all(reproduced[key] == RECORDED_117[key] for key in
                            ("false_negative", "false_positive", "occupied", "empty"))
    control["passes"] = bool(passes)
    say(f"control {'passed' if passes else 'FAILED'}: point {point:.9f} "
        f"[{interval['lower']:.9f}, {interval['upper']:.9f}], {false_negative} false negatives, "
        f"{false_positive} false positives")

    expected_total = occupied_total * rates.rate_occupied + empty_total * rates.rate_empty
    capacity = int(math.floor(REQUIREMENT * known_total))
    if (capacity + 1) / known_total <= REQUIREMENT:
        capacity += 1
    gap = wrong_total - capacity
    arithmetic = {
        "known_cells": known_total, "wrong_cells": wrong_total, "point": point,
        "requirement": REQUIREMENT, "ratio_to_requirement": point / REQUIREMENT,
        "admitted_wrong_cells_at_most": capacity, "gap_cells": gap,
        "occupied_cells": occupied_total, "empty_cells": empty_total,
        "false_negative_cells": false_negative, "false_positive_cells": false_positive,
        "rate_occupied": rates.rate_occupied, "rate_empty": rates.rate_empty,
        "ratio_of_rates": rates.rate_occupied / rates.rate_empty,
        "expected_cells_total": float(expected_total),
        "identity_residual_cells": float(wrong_total - expected_total),
        "rule": "the excess sums to zero over a partition: it attributes the errors the truth "
                "classes do predict to the population and leaves the rest to the read",
    }
    say(f"arithmetic: class-predicted {expected_total:.1f} of {wrong_total}, identity residual "
        f"{wrong_total - expected_total:.6f}, gap {gap} cells")

    # ---- the partition: rows, columns, boards and positions --------------------------------
    grid_wrong = wrong.reshape(boards, ROWS, COLUMNS)
    grid_truth = truth.reshape(boards, ROWS, COLUMNS)
    cell_wrong = grid_wrong.sum(axis=0)
    cell_occupied = grid_truth.sum(axis=0)
    cell_negative = (grid_wrong & grid_truth).sum(axis=0)
    cell_positive = (grid_wrong & ~grid_truth).sum(axis=0)
    row_cells = boards * COLUMNS
    column_cells = boards * ROWS
    row_occupied = cell_occupied.sum(axis=1)
    column_occupied = cell_occupied.sum(axis=0)
    rows = rates.listed([str(index) for index in range(ROWS)], [row_cells] * ROWS,
                        row_occupied, row_cells - row_occupied,
                        cell_wrong.sum(axis=1), cell_negative.sum(axis=1),
                        cell_positive.sum(axis=1))
    columns = rates.listed([str(index) for index in range(COLUMNS)], [column_cells] * COLUMNS,
                            column_occupied, column_cells - column_occupied,
                            cell_wrong.sum(axis=0), cell_negative.sum(axis=0),
                            cell_positive.sum(axis=0))
    positions = rates.listed([f"row{index // COLUMNS}-col{index % COLUMNS}"
                               for index in range(CELLS)], [boards] * CELLS,
                              cell_occupied.ravel(), boards - cell_occupied.ravel(),
                              cell_wrong.ravel(), cell_negative.ravel(), cell_positive.ravel())
    flat_wrong = grid_wrong.reshape(boards, CELLS)
    flat_truth = grid_truth.reshape(boards, CELLS)
    per_board = rates.listed([f"board {index}" for index in range(boards)],
                              np.full(boards, CELLS), flat_truth.sum(axis=1),
                              CELLS - flat_truth.sum(axis=1), flat_wrong.sum(axis=1),
                              (flat_wrong & flat_truth).sum(axis=1),
                              (flat_wrong & ~flat_truth).sum(axis=1))

    local_tables = {"position": table("position", positions), "row": table("row", rows),
                     "column": table("column", columns), "board": table("board", per_board)}
    local_tables["row_x_truth"] = table("row_x_truth", rates.by_class(
        [f"row{index}" for index in range(ROWS)], row_occupied, row_cells - row_occupied,
        cell_negative.sum(axis=1), cell_positive.sum(axis=1)))
    local_tables["column_x_truth"] = table("column_x_truth", rates.by_class(
        [f"column{index}" for index in range(COLUMNS)], column_occupied,
        column_cells - column_occupied, cell_negative.sum(axis=0), cell_positive.sum(axis=0)))
    local_tables["position_x_truth"] = table("position_x_truth", rates.by_class(
        [f"row{index // COLUMNS}-col{index % COLUMNS}" for index in range(CELLS)],
        cell_occupied.ravel(), boards - cell_occupied.ravel(), cell_negative.ravel(),
        cell_positive.ravel()))
    for name, data in local_tables.items():
        best = data["best"]
        say(f"local {name}: best {best['stratum']} observed {best['observed']} vs expected "
            f"{best['expected']:.2f}, excess {best['excess']:.2f} "
            f"({'repairs the gap' if best['repairs_gap'] else 'short of the gap'})")

    # ---- separability: each client and its crosses ----------------------------------------
    by_client, client_tables = {}, {}
    for name in sorted(set(client.tolist())):
        selected = client == name
        member_boards = int(np.count_nonzero(selected))
        member_wrong, member_truth = grid_wrong[selected], grid_truth[selected]
        member_occupied = int(member_truth.sum())
        by_client[name] = rates.entry(name, member_boards * CELLS, member_occupied,
                                      member_boards * CELLS - member_occupied,
                                      int(member_wrong.sum()),
                                      int((member_wrong & member_truth).sum()),
                                      int((member_wrong & ~member_truth).sum()))
        by_client[name]["boards"] = member_boards
        member = [int(member_occupied), int(member_wrong.sum()),
                  int((member_wrong & member_truth).sum()),
                  int((member_wrong & ~member_truth).sum())]
        row_wrong = member_wrong.sum(axis=0)
        row_truth = member_truth.sum(axis=0)
        row_negative = (member_wrong & member_truth).sum(axis=0)
        row_positive = (member_wrong & ~member_truth).sum(axis=0)
        client_tables[f"{name}_x_row"] = table(f"{name}_x_row", rates.listed(
            [f"{name}-row{index}" for index in range(ROWS)],
            [member_boards * COLUMNS] * ROWS, row_truth.sum(axis=1),
            member_boards * COLUMNS - row_truth.sum(axis=1), row_wrong.sum(axis=1),
            row_negative.sum(axis=1), row_positive.sum(axis=1)))
        client_tables[f"{name}_x_column"] = table(f"{name}_x_column", rates.listed(
            [f"{name}-column{index}" for index in range(COLUMNS)],
            [member_boards * ROWS] * COLUMNS, row_truth.sum(axis=0),
            member_boards * ROWS - row_truth.sum(axis=0), row_wrong.sum(axis=0),
            row_negative.sum(axis=0), row_positive.sum(axis=0)))
        say(f"client {name}: {member[1]} wrong cells, {member[0]} occupied, "
            f"excess {by_client[name]['excess']:.2f}")

    floor = table("floor", rates.listed(
        ["rows 0-4"], [5 * row_cells], [int(cell_occupied[:5].sum())],
        [5 * row_cells - int(cell_occupied[:5].sum())], [int(cell_wrong[:5].sum())],
        [int(cell_negative[:5].sum())], [int(cell_positive[:5].sum())]))
    middle = table("middle", rates.listed(
        ["columns 3-7"], [5 * column_cells], [int(cell_occupied[:, 3:8].sum())],
        [5 * column_cells - int(cell_occupied[:, 3:8].sum())], [int(cell_wrong[:, 3:8].sum())],
        [int(cell_negative[:, 3:8].sum())], [int(cell_positive[:, 3:8].sum())]))
    identity_deviation = max(abs(float(sum(entry["excess"] for entry in family)))
                            for family in (rows, columns, per_board, positions))
    decomposition = {
        "floor": floor["best"], "middle": middle["best"],
        "rows": [{"row": entry["stratum"], "cells": entry["cells"],
                  "occupied_cells": entry["occupied_cells"], "observed": entry["observed"],
                  "expected": entry["expected"], "excess": entry["excess"]} for entry in rows],
        "excess_identity_max_deviation_cells": identity_deviation,
        "identity_note": "the excess decomposes the same wrong cells, so it sums to zero over each "
                         "partition of the census; the deviation is a check, not a finding",
    }
    floor_share = floor["best"]["excess"] / gap if gap else None
    say(f"floor: {floor['best']['observed']} observed vs {floor['best']['expected']:.2f} "
        f"class-predicted, excess {floor['best']['excess']:.2f} cells "
        f"({floor_share:.3f}x the gap)")

    # ---- the pre-registered verdict ------------------------------------------------------
    local_best = {name: data["best"]["excess"] for name, data in local_tables.items()}
    reaching = {name: data["best"]["stratum"] for name, data in local_tables.items()
                if data["best"]["excess"] >= GAP}
    best_name = max(local_best, key=lambda name: local_best[name])
    verdict = ("exp118-control-failed" if not control["passes"] else
               "exp118-residual-read" if reaching else "exp118-residual-population")
    decision = {
        "verdict": verdict,
        "local_families_reaching_the_gap": reaching,
        "best_local_family": best_name,
        "best_local_stratum": local_tables[best_name]["best"],
        "cells_still_needed_from_that_stratum": max(0.0, gap - local_best[best_name]),
        "gap_cells": gap,
        "rule": "read iff some local stratum's excess over the population's truth-class "
                "prediction is >= the gap; client crosses are separability bounds and are never "
                "counted as local",
    }
    say(f"verdict {verdict}: best local {best_name} "
        f"({local_tables[best_name]['best']['stratum']}) excess "
        f"{local_best[best_name]:.2f} of the {gap} cells")

    report = {
        "instrument": "exp118-truth-conditioned", "card": CARD, "card_commit": CARD_COMMIT,
        "replaces": "nothing: EXP-117's attribution stands as written",
        "revises": "nothing: EXP-112's, EXP-115's, EXP-116's and EXP-117's verdicts stand",
        "declared": {
            "census": "runs/exp112/census, all 5,184 rows", "scored_boards": boards,
            "clusters": int(interval["clusters"]), "requirement": REQUIREMENT,
            "model": "runs/exp111/model.npz", "refit": False,
            "decoder": "EXP-082's committed exact support decode, imported through EXP-113",
            "local_families": ["position", "row", "column", "board", "row_x_truth",
                               "column_x_truth", "position_x_truth"],
            "separability_families": ["client", "client_x_row", "client_x_column"],
            "null_model": "the population's two measured truth-class rates, never a fitted null",
            "declared_ceiling": args.declared_ceiling,
        },
        "control": control, "arithmetic": arithmetic, "decomposition": decomposition,
        "local": local_tables, "separability": {"client": by_client, **client_tables},
        "floor_and_middle": {"floor": floor, "middle": middle},
        "decision": decision, "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    import subprocess
    report["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"report {path.as_posix()} at {report['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
