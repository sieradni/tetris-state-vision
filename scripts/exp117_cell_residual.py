"""EXP-117: the residual census - the `64` cells that separate this read from the requirement.

EXP-116 closed the corpus route by arithmetic: admission needs a read `>= 8.7%` better at *any*
corpus size. This pass writes the same gap in the units the read is actually scored in, and asks
where it sits.

`3,812` representable boards x `200` known cells = `762,400` cells; the read gets `727` of them
wrong (`727 / 762,400 = 0.000953568`), and the committed requirement `0.000870657` admits at most
`663` wrong cells. The gap is therefore **`64` cells**, `8.8%` of this read's errors - a small,
countable thing, unlike "`19.8%` better". The question the card asks is whether those `64` cells
are concentrated in a **local** stratum (one cell position of `200`, one row of `20`, one column
of `10`, one board of `3,812`) whose complete repair would close them, or whether they are
diffuse across all of them.

The pass is recompute-only: EXP-113's reconcile path is imported unchanged (`margins` ->
`decode_exact`) on EXP-111's frozen model with `refit: false`, the committed census is read
memory-mapped, and nothing is rendered, fitted, or re-decoded under a different rule.

Every "oracle point" in the report is a bound, not a lever: it is what the requirement would read
if every wrong cell in that stratum were corrected for free. Whole-population strata (a client, a
view, an error type) are reported as such bounds and are never counted as a local repair.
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
from exact_decode import decode_exact  # noqa: E402
import exp113_partial_decode as recon  # noqa: E402
import exp112_variance as census  # noqa: E402
import exp111_admission as prev  # noqa: E402

CARD = "EXP-117"
CARD_COMMIT = "4c01ccc"
CELLS = recon.CELLS
COLUMNS = recon.W
ROWS = recon.H
REQUIREMENT = prev.REQUIREMENT
NEAR_CELLS = prev.NEAR_CELLS
TOLERANCE = 1e-6
TOP = 5
# EXP-112's committed report, docs/exp112-variance-r1.json.
RECORDED = {"point": 0.0009535676810073452, "lower": 0.0008493788449372147,
            "upper": 0.0010613297305997126, "boards": 3812, "clusters": 1728,
            "decoded_exact": 3407, "known": 762400, "wrong": 727}


def say(message):
    print(message, flush=True)


def close(value, recorded, tolerance=TOLERANCE):
    if recorded == 0:
        return abs(value) <= tolerance
    return abs(value - recorded) <= tolerance * abs(recorded)


def collect():
    """Decode every scored census board as EXP-113's reconcile decoded it, and keep the cells."""
    store = census.open_census()
    wrong, margin, truth, client, view, groups, displacement = [], [], [], [], [], [], []
    scored, exact = [], 0
    skipped_mask = unsupported = 0
    for index in range(census.BOARDS):
        known = np.asarray(store["known"][index], dtype=bool)
        if int(np.count_nonzero(known)) != CELLS:
            skipped_mask += 1
            continue
        if not bool(store["truth_supported"][index]):
            unsupported += 1
            continue
        signed, _ = recon.margins(store, index)
        _, board, _, _ = decode_exact(signed)
        board = np.asarray(board, dtype=bool)
        labels = np.asarray(store["labels"][index], dtype=bool)
        miss = board != labels
        wrong.append(miss)
        margin.append(np.asarray(signed, dtype=np.float32))
        truth.append(labels)
        client.append(str(store["client"][index]))
        view.append(int(store["view"][index]))
        groups.append(int(store["group"][index]))
        displacement.append(float(store["stage_displacement"][index]))
        scored.append({"group": int(store["group"][index]), "wrong_after": int(miss.sum()),
                       "known": int(known.sum())})
        exact += 0 if miss.any() else 1
        if (index + 1) % 512 == 0:
            say(f"scored {index + 1}/{census.BOARDS} rows")
    return {"wrong": np.stack(wrong), "margin": np.stack(margin), "truth": np.stack(truth),
            "client": np.asarray(client), "view": np.asarray(view), "group": np.asarray(groups),
            "displacement": np.asarray(displacement), "scored": scored, "exact": exact,
            "skipped_mask": skipped_mask, "unsupported": unsupported}


def entry(name, wrong_cells, cells, total_wrong, known_total, gap):
    return {"stratum": name, "cells": int(cells), "wrong": int(wrong_cells),
            "error": (float(wrong_cells) / cells) if cells else None,
            "share_of_wrong": (float(wrong_cells) / total_wrong) if total_wrong else None,
            "oracle_point": (float(total_wrong - wrong_cells) / known_total) if known_total else None,
            "repairs_gap": bool(wrong_cells >= gap)}


def ranked(members, wrong_cells, member_cells, total_wrong, known_total, gap, label):
    order = np.argsort(-wrong_cells)[:TOP]
    return {"family": label,
            "members": int(len(wrong_cells)),
            "best": entry(str(members[int(order[0])]), wrong_cells[int(order[0])],
                          member_cells, total_wrong, known_total, gap),
            "top": [entry(str(members[int(index)]), wrong_cells[int(index)], member_cells,
                          total_wrong, known_total, gap) for index in order],
            "mean_per_member": float(np.mean(wrong_cells)),
            "members_holding_any": int(np.count_nonzero(wrong_cells))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=900)
    args = parser.parse_args()
    require_bounded_job()
    started = time.monotonic()

    import torch
    prev.base.single_thread(torch)
    recon.model_global = recon.load_model()

    cells = collect()
    wrong, margin, truth = cells["wrong"], cells["margin"], cells["truth"]
    boards = wrong.shape[0]
    known_total = int(boards * CELLS)
    wrong_total = int(wrong.sum())
    point = wrong_total / known_total
    say(f"cells: {known_total} known, {wrong_total} wrong, point {point:.12f} over {boards} boards")

    interval = census.clustered(cells["scored"], census.CENSUS_GROUPS)
    control = {
        "recorded": RECORDED,
        "reproduced": {"point": point, "lower": interval["lower"], "upper": interval["upper"],
                       "boards": boards, "clusters": interval["clusters"],
                       "decoded_exact": cells["exact"], "known": known_total, "wrong": wrong_total},
        "tolerance": TOLERANCE,
        "nested_count_controls": {
            "skipped_partial_mask_rows": cells["skipped_mask"],
            "unsupported_truth_rows": cells["unsupported"],
            "scored_plus_skipped_plus_unsupported": boards + cells["skipped_mask"] + cells["unsupported"],
            "census_rows": int(census.BOARDS),
        },
    }
    keys = ("point", "lower", "upper")
    passes = all(close(control["reproduced"][key], RECORDED[key]) for key in keys)
    passes = passes and control["reproduced"]["boards"] == RECORDED["boards"]
    passes = passes and control["reproduced"]["clusters"] == RECORDED["clusters"]
    passes = passes and control["reproduced"]["decoded_exact"] == RECORDED["decoded_exact"]
    passes = passes and control["reproduced"]["known"] == RECORDED["known"]
    passes = passes and control["reproduced"]["wrong"] == RECORDED["wrong"]
    control["passes"] = bool(passes)
    say(f"control {'passed' if passes else 'FAILED'}: point {point:.9f} "
        f"[{interval['lower']:.9f}, {interval['upper']:.9f}]")

    capacity = int(math.floor(REQUIREMENT * known_total))
    if (capacity + 1) / known_total <= REQUIREMENT:
        capacity += 1
    gap = wrong_total - capacity
    arithmetic = {
        "known_cells": known_total, "wrong_cells": wrong_total, "point": point,
        "requirement": REQUIREMENT, "ratio_to_requirement": point / REQUIREMENT,
        "admitted_wrong_cells_at_most": capacity,
        "capacity_point": capacity / known_total,
        "next_cell_point": (capacity + 1) / known_total,
        "gap_cells": gap,
        "gap_share_of_errors": gap / wrong_total,
        "relative_improvement_needed": 1.0 - capacity / wrong_total,
        "decisive_miss_cells_at_1728": int(math.floor((REQUIREMENT + 0.00010597544283124895)
                                                      * known_total)) + 1,
        "rule": "a wrong-cell count of `capacity` or fewer puts the point at or below the requirement; "
                "`gap_cells` is how many of this read's errors have to go",
    }
    say(f"arithmetic: capacity {capacity} cells, wrong {wrong_total}, gap {gap} cells")

    # ---- boards: how the 727 wrong cells are spread -------------------------------------------
    per_board = wrong.sum(1)
    histogram = {str(size): int(np.count_nonzero(per_board == size)) for size in (0, 1, 2, 3, 4, 5)}
    histogram["6+"] = int(np.count_nonzero(per_board >= 6))
    order = np.argsort(-per_board)
    cumulative = np.cumsum(per_board[order])
    boards_for_gap = int(np.searchsorted(cumulative, gap) + 1)
    board_block = {
        "scored": int(boards), "exact": int(cells["exact"]),
        "with_at_least_one_wrong_cell": int(np.count_nonzero(per_board)),
        "mean_wrong_per_wrong_board": float(per_board[per_board > 0].mean()),
        "histogram": histogram,
        "worst": [{"board": int(order[index]), "group": int(cells["group"][order[index]]),
                   "view": int(cells["view"][order[index]]),
                   "client": str(cells["client"][order[index]]),
                   "wrong": int(per_board[order[index]])}
                  for index in range(TOP)],
        "boards_whose_complete_repair_covers_the_gap": boards_for_gap,
        "cells_removed_by_those_boards": int(cumulative[boards_for_gap - 1]),
        "share_of_wrong_in_worst_decile_of_boards":
            float(per_board[order][:max(1, boards // 10)].sum() / wrong_total),
    }
    say(f"boards: {board_block['with_at_least_one_wrong_cell']} boards carry {wrong_total} wrong cells "
        f"({board_block['mean_wrong_per_wrong_board']:.3f} each); {boards_for_gap} worst boards cover the gap")

    # ---- local strata --------------------------------------------------------------------------
    grid = wrong.reshape(boards, ROWS, COLUMNS)
    local = {
        "position": ranked([f"row{index // COLUMNS}-col{index % COLUMNS}" for index in range(CELLS)],
                           wrong.sum(0), boards, wrong_total, known_total, gap, "position"),
        "board": ranked([f"board {index}" for index in range(boards)], per_board, CELLS,
                        wrong_total, known_total, gap, "board"),
    }
    local["row"] = ranked([str(index) for index in range(ROWS)], grid.sum(axis=(0, 2)),
                          boards * COLUMNS, wrong_total, known_total, gap, "row")
    local["column"] = ranked([str(index) for index in range(COLUMNS)], grid.sum(axis=(0, 1)),
                             boards * ROWS, wrong_total, known_total, gap, "column")
    for name in ("position", "row", "column", "board"):
        say(f"local {name}: best {local[name]['best']['stratum']} holds "
            f"{local[name]['best']['wrong']} wrong cells "
            f"({'repairs the gap' if local[name]['best']['repairs_gap'] else 'short of the gap'})")

    # ---- population strata (bounds, not levers) -------------------------------------------------
    def mask_entry(name, mask):
        return entry(name, int((wrong & mask).sum()), int(mask.sum()), wrong_total, known_total, gap)

    by_client = {}
    for name in sorted(set(cells["client"].tolist())):
        selected = cells["client"] == name
        by_client[name] = entry(name, int(wrong[selected].sum()), int(known_total * selected.mean()),
                                wrong_total, known_total, gap)
        by_client[name]["boards"] = int(np.count_nonzero(selected))
    by_view = {str(view): entry(str(view), int(wrong[cells["view"] == view].sum()),
                               int(np.count_nonzero(cells["view"] == view) * CELLS),
                               wrong_total, known_total, gap)
               for view in sorted(set(cells["view"].tolist()))}
    occupied = truth
    false_positive, false_negative = wrong & ~truth, wrong & truth
    near = cells["displacement"] <= NEAR_CELLS
    magnitude = np.abs(margin)
    edges = np.percentile(magnitude, [25, 50, 75])
    quartiles = np.digitize(magnitude, edges)
    by_quartile = {}
    for index, label in enumerate(("q1-lowest", "q2", "q3", "q4-highest")):
        selected = quartiles == index
        by_quartile[label] = entry(label, int((wrong & selected).sum()), int(selected.sum()),
                                   wrong_total, known_total, gap)
    population = {
        "client": by_client, "view": by_view,
        "truth_occupancy": {"occupied": mask_entry("occupied", occupied),
                            "empty": mask_entry("empty", ~occupied)},
        "error_type": {"false_positive": mask_entry("false_positive", ~truth & wrong),
                       "false_negative": mask_entry("false_negative", truth & wrong)},
        "displacement": {"near": entry("near", int(wrong[near].sum()), int(near.sum() * CELLS),
                                       wrong_total, known_total, gap),
                         "far": entry("far", int(wrong[~near].sum()), int((~near).sum() * CELLS),
                                      wrong_total, known_total, gap)},
        "margin_quartile": by_quartile,
        "margin_quartiles_edges": [float(value) for value in edges],
        "margin_median_wrong": float(np.median(magnitude[wrong])),
        "margin_median_all": float(np.median(magnitude)),
        "note": "population bounds: an entire client, view, occupancy class or error type repaired for "
                "free is an oracle bound and never a read lever",
    }
    say(f"population: console {by_client.get('console_tv_v4', {}).get('wrong')} / "
        f"dark {by_client.get('mobile_dark_v4', {}).get('wrong')} / "
        f"light {by_client.get('mobile_light_v4', {}).get('wrong')} wrong cells")

    threshold = (margin > 0) != truth
    contribution = {
        "threshold_read_wrong_cells": int(threshold.sum()),
        "threshold_read_point": float(threshold.sum() / known_total),
        "decoded_read_wrong_cells": wrong_total,
        "cells_the_support_decode_corrects": int(threshold.sum() - wrong_total),
        "note": "the decode's contribution, reported so the residual is not read as a raw-read residual",
    }

    families = {name: data["best"]["wrong"] for name, data in local.items()}
    reaching = {name: value for name, value in families.items() if value >= gap}
    best_name = max(families, key=lambda name: families[name])
    verdict = ("exp117-control-failed" if not control["passes"] else
               "exp117-residual-local" if reaching else "exp117-residual-diffuse")
    decision = {
        "verdict": verdict,
        "local_strata_repairing_the_gap": reaching,
        "best_local_family": best_name,
        "best_local_stratum": local[best_name]["best"]["stratum"],
        "best_local_wrong_cells": local[best_name]["best"]["wrong"],
        "best_local_oracle_point": local[best_name]["best"]["oracle_point"],
        "cells_still_needed_from_local_repairs": max(0, gap - local[best_name]["best"]["wrong"]),
        "gap_cells": gap,
        "rule": "local iff some single cell position, row, column or board holds >= `gap_cells` wrong "
                "cells; whole-population strata are bounds and are not counted",
    }
    say(f"verdict {verdict}: best local family {best_name} "
        f"({local[best_name]['best']['stratum']}) holds {local[best_name]['best']['wrong']} of the "
        f"{gap} cells needed")

    report = {
        "instrument": "exp117-cell-residual", "card": CARD, "card_commit": CARD_COMMIT,
        "replaces": "nothing: it attributes the read EXP-112 scored",
        "revises": "nothing: EXP-112's, EXP-115's and EXP-116's verdicts stand as written",
        "declared": {
            "census": "runs/exp112/census, all 5,184 rows", "scored_boards": int(boards),
            "clusters": int(interval["clusters"]), "requirement": REQUIREMENT,
            "model": "runs/exp111/model.npz", "refit": False,
            "decoder": "EXP-082's committed exact support decode, imported through EXP-113",
            "local_families": ["position", "row", "column", "board"],
            "population_families": ["client", "view", "truth_occupancy", "error_type",
                                    "displacement", "margin_quartile"],
            "declared_ceiling": args.declared_ceiling,
        },
        "control": control,
        "arithmetic": arithmetic,
        "boards": board_block,
        "local": local,
        "population": population,
        "decode_contribution": contribution,
        "decision": decision,
        "complete_state": prev.complete_state(),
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
