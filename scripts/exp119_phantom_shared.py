"""EXP-119: one lattice feature or three calibrations? Column `4`'s phantom excess, conditioned on truth and client.

EXP-118 found the `64`-cell gap is the read's at equal truth, and its best address is column `4` on empty
cells (`141.17` excess, `184` of `196` wrong cells there phantom). It also left one thing unsaid: `console_tv_v4`
carries `+143.00` excess and `console_tv_v4 x column 4` alone carries `146.36`, while `mobile_dark_v4`'s best
column is `7` and `mobile_light_v4` reads **zero** wrong cells. This pass asks whether column `4`'s phantom
excess is one lattice feature shared by the two error-carrying clients, each at its own scale, or each client's
own calibration.

The observable is the **within-client uplift**
`rho_c = (FP_c,col4 / N_empty,c,col4) / (FP_c / N_empty,c)`: column `4`'s empty-cell error rate over the
client's own empty-cell error rate. It divides out each client's own overall calibration, so both clients are
measured on the same quantity. The pre-registered verdicts are `exp119-shared-lattice` (both uplifts strictly
above `1`, their ratio inside `[1/1.5, 1.5]`), `exp119-per-client` (the ratio outside that band, or exactly one
uplift above `1` and the other's upper edge `<= 1`) and `exp119-cannot-separate` (a client's interval too wide;
the report then names, as a labelled `1/sqrt(n)` model, the count that client would need). `mobile_light_v4`
reads nothing and never decides.

The pass is recompute-only: EXP-113's reconcile path is imported unchanged on EXP-111's frozen model with
`refit: false`, the census is read memory-mapped, and nothing is rendered, fitted or re-decoded under a
different rule.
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
import exp118_truth_conditioned as conditioned  # noqa: E402

CARD = "EXP-119"
CARD_COMMIT = "8683F57"
ROWS = residual.ROWS
COLUMNS = residual.COLUMNS
CELLS = residual.CELLS
REQUIREMENT = residual.REQUIREMENT
TOLERANCE = 1e-6
EXCESS_TOLERANCE = 0.005
REPLICATES = 10000
SEED = 20261202
BAND = (1.0 / 1.5, 1.5)
COLUMN = 4
CARRIERS = ("console_tv_v4", "mobile_dark_v4")
LIGHT = "mobile_light_v4"
RECORDED = residual.RECORDED
# EXP-118's committed figures, docs/exp118-truth-conditioned-r1.json.
RECORDED_118 = {
    "column4": {"observed": 196, "false_negative": 12, "false_positive": 184,
                "excess": 126.21810146006041},
    "column4_empty": {"observed": 184, "excess": 141.16801104186044},
    "floor": {"observed": 446, "excess": 184.41621728311105},
    "client": {"console_tv_v4": {"observed": 379, "false_negative": 5, "false_positive": 374,
                                "excess": 143.0030204914816},
               "mobile_dark_v4": {"observed": 348, "false_negative": 309, "false_positive": 39,
                                  "excess": 102.26349816001235},
               "mobile_light_v4": {"observed": 0, "false_negative": 0, "false_positive": 0,
                                   "excess": -245.26651865149398}},
}


def say(message):
    print(message, flush=True)


def close(value, recorded, tolerance=TOLERANCE):
    if recorded == 0:
        return abs(value) <= tolerance
    return abs(value - recorded) <= tolerance * abs(recorded)


def near(value, recorded, tolerance=EXCESS_TOLERANCE):
    return abs(value - recorded) <= tolerance


def percentile_interval(values):
    array = np.concatenate(values)
    return {"point": None, "lower": float(np.percentile(array, 2.5)),
            "upper": float(np.percentile(array, 97.5)),
            "half_width": float((np.percentile(array, 97.5) - np.percentile(array, 2.5)) / 2)}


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
    rates = conditioned.Rates(occupied_total, empty_total, false_negative, false_positive,
                               wrong_total, known_total, boards)
    say(f"cells: {known_total} known, {wrong_total} wrong, point {point:.12f}")

    grid_wrong = wrong.reshape(boards, ROWS, COLUMNS)
    grid_truth = truth.reshape(boards, ROWS, COLUMNS)
    phantom_grid = grid_wrong & ~grid_truth
    empty_grid = ~grid_truth
    column_occupied = grid_truth.sum(axis=(0, 1))
    column_empty = empty_grid.sum(axis=(0, 1))
    column_observed = grid_wrong.sum(axis=(0, 1))
    column_negative = (grid_wrong & grid_truth).sum(axis=(0, 1))
    column_positive = phantom_grid.sum(axis=(0, 1))
    columns = [rates.entry(str(index), boards * ROWS, int(column_occupied[index]),
                            int(column_empty[index]), int(column_observed[index]),
                            int(column_negative[index]), int(column_positive[index]))
               for index in range(COLUMNS)]
    column_entry = columns[COLUMN]
    empty_entry = rates.entry(f"column{COLUMN}-empty", int(column_empty[COLUMN]), 0,
                               int(column_empty[COLUMN]), int(column_positive[COLUMN]), 0,
                               int(column_positive[COLUMN]))
    floor_occupied = int(grid_truth[:, :5, :].sum())
    floor_cells = 5 * boards * COLUMNS
    floor_observed = int(grid_wrong[:, :5, :].sum())
    floor_negative = int((grid_wrong[:, :5, :] & grid_truth[:, :5, :]).sum())
    floor_entry = rates.entry("rows 0-4", floor_cells, floor_occupied,
                               floor_cells - floor_occupied, floor_observed,
                               floor_negative, floor_observed - floor_negative)

    names = sorted(set(client.tolist()))
    member = {}
    for name in names:
        selected = client == name
        member[name] = rates.entry(name, int(np.count_nonzero(selected)) * CELLS,
                                    int(grid_truth[selected].sum()),
                                    int(np.count_nonzero(selected)) * CELLS
                                    - int(grid_truth[selected].sum()),
                                    int(grid_wrong[selected].sum()),
                                    int((grid_wrong[selected] & grid_truth[selected]).sum()),
                                    int(phantom_grid[selected].sum()))

    interval = census.clustered(cells["scored"], census.CENSUS_GROUPS)
    reproduced = {"point": point, "lower": interval["lower"], "upper": interval["upper"],
                  "boards": boards, "clusters": interval["clusters"],
                  "decoded_exact": cells["exact"], "known": known_total, "wrong": wrong_total,
                  "false_negative": false_negative, "false_positive": false_positive}
    control = {"recorded": RECORDED, "recorded_118": RECORDED_118, "reproduced": reproduced,
               "tolerance": TOLERANCE, "excess_tolerance_cells": EXCESS_TOLERANCE}
    checks = {"point": close(point, RECORDED["point"]),
              "lower": close(interval["lower"], RECORDED["lower"]),
              "upper": close(interval["upper"], RECORDED["upper"]),
              "boards": boards == RECORDED["boards"],
              "clusters": interval["clusters"] == RECORDED["clusters"],
              "decoded_exact": cells["exact"] == RECORDED["decoded_exact"],
              "known": known_total == RECORDED["known"],
              "wrong": wrong_total == RECORDED["wrong"],
              "class_counts": (false_negative == sum(value["false_negative"] for value in
                                                      RECORDED_118["client"].values())
                               and false_positive == sum(value["false_positive"] for value in
                                                          RECORDED_118["client"].values())),
              "column4_counts": (int(column_observed[COLUMN]) == RECORDED_118["column4"]["observed"]
                                 and int(column_negative[COLUMN])
                                 == RECORDED_118["column4"]["false_negative"]
                                 and int(column_positive[COLUMN])
                                 == RECORDED_118["column4"]["false_positive"]),
              "column4_excess": near(column_entry["excess"], RECORDED_118["column4"]["excess"]),
              "column4_empty_excess": near(empty_entry["excess"],
                                            RECORDED_118["column4_empty"]["excess"]),
              "floor_counts": floor_observed == RECORDED_118["floor"]["observed"],
              "floor_excess": near(floor_entry["excess"], RECORDED_118["floor"]["excess"]),
              "client_counts": all(member[name]["observed"] == RECORDED_118["client"][name]["observed"]
                                   and member[name]["false_negative"]
                                   == RECORDED_118["client"][name]["false_negative"]
                                   and member[name]["false_positive"]
                                   == RECORDED_118["client"][name]["false_positive"]
                                   for name in names),
              "client_excess": all(near(member[name]["excess"],
                                         RECORDED_118["client"][name]["excess"]) for name in names),
              }
    control["checks"] = {name: bool(value) for name, value in checks.items()}
    control["passes"] = bool(all(checks.values()))
    say(f"control {'passed' if control['passes'] else 'FAILED'}: point {point:.9f} "
        f"[{interval['lower']:.9f}, {interval['upper']:.9f}], column {COLUMN} "
        f"{int(column_observed[COLUMN])} observed / {column_entry['excess']:.2f} excess, "
        f"failed checks {[name for name, value in checks.items() if not value]}")
    if not control["passes"]:
        raise SystemExit("control failed: refusing to report a question whose data are not this record's")

    # ---- the profiles, and the within-client uplift ------------------------------------
    profiles = {}
    for name in names:
        selected = client == name
        phantom_columns = phantom_grid[selected].sum(axis=(0, 1)).astype(np.int64)
        empty_columns = empty_grid[selected].sum(axis=(0, 1)).astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            column_rates = np.where(empty_columns > 0, phantom_columns / empty_columns, np.nan)
        total_phantom, total_empty = int(phantom_columns.sum()), int(empty_columns.sum())
        if total_phantom and column_empty[COLUMN]:
            uplift = ((phantom_columns[COLUMN] / empty_columns[COLUMN])
                      / (total_phantom / total_empty))
        else:
            uplift = None
        profiles[name] = {
            "boards": int(np.count_nonzero(selected)),
            "empty_cells_by_column": [int(value) for value in empty_columns],
            "phantom_by_column": [int(value) for value in phantom_columns],
            "phantom_rate_by_column": [None if not np.isfinite(value) else float(value)
                                        for value in column_rates],
            "phantom_cells": total_phantom, "empty_cells": total_empty,
            "phantom_at_column": int(phantom_columns[COLUMN]),
            "empty_at_column": int(empty_columns[COLUMN]),
            "uplift": uplift,
            "note": ("the uplift is this client's column-`4` empty-cell error rate over its own "
                     "empty-cell error rate; it is `None` where the client reads nothing"),
        }
        say(f"profile {name}: {total_phantom} phantom cells, {int(phantom_columns[COLUMN])} at "
            f"column {COLUMN}, uplift "
            f"{'n/a' if uplift is None else format(uplift, '.4f')}")

    groups = np.array([row["group"] for row in cells["scored"]], dtype=np.int64)
    order = np.unique(groups)
    cluster_index = np.searchsorted(order, groups)
    clusters = int(order.size)
    phantom_by = np.zeros((clusters, len(names), COLUMNS), dtype=np.float64)
    empty_by = np.zeros((clusters, len(names), COLUMNS), dtype=np.float64)
    for position, name in enumerate(names):
        selected = client == name
        np.add.at(phantom_by[:, position, :], cluster_index[selected],
                  phantom_grid[selected].sum(axis=1))
        np.add.at(empty_by[:, position, :], cluster_index[selected],
                  empty_grid[selected].sum(axis=1))

    rng = np.random.default_rng(SEED)
    sampled = {name: [] for name in CARRIERS}
    sampled_ratio = []
    remaining = REPLICATES
    while remaining > 0:
        take = min(64, remaining)
        pick = rng.integers(0, clusters, size=(take, clusters))
        phantom = phantom_by[pick].sum(axis=1)
        empty = empty_by[pick].sum(axis=1)
        drawn = {}
        for name in CARRIERS:
            position = names.index(name)
            column_rate = phantom[:, position, COLUMN] / empty[:, position, COLUMN]
            own_rate = (phantom[:, position, :].sum(axis=1)
                        / empty[:, position, :].sum(axis=1))
            drawn[name] = column_rate / own_rate
            sampled[name].append(drawn[name])
        sampled_ratio.append(drawn[CARRIERS[0]] / drawn[CARRIERS[1]])
        remaining -= take

    shares = {}
    for name in CARRIERS:
        summary = percentile_interval(sampled[name])
        summary["point"] = profiles[name]["uplift"]
        summary["phantom_at_column"] = profiles[name]["phantom_at_column"]
        summary["empty_at_column"] = profiles[name]["empty_at_column"]
        summary["phantom_cells"] = profiles[name]["phantom_cells"]
        summary["above_one"] = bool(summary["lower"] > 1.0)
        summary["not_above_one"] = bool(summary["upper"] <= 1.0)
        shares[name] = summary
        say(f"uplift {name}: {summary['point']:.4f} "
            f"[{summary['lower']:.4f}, {summary['upper']:.4f}] "
            f"({'above 1' if summary['above_one'] else 'covers or below 1'})")

    ratio = percentile_interval(sampled_ratio)
    ratio["point"] = profiles[CARRIERS[0]]["uplift"] / profiles[CARRIERS[1]]["uplift"]
    ratio["band"] = [BAND[0], BAND[1]]
    ratio["inside_band"] = bool(BAND[0] <= ratio["lower"] and ratio["upper"] <= BAND[1])
    ratio["outside_band"] = bool(ratio["upper"] < BAND[0] or ratio["lower"] > BAND[1])
    say(f"ratio {CARRIERS[0]}/{CARRIERS[1]}: {ratio['point']:.4f} "
        f"[{ratio['lower']:.4f}, {ratio['upper']:.4f}], band [{BAND[0]:.4f}, {BAND[1]:.4f}], "
        f"{'inside' if ratio['inside_band'] else 'outside' if ratio['outside_band'] else 'overlapping'}")

    # ---- the descriptive leave-one-client-out line, never the verdict --------------------
    leave_one_out = {}
    for name in CARRIERS:
        other = [value for value in CARRIERS if value != name][0]
        source = np.asarray(profiles[other]["phantom_rate_by_column"], dtype=np.float64)
        targets = np.asarray(profiles[name]["empty_cells_by_column"], dtype=np.float64)
        observed = np.asarray(profiles[name]["phantom_by_column"], dtype=np.float64)
        predicted = source * targets
        offsets = observed - predicted
        leave_one_out[name] = {
            "profile_from": other, "observed_by_column": [float(value) for value in observed],
            "predicted_by_column": [None if not np.isfinite(value) else float(value)
                                     for value in predicted],
            "residual_cells": [float(value) for value in offsets],
            "residual_at_column": float(offsets[COLUMN]),
            "absolute_residual_cells": float(np.abs(offsets).sum()),
            "note": "descriptive only: a shared profile scaled by this client's empty cells, "
                    "reported so the verdict is not read as a fit",
        }

    above = [name for name in CARRIERS if shares[name]["above_one"]]
    not_above = [name for name in CARRIERS if shares[name]["not_above_one"]]
    one_above = bool(len(above) == 1 and len(not_above) == 1 and above[0] != not_above[0])
    both_above = bool(all(shares[name]["above_one"] for name in CARRIERS))
    verdict = ("exp119-shared-lattice" if both_above and ratio["inside_band"] else
               "exp119-per-client" if (ratio["outside_band"] or one_above) else
               "exp119-cannot-separate")

    needed = None
    if verdict == "exp119-cannot-separate":
        # The binding condition is the ratio fitting inside the band, and its width is carried by
        # the client whose uplift is least precisely measured. A labelled 1/sqrt(n) model,
        # calibrated on this pass's own measured interval, is never a measurement.
        dominant = max(CARRIERS, key=lambda name: shares[name]["half_width"]
                       / shares[name]["point"])
        share = shares[dominant]
        gap = min(ratio["point"] - BAND[0], BAND[1] - ratio["point"])
        scaling = (ratio["half_width"] / gap) ** 2
        needed = {"client": dominant,
                  "phantom_at_column_now": share["phantom_at_column"],
                  "phantom_at_column_needed": int(math.ceil(share["phantom_at_column"] * scaling)),
                  "corpus_multiple": scaling, "band_gap": gap,
                  "ratio_half_width": ratio["half_width"],
                  "rule": "a labelled 1/sqrt(n) model calibrated on this pass's measured ratio "
                          "interval: the band needs the ratio's half-width to fall to the gap to "
                          "the nearer edge, and the count that client's phantom cells would then "
                          "have to reach if its counts carry the ratio's width - never a "
                          "measurement"}

    decision = {
        "verdict": verdict, "band": [BAND[0], BAND[1]],
        "carriers": list(CARRIERS), "clients_above_one": above,
        "clients_not_above_one": not_above, "exactly_one_above": one_above,
        "ratio": ratio, "uplifts": shares, "light": {"client": LIGHT,
                                                    "observed": profiles[LIGHT]["phantom_cells"],
                                                    "note": "reads nothing at all: "
                                                            "unconstrained by either answer"},
        "separating_measurement": needed,
        "falsifier": "what would have falsified this answer: a per-client verdict would have "
                     "falsified a shared feature, and the shared verdict would have been "
                     "falsified by one client's uplift interval covering or lying below 1 while "
                     "the other's lies above it, or by their ratio lying outside the band",
        "rule": "shared iff both uplifts are strictly above 1 and their ratio lies inside the "
                "declared band; per-client iff the ratio lies outside it or exactly one uplift "
                "is above 1; otherwise the data do not separate them and no lean is recorded",
    }
    say(f"verdict {verdict}")

    report = {
        "instrument": "exp119-phantom-shared", "card": CARD, "card_commit": CARD_COMMIT,
        "replaces": "nothing: EXP-118's record stands as written",
        "revises": "nothing: EXP-112's, EXP-115's, EXP-116's, EXP-117's and EXP-118's verdicts stand",
        "declared": {
            "census": "runs/exp112/census, all 5,184 rows", "scored_boards": boards,
            "clusters": clusters, "requirement": REQUIREMENT,
            "model": "runs/exp111/model.npz", "refit": False,
            "observable": "rho_c = (FP_c,col4 / N_empty,c,col4) / (FP_c / N_empty,c)",
            "column": COLUMN, "carriers": list(CARRIERS), "light": LIGHT,
            "band": [BAND[0], BAND[1]], "replicates": REPLICATES, "seed": SEED,
            "estimator": "state-cluster bootstrap, counts recomputed, percentile 2.5/97.5",
            "declared_ceiling": args.declared_ceiling,
        },
        "control": control, "columns": columns, "profiles": profiles,
        "uplift": {"clients": shares, "ratio": ratio},
        "descriptive_leave_one_client_out": leave_one_out,
        "decision": decision, "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    import subprocess
    report["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                     capture_output=True, text=True).stdout.strip()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"report {path.as_posix()} at {report['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
