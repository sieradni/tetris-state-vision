"""EXP-049: the exactness price list, with the crossing selected correctly.

EXP-048 measured the curve cleanly and every gate was green, but its `crossing` helper returned the
**first** grid point whose rate cleared the target instead of the **last** one - for a decreasing
curve that is the least informative point in the grid, and it reported `0.0001` where the retained
curve shows the crossing between `0.00025` and `0.0005` (V-281). Nothing in the curve was wrong; the
number the card was named for was.

This card changes exactly three things and nothing else:

1. the crossing is the last per-cell error that still reaches the gate, interpolated in log `e`
   between the last passing and the first failing measured point;
2. the grid is refined around *both* arms' crossings (`0.0002`-`0.001`) so each is localised between
   adjacent measured points rather than extrapolated;
3. the crossing carries a board-clustered bootstrap interval over the `15` held-out boards, because a
   single crossing from `15` boards is one draw ([DIRECTION] section 7, power honesty).

The decoders, the noise model, the population, the pairwise draw scheme and the three-way verdict
rule are EXP-047's and EXP-048's, unchanged. EXP-048's report stays frozen; this one is the closing
evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp047_exactness_price as basis  # noqa: E402
import exp048_exactness_price as paired  # noqa: E402

TRIAL = "EXP-049"
REPLACES = "EXP-048"
RATES = (0.0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.00075, 0.0009, 0.001,
         0.00125, 0.0015, 0.002, 0.0026, 0.0035, 0.005, 0.0054, 0.0075, 0.01, 0.02,
         0.0427, 0.063, 0.10, 0.117667, 0.15)
WIDTHS = basis.WIDTHS
DRAWS = paired.DRAWS
ARMS = basis.ARMS
GATE_EXACT = paired.GATE_EXACT
DECLARED_BOARDS = 15
CEILING_BYTES = 1024*1024**2
BOOTSTRAP = 400
MAX_WORK = len(RATES)*len(WIDTHS)*DRAWS*len(ARMS)*DECLARED_BOARDS
RULE = paired.RULE


def curve(boards, work):
    """The declared titration, identical in construction to EXP-048's."""
    table = {}
    for width in WIDTHS:
        draws = {board["name"]: paired.standards_for(f"{board['name']}|{width}", basis.CELLS, DRAWS)
                 for board in boards}
        for rate in RATES:
            counts = {arm: 0 for arm in ARMS}
            per_board = {arm: [] for arm in ARMS}
            for board in boards:
                exacts = {arm: 0 for arm in ARMS}
                for draw in range(DRAWS):
                    margins = paired.paired_margins(board["occupied"], board["known"], rate, width,
                                                    draws[board["name"]][draw])
                    for arm, decoded in basis.decode_arms(margins, board["known"]).items():
                        work[0] += 1
                        hit = int(basis.exact(decoded, board["occupied"], board["known"]))
                        counts[arm] += hit
                        exacts[arm] += hit
                for arm in ARMS:
                    per_board[arm].append(exacts[arm]/DRAWS)
            total = len(boards)*DRAWS
            table[f"{rate}|{width}"] = {
                "rate": rate, "width": width, "decodes": total,
                "exact_rate": {arm: round(counts[arm]/total, 6) for arm in ARMS},
                "gain_over_identity": (None if not counts["identity"] else
                                       round(counts["support"]/counts["identity"], 6)),
                "arithmetic_product": round(
                    sum((1.0-rate)**board["known_cells"] for board in boards)/len(boards), 9),
                "per_board_exact_rate": {arm: [round(value, 6) for value in per_board[arm]]
                                         for arm in ARMS}}
    return table


def crossing(points, target=GATE_EXACT):
    """The **last** per-cell error that still reaches `target`, interpolated in log `e`.

    `points` is an ascending list of `(rate, exact_rate)` with the rate strictly positive. A curve
    that never reaches the target, or that has not yet fallen through it inside the grid, is reported
    as unlocalised rather than extrapolated.
    """
    points = sorted(points)
    if not points or points[0][1] < target:
        return {"reaches": False, "per_cell_error": None, "localised": False,
                "reason": "the lowest measured rate is already below the target"}
    for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
        if low_rate >= target > high_rate:
            share = (low_rate-target)/(low_rate-high_rate)
            return {"reaches": True, "localised": True, "interpolated": True,
                    "per_cell_error": low_e*((high_e/low_e)**share),
                    "between": [low_e, high_e], "rates": [low_rate, high_rate]}
        if high_rate >= target:
            continue
    return {"reaches": True, "localised": False, "per_cell_error": points[-1][0],
            "reason": "the highest measured rate still reaches the target; refine above it"}


def clustered_crossing(table, width, arm, target=GATE_EXACT, replicates=BOOTSTRAP,
                       seed=20261125):
    """Board-clustered bootstrap of the crossing: resample the `15` boards, reread the same draws."""
    rng = random.Random(seed)
    rates = [rate for rate in RATES if rate > 0]
    per_rate = {rate: table[f"{rate}|{width}"]["per_board_exact_rate"][arm] for rate in rates}
    count = len(per_rate[rates[0]])
    intervals = []
    for _ in range(replicates):
        picks = [rng.randrange(count) for _ in range(count)]
        points = [(rate, sum(per_rate[rate][index] for index in picks)/count) for rate in rates]
        block = crossing(points, target)
        if block["reaches"] and block["per_cell_error"] is not None:
            intervals.append(block["per_cell_error"])
    if not intervals:
        return {"replicates": 0, "low": None, "high": None, "point": None}
    intervals.sort()
    return {"replicates": len(intervals), "point": None,
            "low": round(intervals[int(0.05*len(intervals))], 9),
            "high": round(intervals[min(len(intervals)-1, int(0.95*len(intervals)))], 9)}


def verdict(block):
    if not block["reaches"]:
        return "support-short", "the support decoder never reaches 95% exact in the measured grid"
    error = block["per_cell_error"]
    if error >= RULE["reaches_gate_at"]:
        return "support-reaches-gate", (
            f"95% exact at {error:.6f} per-cell error, at or above the reachable "
            f"{RULE['reaches_gate_at']}")
    if error >= RULE["marginal_at"]:
        return "support-marginal", (
            f"95% exact at {error:.6f}, inside the band a near-ceiling reader occupies")
    return "support-short", (
        f"95% exact requires per-cell error at or below {error:.6f}: below the information "
        f"ceiling's own {RULE['marginal_at']}, so the floor invariant does not buy the gate at any "
        f"read the pixels have been shown to support")


def main():
    from probe_model import require_bounded_job

    ceiling = require_bounded_job()
    if ceiling != CEILING_BYTES:
        raise ValueError("this instrument must run at its declared 1,024 MiB ceiling")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("a report already exists at that path")

    boards = basis.render_boards()
    if len(boards) != DECLARED_BOARDS:
        raise ValueError(f"the population is {len(boards)} boards, not {DECLARED_BOARDS}")
    work = [0]
    table = curve(boards, work)
    if work[0] > MAX_WORK:
        raise ValueError("the decode budget was exceeded")

    samples = len(boards)*DRAWS
    zero = table["0.0|1.0"]
    hole_boards = [board["name"] for board in boards if board["holes"]]
    violations = {str(width): paired.monotone(table, width, samples) for width in WIDTHS}
    crossings = {}
    for width in WIDTHS:
        crossings[str(width)] = {
            arm: crossing([(row["rate"], row["exact_rate"][arm]) for row in table.values()
                           if row["width"] == width and row["rate"] > 0])
            for arm in ARMS}
    support_block = crossings["1.0"]["support"]
    gate_verdict, gate_rule = verdict(support_block)
    boot = {"identity": clustered_crossing(table, 1.0, "identity"),
            "support": clustered_crossing(table, 1.0, "support")}
    gates = {
        "run_complete": {"passed": work[0] <= MAX_WORK,
                         "detail": f"{work[0]} decodes of {MAX_WORK}"},
        "population_identity": {
            "passed": (len(boards) == DECLARED_BOARDS
                       and len({board["client"] for board in boards}) == 3
                       and len({board["pixels_sha256"] for board in boards}) == DECLARED_BOARDS
                       and all(board["known_cells"] for board in boards)),
            "detail": f"{len(boards)} boards, {len({board['client'] for board in boards})} clients"},
        "instrument_identity": {
            "passed": (zero["exact_rate"]["identity"] == 1.0 and zero["exact_rate"]["support"] == 1.0
                       and zero["exact_rate"]["prefix"]
                       == round((DECLARED_BOARDS-len(hole_boards))/DECLARED_BOARDS, 6)),
            "detail": (f"zero-noise exact: identity {zero['exact_rate']['identity']}, support "
                       f"{zero['exact_rate']['support']}, prefix {zero['exact_rate']['prefix']} "
                       f"({len(hole_boards)} of {DECLARED_BOARDS} boards carry a covered hole)")},
        "monotone_in_noise": {"passed": not any(violations.values()),
                              "detail": f"violations {violations}"},
        # The gate that would have caught V-280 and V-281: a crossing must sit between a measured
        # passing point and a measured failing point, on both arms, not at the grid's edge.
        "crossing_localised": {
            "passed": all(block.get("localised") for width in crossings.values()
                          for block in width.values() if block["reaches"]),
            "detail": {width: {arm: block["per_cell_error"] for arm, block in arms.items()}
                       for width, arms in crossings.items()}},
        "ceiling_agrees_with_the_record": {
            "passed": abs(table["0.0054|1.0"]["exact_rate"]["support"]-0.745556) <= 0.03,
            "detail": (f"support exact at 0.0054 is {table['0.0054|1.0']['exact_rate']['support']} "
                       f"against EXP-048's 0.745556")},
        "identity_matches_the_product": {
            # EXACTNESS_ARITHMETIC's independence assumption is only an approximation until measured.
            "passed": abs(table["0.0054|1.0"]["exact_rate"]["identity"]
                          - table["0.0054|1.0"]["arithmetic_product"]) <= 0.03,
            "detail": (f"identity {table['0.0054|1.0']['exact_rate']['identity']} against the "
                       f"product {table['0.0054|1.0']['arithmetic_product']} at 0.0054")},
    }
    gates_ok = all(block["passed"] for block in gates.values())

    report = {
        "status": "passed" if gates_ok else "failed",
        "instrument": "exp049-exactness-price",
        "trial": TRIAL, "replaces": REPLACES, "space": basis.SPACE, "seed": basis.SEED,
        "declared_receipt": args.receipt, "declared_memory_bytes": ceiling,
        "verdict": gate_verdict, "verdict_rule": gate_rule,
        "decides": ("the per-cell error at which each decoder reaches the 95% exact release gate, "
                    "localised between measured points and reported with a board-clustered interval"),
        "relation_to_earlier": (
            "decoders, noise model, population and draw pairing are EXP-047/EXP-048's; the crossing "
            "selector is corrected (last passing point, not first) and the grid refined around both "
            "arms' crossings. EXP-047 and EXP-048 reports are retained unedited (V-280, V-281)."),
        "rule": {"identity": "board = margin > 0 (the reader's own 0.0 crossing)",
                 "support": ("maximum likelihood under 'every 4-connected component of occupied cells "
                             "touches the floor', by deterministic descent"),
                 "prefix": "EXP-035's per-column prefix decoder, the wrong-constraint control",
                 "noise": ("per cell, N(+mu, s) on occupied and N(-mu, s) on empty truth with "
                           "mu = s*Phi^-1(e); standard draws paired across rates"),
                 "exact": "every known cell correct; unknown cells are neither scored nor changed",
                 "crossing": ("the last per-cell error reaching the target, interpolated in log e "
                              "between the last passing and first failing measured point"),
                 "arms_are_instruments": "no decoder here is a product path"},
        "population": {
            "cases": len(boards), "clients": sorted({board["client"] for board in boards}),
            "known_cells": sum(board["known_cells"] for board in boards),
            "boards_with_holes": hole_boards, "hole_cells": sum(board["holes"] for board in boards),
            "draws_per_board": DRAWS, "samples_per_point": samples,
            "per_board": [{key: board[key] for key in
                           ("name", "client", "pixels_sha256", "known_cells", "holes")}
                          for board in boards]},
        "curve": table,
        "crossings": crossings,
        "crossing_intervals": {"width_1.0": boot},
        "measured_points": {name: {"per_cell_error": rate,
                                   "exact_rate": table[f"{rate}|1.0"]["exact_rate"],
                                   "arithmetic_product": table[f"{rate}|1.0"]["arithmetic_product"]}
                            for name, rate in basis.MEASURED_POINTS.items()},
        "gates": gates, "work_items": work[0],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "verdict": gate_verdict,
                      "verdict_rule": gate_rule,
                      "crossings": {width: {arm: block["per_cell_error"]
                                            for arm, block in arms.items()}
                                    for width, arms in crossings.items()},
                      "intervals": boot,
                      "zero_noise": {arm: zero["exact_rate"][arm] for arm in ARMS},
                      "gates": {name: block["passed"] for name, block in gates.items()}},
                     indent=2))
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
