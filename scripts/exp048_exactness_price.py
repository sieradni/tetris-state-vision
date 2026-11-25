"""EXP-048: the exactness price list, re-issued with a localised grid and paired draws.

EXP-047 registered the right question and measured the right shape, but two instrument defects stopped
it answering its own question (V-280):

1. its grid stopped at `0.0026` per-cell error while the support decoder already read `0.855` exact
   there, so the `95%` crossing fell in an unmeasured gap between `0` and `0.0026`;
2. its `monotone_in_noise` gate compared a Monte Carlo estimate for exact inequality at `600` samples
   a point, so an `8%` rate step was tested against `1.8%` of sampling noise.

The repair is a new card, not an edit: the grid is refined below `0.0026` so the crossing is
measurable, the draws are **paired across rates** (the same standard-normal draws scale to every rate,
which is the variance reduction that makes a titration a titration), the sample count is raised to
`1,800` per point, and monotonicity is asserted against the estimate's own binomial standard error
rather than against zero. The decoders, the noise model, the population and the three-way verdict are
EXP-047's, unchanged and unedited.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp047_exactness_price as basis  # noqa: E402

TRIAL = "EXP-048"
REPLACES = "EXP-047"
# Refined below `0.0026` so the crossing is localised, and above it so the ceiling and the three
# committed reads stay on the same axis.
RATES = (0.0, 0.0001, 0.00025, 0.0005, 0.001, 0.0015, 0.002, 0.0026, 0.005, 0.0054, 0.0075,
         0.01, 0.02, 0.0427, 0.063, 0.10, 0.117667, 0.15)
WIDTHS = basis.WIDTHS
DRAWS = 120
ARMS = basis.ARMS
GATE_EXACT = 0.95
DECLARED_BOARDS = 15
CEILING_BYTES = 1024*1024**2
MAX_WORK = len(RATES)*len(WIDTHS)*DRAWS*len(ARMS)*DECLARED_BOARDS
# The three-way rule registered by EXP-047 and NOT changed here.
RULE = {"reaches_gate_at": 0.02, "marginal_at": 0.0054}


def paired_margins(truth, known, rate, width, standards):
    """The same standard draws scaled to this rate, with `mu = width*Phi^-1(rate)`.

    Common random numbers across rates: a cell's margin is `centre + width*z` for a `z` drawn once
    per (board, width, draw, cell), so lowering the rate only shrinks the noise term and the curve is
    a paired titration rather than three independent experiments.
    """
    if rate <= 0.0:
        return [((1.0 if truth[cell] else -1.0) if known[cell] else 0.0)
                for cell in range(basis.CELLS)]
    mu = -width*basis.NormalDist().inv_cdf(rate)
    margins = []
    for cell in range(basis.CELLS):
        if not known[cell]:
            margins.append(0.0)
            continue
        centre = mu if truth[cell] else -mu
        margins.append(centre + width*standards[cell])
    return margins


def standards_for(seed_text, count, draws):
    import random
    rng = random.Random(seed_text)
    return [[rng.gauss(0.0, 1.0) for _ in range(count)] for _ in range(draws)]


def curve(boards, work):
    table = {}
    for width in WIDTHS:
        draws = {board["name"]: standards_for(f"{board['name']}|{width}", basis.CELLS, DRAWS)
                 for board in boards}
        for rate in RATES:
            counts = {arm: 0 for arm in ARMS}
            per_board = {arm: [] for arm in ARMS}
            for board in boards:
                exacts = {arm: 0 for arm in ARMS}
                for draw in range(DRAWS):
                    margins = paired_margins(board["occupied"], board["known"], rate, width,
                                             draws[board["name"]][draw])
                    for arm, decoded in basis.decode_arms(margins, board["known"]).items():
                        work[0] += 1
                        hit = int(basis.exact(decoded, board["occupied"], board["known"]))
                        counts[arm] += hit
                        exacts[arm] += hit
                for arm in ARMS:
                    per_board[arm].append(round(exacts[arm]/DRAWS, 6))
            total = len(boards)*DRAWS
            table[f"{rate}|{width}"] = {
                "rate": rate, "width": width, "decodes": total,
                "exact_rate": {arm: round(counts[arm]/total, 6) for arm in ARMS},
                "gain_over_identity": (None if not counts["identity"] else
                                       round(counts["support"]/counts["identity"], 6)),
                "arithmetic_product": round(
                    sum((1.0-rate)**board["known_cells"] for board in boards)/len(boards), 9),
                "per_board_exact_rate": per_board}
    return table


def standard_error(rate, samples):
    return math.sqrt(max(rate*(1.0-rate), 1e-12)/samples)


def monotone(table, width, samples):
    """Non-increasing within the estimate's own binomial standard error at each adjacent pair."""
    violations = []
    points = sorted(((row["rate"], row["exact_rate"]["support"])
                     for key, row in table.items() if row["width"] == width and row["rate"] > 0))
    for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
        # Each point's own sampling error, at the pooled rate, is the honest tolerance for a pair.
        tolerance = 2.0*(standard_error(low_rate, samples)+standard_error(high_rate, samples))
        if high_rate > low_rate+tolerance:
            violations.append({"from_rate": low_e, "from": low_rate,
                               "to_rate": high_e, "to": high_rate,
                               "tolerance": round(tolerance, 6)})
    return violations


def crossing(table, width, arm, target=GATE_EXACT):
    points = sorted(((row["rate"], row["exact_rate"][arm])
                     for key, row in table.items() if row["width"] == width and row["rate"] > 0))
    for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
        if low_rate >= target:
            return {"reaches": True, "per_cell_error": low_e, "interpolated": False,
                    "at_rate": low_rate}
        if high_rate >= target:
            share = (target-low_rate)/(high_rate-low_rate)
            return {"reaches": True,
                    "per_cell_error": round(low_e*((high_e/low_e)**share), 9),
                    "interpolated": True, "between": [low_e, high_e]}
    best = max(((row["rate"], row["exact_rate"][arm]) for key, row in table.items()
                if row["width"] == width and row["rate"] > 0), key=lambda pair: pair[1])
    return {"reaches": False, "per_cell_error": None, "best_rate": best[0], "best": best[1]}


def verdict(crossing_block):
    if not crossing_block["reaches"]:
        return "support-short", ("no 95% crossing anywhere in the measured grid: the floor invariant "
                                 "cannot buy the release gate even at the best per-cell error measured")
    error = crossing_block["per_cell_error"]
    if error >= RULE["reaches_gate_at"]:
        return "support-reaches-gate", (
            f"95% exact at {error:.6f} per-cell error, at or above the reachable {RULE['reaches_gate_at']}")
    if error >= RULE["marginal_at"]:
        return "support-marginal", (
            f"95% exact only at {error:.6f}, inside the band a near-ceiling reader occupies")
    return "support-short", (
        f"95% exact only at {error:.6f} per-cell error, below the information ceiling's own "
        f"{RULE['marginal_at']}: the floor invariant does not buy the gate at any read the pixels "
        f"have been shown to support")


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
    violations = {str(width): monotone(table, width, samples) for width in WIDTHS}
    crossings = {str(width): {arm: crossing(table, width, arm) for arm in ARMS} for width in WIDTHS}
    gate_verdict, gate_rule = verdict(crossings["1.0"]["support"])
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
        "monotone_in_noise": {
            "passed": not any(violations.values()),
            "detail": (f"non-increasing within two binomial standard errors at {samples} samples a "
                       f"point; violations {violations}")},
        "ceiling_agrees_with_the_record": {
            # The information ceiling's error is 0.54%; the instrument must reproduce EXP-047's 0.727
            # there within its own sampling error, or the paired draws moved the population.
            "passed": abs(table["0.0054|1.0"]["exact_rate"]["support"]-0.726667) <= 0.03,
            "detail": (f"support exact at 0.0054 is {table['0.0054|1.0']['exact_rate']['support']} "
                       f"against EXP-047's 0.726667")},
    }
    gates_ok = all(block["passed"] for block in gates.values())

    report = {
        "status": "passed" if gates_ok else "failed",
        "instrument": "exp048-exactness-price",
        "trial": TRIAL, "replaces": REPLACES, "space": basis.SPACE, "seed": basis.SEED,
        "declared_receipt": args.receipt, "declared_memory_bytes": ceiling,
        "verdict": gate_verdict, "verdict_rule": gate_rule,
        "decides": ("the per-cell error at which the support-constrained decoder reaches the 95% "
                    "exact release gate, localised below the information ceiling's own error"),
        "relation_to_exp047": (
            "EXP-047's decoders, noise model and population are unchanged; only the grid (refined "
            "below 0.0026), the draw pairing and the monotonicity tolerance differ. EXP-047's report "
            "is retained unedited as the failed instrument (V-280)."),
        "rule": {
            "identity": "board = margin > 0 (the reader's own 0.0 crossing)",
            "support": ("maximum likelihood under 'every 4-connected component of occupied cells "
                        "touches the floor', by deterministic descent; ties resolve to removal"),
            "prefix": "EXP-035's per-column expected-disagreement prefix decoder, the control",
            "noise": ("per cell, N(+mu, s) on occupied and N(-mu, s) on empty truth with "
                      "mu = s*Phi^-1(e); the same standard draws are reused across rates"),
            "exact": "every known cell correct; unknown cells are neither scored nor changed",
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
                      "zero_noise": {arm: zero["exact_rate"][arm] for arm in ARMS},
                      "ceiling": table["0.0054|1.0"]["exact_rate"]["support"],
                      "gates": {name: block["passed"] for name, block in gates.items()}},
                     indent=2))
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
