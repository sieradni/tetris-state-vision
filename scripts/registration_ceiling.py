"""Information ceiling for corner accuracy on the deciding registration population.

`docs/PLAN.md` declares this measurement before Steps 1-2 spend anything: with the true board
granted, how far can the board lattice move before the captured pixels stop changing by more
than 8-bit quantization? That is the most optimistic reader imaginable - it already knows the
board - so the resulting number is an upper bound on any corner accuracy a learned reader could
reach on this population. If the bound sits above the plan's usability bar, scaling data under
the plan's Step 1 cannot fix registration.

The instrument is training-free and reads only the committed generator: the same
`sample_case_v3` population EXP-001 draws its cases from, warped to the canonical frame with the
same `render_compare` homography the registration instrument uses. For each case and each lattice
axis it bisects the smallest displacement, in cells, whose canonical raster differs from the
truth raster by more than the declared quantization floor. Half that displacement is the
achievable accuracy: displacements inside it produce indistinguishable pixels.

Three independent draws of the declared case count are measured, each with its own seeded sample
of the population, and the median is reported with a seeded bootstrap interval over cases, per
draw and pooled. Nothing here is a model, a threshold or a label policy; the number is an
information statement about the pixels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from exp001_corner_probe import CAPTURE_SIDE, P1_GROUPS, P1_SEED  # noqa: E402
from exp003_oracle_recovery import _population  # noqa: E402
from probe_model import require_bounded_job  # noqa: E402
from tetris_vision.render_compare import board_interior, canonical_board  # noqa: E402

DRAWS = 3
DRAW_CASES = 32
DRAW_SEED = 20261026
DRAW_STRIDE = 104729
QUANTIZATION_FLOOR = 1.0/255.0   # mean absolute RGB over the board interior
PROBE_LIMIT_CELLS = 2.5          # the plan's displacement curve ends here
BISECTIONS = 14
BOOTSTRAP = 2000
USABILITY_BAR_CELLS = 0.25
SOURCES = ("scripts/registration_ceiling.py",
           "scripts/exp001_corner_probe.py",
           "scripts/exp003_oracle_recovery.py",
           "scripts/m2_stream_v3.py",
           "src/tetris_vision/render_compare.py",
           "src/tetris_vision/refine.py")


def digest(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def shifted(lattice, axis, delta):
    """The same lattice translated by ``delta`` cells along one of its own axes."""
    origin = [float(value) for value in lattice.origin]
    u = [float(value) for value in lattice.u]
    v = [float(value) for value in lattice.v]
    direction = u if axis == "u" else v
    return SimpleNamespace(origin=[o + delta * d for o, d in zip(origin, direction)], u=u, v=v)


def resolution(image, lattice, axis):
    """Smallest displacement, in cells, that the captured pixels can distinguish."""
    base = canonical_board(image, lattice)

    def response(delta):
        moved = canonical_board(image, shifted(lattice, axis, delta))
        return float(board_interior((base - moved).abs()).mean())

    high = 0.5
    while high < PROBE_LIMIT_CELLS and response(high) <= QUANTIZATION_FLOOR:
        high = min(2*high, PROBE_LIMIT_CELLS)
    if response(high) <= QUANTIZATION_FLOOR:
        return PROBE_LIMIT_CELLS, True
    low = 0.0
    for _ in range(BISECTIONS):
        middle = (low + high) / 2
        if response(middle) > QUANTIZATION_FLOOR:
            high = middle
        else:
            low = middle
    return high, False


def percentile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def bootstrap_interval(values, seed):
    rng = random.Random(seed)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP)]
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def summary(values, seed):
    return {"count": len(values),
            "median": statistics.median(values),
            "mean": statistics.fmean(values),
            "p05": percentile(values, 0.05),
            "p95": percentile(values, 0.95),
            "maximum": max(values),
            "median_ci95": bootstrap_interval(values, seed)}


def git(*arguments):
    import subprocess
    return subprocess.run(("git", *arguments), cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def main():
    require_bounded_job()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expect-head", default=None)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    args = parser.parse_args()
    if args.cases != DRAW_CASES or args.draws != DRAWS:
        raise ValueError("the declared ceiling population is three draws of thirty-two cases")
    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    if args.expect_head and head != args.expect_head:
        raise SystemExit(f"head {head} differs from --expect-head {args.expect_head}")
    if dirty:
        raise SystemExit("the ceiling is measured on a clean tree")

    population, empty, failures, skipped = _population(P1_SEED, CAPTURE_SIDE)
    # EXP-001's own metadata records these construction failures; they are part of the
    # population's identity, so they are carried into the receipt rather than smoothed away.
    started = time.time()
    draws, pooled, per_client = [], [], {}
    for index in range(args.draws):
        seed = DRAW_SEED + DRAW_STRIDE*index
        picks = sorted(random.Random(seed).sample(range(len(population)), args.cases))
        ceilings = []
        for pick in picks:
            item = population[pick]
            case = item["case"]
            lattice = case.frame.state.board.lattice
            if lattice is None:
                raise SystemExit(f"case {pick} has no affine lattice")
            best, censored = 0.0, False
            for axis in ("u", "v"):
                displacement, clipped = resolution(case.frame.image, lattice, axis)
                best, censored = max(best, displacement/2), censored or clipped
            ceilings.append(best)
            per_client.setdefault(item["client"].name, []).append(best)
        draws.append({"draw": index, "seed": seed, "cases": args.cases,
                      "indices": picks,
                      "case_ceilings_cells": ceilings,
                      "summary": summary(ceilings, seed + 1)})
        pooled.extend(ceilings)

    result = {
        "instrument": "registration-ceiling",
        "reading": None,
        "declared": {"quantization_floor_rgb": QUANTIZATION_FLOOR,
                     "probe_limit_cells": PROBE_LIMIT_CELLS,
                     "bisections": BISECTIONS,
                     "bootstrap_resamples": BOOTSTRAP,
                     "draws": args.draws, "cases_per_draw": args.cases,
                     "draw_seed": DRAW_SEED, "draw_stride": DRAW_STRIDE,
                     "population_seed": P1_SEED, "population_groups": P1_GROUPS,
                     "capture_side": CAPTURE_SIDE,
                     "definition": "half the smallest lattice translation, in cells, whose "
                                   "canonical raster differs from the truth raster by more "
                                   "than 8-bit quantization"},
        "population": {"deciding_cases": len(population), "empty_cases": empty,
                       "skipped": skipped, "construction_failures": len(failures)},
        "draws": draws,
        "pooled": summary(pooled, DRAW_SEED + 7),
        "per_client_median_cells": {client: statistics.median(values)
                                    for client, values in sorted(per_client.items())},
        "usability_bar_cells": USABILITY_BAR_CELLS,
        "device": "cpu",
        "threads": int(__import__("os").environ.get("OMP_NUM_THREADS", "1")),
        "elapsed_seconds": round(time.time() - started, 3),
        "sources": {relative: digest(relative) for relative in SOURCES},
        "tree": {"head": head, "expect_head": args.expect_head, "dirty": dirty,
                 "tracked_files": len(git("ls-files").splitlines())},
    }
    low, high = result["pooled"]["median_ci95"]
    if low > USABILITY_BAR_CELLS:
        label = "pivot"
    elif high <= USABILITY_BAR_CELLS:
        label = "proceed"
    else:
        label = "undecided"
    result["reading"] = label
    result["verdict"] = {
        "rule": "pivot when the pooled median's 95% interval lies entirely above the bar; "
                "proceed when it lies entirely at or below it; otherwise undecided",
        "bar_cells": USABILITY_BAR_CELLS, "median_cells": result["pooled"]["median"],
        "median_ci95": [low, high], "reading": label}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reading": label, "median_cells": result["pooled"]["median"],
                      "median_ci95": [low, high], "receipt": str(args.receipt)}))


if __name__ == "__main__":
    main()
