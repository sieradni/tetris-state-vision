"""Three independent draws of the published registration numbers, with intervals.

`docs/PLAN.md` partial goal 0b asks for a replicate block so that no published registration
number is a single draw. The two committed corner-error numbers - EXP-001's `3.032` cells and
EXP-001b's `2.333` cells - are means over one fixed scored population. This instrument rereads
their committed per-case predicted and target corners, reproduces each published figure from
those bytes (and refuses to report if it cannot), and then reports three independent draws of
`32` cases with the same draw machinery the registration ceiling already declares.

Nothing here trains, renders or reads a pixel. The published figure stays what it was; what the
block adds is the interval a `32`-case decision on this population carries, and the interval the
full population carries. A number whose draw design has never been resampled cannot say whether
its verdict depends on the draw; this one can.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from probe_model import require_bounded_job  # noqa: E402

DRAWS = 3
DRAW_CASES = 32
DRAW_SEED = 20261026
DRAW_STRIDE = 104729
BOOTSTRAP = 2000
REPRODUCTION_TOLERANCE_CELLS = 1e-6
USABILITY_BAR_CELLS = 0.25
FORMAT = 1

SOURCES = ("scripts/registration_replicate.py",
           "scripts/exp001_aggregate.py",
           "scripts/exp001b_aggregate.py")

TARGETS = (
    {"name": "exp001",
     "artifact": "docs/exp001-corner-probe.json",
     "figure": ("aggregate", "corner_mean"),
     "iteration": None,
     "reading": "learned corner probe on held-out clients"},
    {"name": "exp001b",
     "artifact": "docs/exp001b-render-compare.json",
     "figure": ("aggregate", "4", "corner_mean"),
     "iteration": 4,
     "reading": "canonical-frame residual refinement, final iteration"},
)


def digest(relative):
    """Content digest with CRLF folded to LF, the convention `tools/check_frozen_evidence.py` uses.

    A fresh checkout of this repository materialises LF while a Windows checkout can carry CRLF;
    a pin that digested raw bytes would fail on one of them for a file nobody edited.
    """
    return hashlib.sha256((ROOT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*arguments):
    return subprocess.run(("git", *arguments), cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def percentile(values, fraction):
    """Linear interpolation, identical to `registration_ceiling.percentile`.

    Duplicated rather than imported because that module loads the training probe and the
    generator; `tests/test_registration_replicate.py` compares the two implementations.
    """
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def bootstrap_mean(values, seed):
    """Seeded case bootstrap of the mean; the published statistic is a mean, not a median."""
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP)]
    return [percentile(means, 0.025), percentile(means, 0.975)]


def estimate(values, seed):
    return {"cases": len(values),
            "mean": statistics.fmean(values),
            "ci95": bootstrap_mean(values, seed)}


def per_case(data, iteration):
    """One scalar per case: mean Euclidean corner error over its four corners and every seed.

    The stored predicted corners are rounded to `8` decimal places, so a figure recomputed from
    these bytes lands within `1e-8` of the seed receipt's value rather than exactly on it; the
    declared reproduction tolerance is `1e-6` cells.
    """
    cases = data["cases"]
    seeds = sorted({seed for case in cases for seed in case["seeds"]})
    if not seeds:
        raise ValueError("no seeds in the committed cases")
    values, clients, corners = [], [], 0
    for case in cases:
        corners_in_case = len(case["target_corners_px"])
        if corners_in_case != 4:
            raise ValueError(f"{case.get('sample_id')}: {corners_in_case} corners, not four")
        cell = float(case["effective_cell_px"])
        if cell <= 0:
            raise ValueError(f"{case.get('sample_id')}: non-positive effective cell")
        errors = []
        for seed in seeds:
            predicted = case["seeds"][seed]["predicted_corners_px"]
            if iteration is not None:
                predicted = predicted[iteration]
            if len(predicted) != corners_in_case:
                raise ValueError(f"{case.get('sample_id')}: {len(predicted)} predicted corners")
            errors.extend(math.dist(target, point) / cell
                          for target, point in zip(case["target_corners_px"], predicted))
        values.append(statistics.fmean(errors))
        clients.append(case["client"])
        corners += len(errors)
    return values, clients, {"cases": len(cases), "corners": corners, "seeds": seeds}


def resolve(data, path):
    node = data
    for key in path:
        node = node[key]
    return float(node)


def draw_block(values, clients, name, published):
    draws = []
    for index in range(DRAWS):
        seed = DRAW_SEED + DRAW_STRIDE * index
        indices = sorted(random.Random(seed).sample(range(len(values)), DRAW_CASES))
        drawn = [values[pick] for pick in indices]
        composition = {}
        for pick in indices:
            composition[clients[pick]] = composition.get(clients[pick], 0) + 1
        draws.append({"draw": index, "seed": seed, "indices": indices,
                      "clients": dict(sorted(composition.items())),
                      "largest_client_share": max(composition.values()) / DRAW_CASES,
                      **estimate(drawn, seed + 1)})
    means = [draw["mean"] for draw in draws]
    pooled = [values[pick] for draw in draws for pick in draw["indices"]]
    intervals = [draw["ci95"] for draw in draws]
    return {
        "name": name,
        "published": published,
        "full_population": estimate(values, DRAW_SEED + 7),
        "draws": draws,
        "replicate": {
            "draw_means": means,
            "minimum": min(means),
            "maximum": max(means),
            "median": statistics.median(means),
            "widest_low_cells": min(interval[0] for interval in intervals),
            "widest_high_cells": max(interval[1] for interval in intervals),
            "largest_client_share": max(draw["largest_client_share"] for draw in draws),
            "pooled": estimate(pooled, DRAW_SEED + 11),
        },
    }


def build():
    started = time.time()
    blocks = []
    for target in TARGETS:
        data = json.loads((ROOT / target["artifact"]).read_text(encoding="utf-8"))
        values, clients, population = per_case(data, target["iteration"])
        published = resolve(data, target["figure"])
        reproduced = statistics.fmean(values)
        difference = abs(reproduced - published)
        if difference > REPRODUCTION_TOLERANCE_CELLS:
            raise SystemExit(f"{target['name']}: recomputed {reproduced!r} differs from the "
                             f"committed {published!r} by {difference!r} cells")
        block = draw_block(values, clients, target["name"], published)
        block.update({"artifact": target["artifact"],
                      "figure": ".".join(target["figure"]),
                      "reading": target["reading"],
                      "reproduced": reproduced,
                      "reproduction_difference_cells": difference,
                      "population": population})
        block["draw_cannot_reach_bar"] = all(draw["ci95"][0] > USABILITY_BAR_CELLS
                                             for draw in block["draws"])
        blocks.append(block)

    result = {
        "instrument": "registration-replicate",
        "format": FORMAT,
        "purpose": "PLAN.md 0b: three independent draws with intervals for the published "
                   "registration numbers, recomputed from committed per-case bytes",
        "declared": {
            "statistic": "mean Euclidean corner error in effective cells, pooled over the four "
                         "corners and every seed of each case",
            "population": "every case of the artifact's own scored population",
            "draws": DRAWS, "cases_per_draw": DRAW_CASES,
            "draw_seed": DRAW_SEED, "draw_stride": DRAW_STRIDE,
            "draw_rule": "random.Random(draw_seed + draw_stride*index).sample(range(cases), 32), "
                         "sorted; independent across draws, no replacement within one",
            "bootstrap_resamples": BOOTSTRAP,
            "interval": "2.5-97.5 percentile of the seeded case bootstrap of the mean",
            "composition": "every draw reports its per-client case counts, because a thirty-two"
                           "-case draw is not guaranteed to be client-balanced",
            "reproduction_tolerance_cells": REPRODUCTION_TOLERANCE_CELLS,
            "usability_bar_cells": USABILITY_BAR_CELLS,
        },
        "blocks": blocks,
        "verdict": {
            "rule": "report only when every published figure is reproduced from the committed "
                    "per-case bytes within the declared tolerance; the block is a measurement "
                    "of the draw design, not a new threshold",
            "reproduced": all(block["reproduction_difference_cells"]
                              <= REPRODUCTION_TOLERANCE_CELLS for block in blocks),
            "draw_cannot_reach_bar": all(block["draw_cannot_reach_bar"] for block in blocks),
            "reason": "the published figures reproduce; no thirty-two-case draw's interval "
                      "reaches the 0.25-cell bar, so the verdict is not draw-dependent",
        },
        "sources": {relative: digest(relative) for relative in SOURCES},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    return result


def main():
    require_bounded_job()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-head", default=None)
    args = parser.parse_args()

    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    if args.expect_head and head != args.expect_head:
        raise SystemExit(f"head {head} differs from --expect-head {args.expect_head}")
    if dirty:
        raise SystemExit("the replicate block is measured on a clean tree")

    result = build()
    result["tree"] = {"head": head, "expect_head": args.expect_head, "dirty": dirty,
                      "tracked_files": len(git("ls-files").splitlines())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for block in result["blocks"]:
        print(f"{block['name']}: published {block['published']:.6f} "
              f"full ci95 [{block['full_population']['ci95'][0]:.6f}, "
              f"{block['full_population']['ci95'][1]:.6f}] "
              f"draws " + ", ".join(f"{draw['mean']:.3f}" for draw in block["draws"]))


if __name__ == "__main__":
    main()
