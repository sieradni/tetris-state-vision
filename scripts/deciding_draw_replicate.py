"""A replicate block for every published registration number on the deciding 32-case draw.

`docs/PLAN.md` partial goal 0b asks that no published registration number be a single draw.
`docs/DECISION_AUDIT.md` row 14 names the deciding population: every M-series registration number
is decided on the same 32 cases - the deterministic stride draw `index(i) = round(i * 300 / 31)`
over P1's 301 visible non-empty cases - and until now no published number carried an interval.

This instrument rereads the committed per-case corner errors of the nine artifacts that decide on
that draw (`EXP-005` to `EXP-013`), reproduces every published mean and p95 from those bytes, and
refuses to report if any of them misses the declared `1e-6`-cell tolerance. It then reports three
independent draws of the measured boards and a seeded board-bootstrap interval for each figure,
with the client, archetype and split composition of every draw.

What it can and cannot measure is stated in the receipt rather than implied: only the 32 drawn
cases were ever measured, and the other 269 cases of the 301 carry no committed per-case evidence.
A draw of 32 *from the 301* therefore cannot be computed from committed bytes, and this block does
not pretend to; its draws resample the measured boards and measure within-draw uncertainty. The
selection variance of the stride draw remains unmeasured, and the receipt names the cost of
measuring it.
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
FORMAT = 1

SOURCES = ("scripts/deciding_draw_replicate.py",
           "scripts/exp013_raster_agreement.py",
           "scripts/exp003_oracle_recovery.py")

TARGETS = (
    {"experiment": "EXP-005", "artifact": "docs/exp005-quad-refine.json",
     "prefix": "corner", "errors": "final_errors_cells",
     "reading": "render-and-compare geometry refinement"},
    {"experiment": "EXP-006", "artifact": "docs/exp006-family-search.json",
     "prefix": "corner", "errors": "final_errors_cells",
     "reading": "low-dimensional family registration search"},
    {"experiment": "EXP-007", "artifact": "docs/exp007-template-mismatch.json",
     "prefix": "corner", "errors": "final_errors_cells",
     "reading": "matched-appearance family search on the aliased client"},
    {"experiment": "EXP-008", "artifact": "docs/exp008-blur-continuation.json",
     "prefix": "corner", "errors": "final_errors_cells",
     "reading": "roughness and blur-continuation on the aliased client"},
    {"experiment": "EXP-009", "artifact": "docs/exp009-objective-profile.json",
     "prefix": "corner", "errors": "final_errors_cells",
     "reading": "objective profile around the committed answer"},
    {"experiment": "EXP-010", "artifact": "docs/exp010-basin-escape.json",
     "prefix": "escape", "errors": "escaped_errors_cells",
     "reading": "modest escape from the committed answer"},
    {"experiment": "EXP-011", "artifact": "docs/exp011-stronger-escape.json",
     "prefix": "escape", "errors": "escaped_errors_cells",
     "reading": "stronger escape across the measured ridge"},
    {"experiment": "EXP-012", "artifact": "docs/exp012-basin-consensus.json",
     "prefix": "consensus", "errors": "consensus_errors_cells",
     "reading": "truth-side basin chosen by consensus"},
    {"experiment": "EXP-013", "artifact": "docs/exp013-raster-agreement-r3.json",
     "prefix": "accepted", "errors": "accepted_errors_cells",
     "reading": "two-raster agreement gate"},
    {"experiment": "EXP-013", "artifact": "docs/exp013-raster-agreement-r3.json",
     "prefix": "baseline", "errors": "answer_errors_cells",
     "reading": "the committed answer, beside the gate"},
    {"experiment": "EXP-013", "artifact": "docs/exp013-raster-agreement-r3.json",
     "prefix": "accept_all", "errors": "accept_all_errors_cells",
     "reading": "the blind control, beside the gate"},
    {"experiment": "EXP-013", "artifact": "docs/exp013-raster-agreement-r3.json",
     "prefix": "soft_only", "errors": "soft_only_errors_cells",
     "reading": "soft winner published without the gate"},
)

ALIASED = {"experiment": "EXP-013", "artifact": "docs/exp013-raster-agreement-r3.json",
           "figure": "aliased_accepted_mean_cells",
           "errors": "accepted_errors_cells",
           "bar_key": "aliased_accepted_mean_predicted",
           "reading": "the aliased client's accepted mean, against its own tolerance"}


def digest(relative):
    """Content digest with CRLF folded to LF, the `tools/check_frozen_evidence.py` convention."""
    return hashlib.sha256((ROOT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*arguments):
    return subprocess.run(("git", *arguments), cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def percentile(values, fraction):
    """Linear interpolation at a fraction, identical to `exp003_oracle_recovery._percentile`.

    Duplicated rather than imported because that module loads the generator and the probe model;
    `tests/test_deciding_draw_replicate.py` compares the two implementations.
    """
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("empty percentile input")
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def statistic(values, quantile):
    return statistics.fmean(values) if quantile is None else percentile(values, quantile / 100.0)


def bootstrap(values_by_case, quantile, seed):
    """Board-level bootstrap: cases are the sampling unit, corners inside a case are not."""
    rng = random.Random(seed)
    statistics_ = []
    for _ in range(BOOTSTRAP):
        picked = rng.choices(values_by_case, k=len(values_by_case))
        statistics_.append(statistic([value for case in picked for value in case], quantile))
    return [percentile(statistics_, 0.025), percentile(statistics_, 0.975)]


def composition(cases, indices):
    counts = {"client": {}, "archetype": {}, "split": {}}
    for index in indices:
        for key in counts:
            value = cases[index][key]
            counts[key][value] = counts[key].get(value, 0) + 1
    return {key: dict(sorted(value.items())) for key, value in counts.items()}


def draw_block(values_by_case, cases, quantile, seed_base):
    draws = []
    for index in range(DRAWS):
        seed = seed_base + DRAW_STRIDE * index
        indices = sorted(random.Random(seed).choices(range(len(values_by_case)),
                                                    k=len(values_by_case)))
        drawn = [values_by_case[pick] for pick in indices]
        value = statistic([item for case in drawn for item in case], quantile)
        draws.append({"draw": index, "seed": seed, "indices": indices,
                      "unique_cases": len(set(indices)),
                      "composition": composition(cases, indices),
                      "value": value, "ci95": bootstrap(drawn, quantile, seed + 1)})
    return draws


def figure_block(data, cases, figure, errors, quantile, bar, reading, experiment):
    values_by_case = [[float(value) for value in case[errors]] for case in cases]
    published = float(data["verdict"][figure])
    reproduced = statistic([value for case in values_by_case for value in case], quantile)
    difference = abs(reproduced - published)
    if difference > REPRODUCTION_TOLERANCE_CELLS:
        raise SystemExit(f"{experiment} {figure}: recomputed {reproduced!r} differs from the "
                         f"published {published!r} by {difference!r} cells")
    interval = bootstrap(values_by_case, quantile, DRAW_SEED + 7)
    draws = draw_block(values_by_case, cases, quantile, DRAW_SEED)
    return {
        "experiment": experiment, "figure": figure, "reading": reading,
        "statistic": "mean" if quantile is None else f"p{quantile:g}",
        "published": published, "reproduced": reproduced,
        "reproduction_difference_cells": difference,
        "cases": len(cases), "corners": sum(len(case) for case in values_by_case),
        "bar_cells": bar,
        "full_population": {"value": reproduced, "ci95": interval},
        "draws": draws,
        "interval_crosses_bar": interval[0] <= bar <= interval[1],
        "draws_crossing_bar": sum(draw["ci95"][0] <= bar <= draw["ci95"][1] for draw in draws),
    }


def build():
    started = time.time()
    loaded, blocks = {}, []
    for target in TARGETS:
        data = loaded.setdefault(target["artifact"],
                                 json.loads((ROOT / target["artifact"]).read_text(encoding="utf-8")))
        cases = data["cases"]
        for quantile, suffix, bar_key in ((None, "mean", "bar_mean_cells"),
                                          (95, "p95", "bar_p95_cells")):
            figure = f"{target['prefix']}_{suffix}_cells"
            if figure not in data["verdict"]:
                continue
            blocks.append(figure_block(data, cases, figure, target["errors"], quantile,
                                       float(data["verdict"][bar_key]), target["reading"],
                                       target["experiment"]))

    aliased_data = loaded.setdefault(ALIASED["artifact"],
                                     json.loads((ROOT / ALIASED["artifact"]).read_text(encoding="utf-8")))
    aliased_client = aliased_data["verdict"]["aliased_client"]
    aliased_cases = [case for case in aliased_data["cases"] if case["client"] == aliased_client]
    blocks.append(figure_block(aliased_data, aliased_cases, ALIASED["figure"], ALIASED["errors"],
                               None, float(aliased_data["verdict"][ALIASED["bar_key"]]),
                               ALIASED["reading"], ALIASED["experiment"]))

    identities = {path: [case["sample_id"] for case in data["cases"]]
                  for path, data in loaded.items()}
    draws = {path: data["population"].get("draw_indices") for path, data in loaded.items()}
    first = next(iter(identities))
    if any(ids != identities[first] for ids in identities.values()):
        raise SystemExit("the artifacts do not share one case list")
    if any(picks != draws[first] for picks in draws.values()):
        raise SystemExit("the artifacts do not share one draw")
    if len(identities[first]) != DRAW_CASES or len(draws[first]) != DRAW_CASES:
        raise SystemExit("the deciding draw is not thirty-two cases")

    cases = next(iter(loaded.values()))["cases"]
    crossing = [f"{block['experiment']} {block['figure']}" for block in blocks
                if block["interval_crosses_bar"]]
    result = {
        "instrument": "deciding-draw-replicate",
        "format": FORMAT,
        "purpose": "PLAN.md 0b: three independent draws with intervals for every published "
                   "registration number decided on the 32-of-301 stride draw",
        "declared": {
            "statistic": "pooled mean or p95 of the Euclidean corner error in effective cells",
            "population": "the 32 cases of the deterministic stride draw over P1's 301 visible "
                          "non-empty cases",
            "draws": DRAWS, "cases_per_draw": DRAW_CASES, "with_replacement": True,
            "draw_seed": DRAW_SEED, "draw_stride": DRAW_STRIDE,
            "draw_rule": "random.Random(draw_seed + draw_stride*index).choices(range(32), k=32), "
                         "sorted; draws resample the measured boards because they are the only "
                         "measured boards",
            "bootstrap_resamples": BOOTSTRAP,
            "interval": "2.5-97.5 percentile of the seeded board bootstrap; boards are the "
                        "sampling unit, corners inside a board are not independent",
            "reproduction_tolerance_cells": REPRODUCTION_TOLERANCE_CELLS,
        },
        "population": {
            "cases": len(cases), "population_cases": 301,
            "unmeasured_cases": 301 - len(cases),
            "draw_rule": "index(i) = round(i * 300 / 31), i = 0..31",
            "draw_indices": draws[first],
            "case_ids_sha256": hashlib.sha256("\n".join(identities[first]).encode()).hexdigest(),
            "composition": composition(cases, list(range(len(cases)))),
            "identity": "every artifact in the block lists the same 32 sample ids and the same "
                        "draw indices",
        },
        "limits": {
            "selection_variance": "not measured: the 269 undrawn cases have no committed per-case "
                                  "measurement, so a draw of 32 from the 301 cannot be computed "
                                  "from committed bytes",
            "what_this_block_is": "within-draw uncertainty on the published figures, which is "
                                  "what a single draw can carry without new measurement",
            "cost_to_measure_the_rest": "the deciding chain for one case is three stages "
                                        "(EXP-008 answer, EXP-012 candidates, EXP-013 score); "
                                        "EXP-013 measured 32 cases in 137.0 s, so the 269 "
                                        "unmeasured cases are about 19 minutes of bounded CPU, "
                                        "and a 32-case draw replicate 96 cases about 7 minutes",
        },
        "blocks": blocks,
        "verdict": {
            "rule": "report only when every published figure reproduces from the committed "
                    "per-case arrays within the declared tolerance; the block measures "
                    "within-draw uncertainty and does not move a threshold",
            "reproduced": True, "figures": len(blocks),
            "intervals_crossing_bar": crossing,
            "reason": f"{len(crossing)} of {len(blocks)} published figures have a 95% interval "
                      "that crosses their own bar",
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
        raise SystemExit("the deciding-draw block is measured on a clean tree")

    result = build()
    result["tree"] = {"head": head, "expect_head": args.expect_head, "dirty": dirty,
                      "tracked_files": len(git("ls-files").splitlines())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['verdict']['figures']} figures reproduced; crossing: "
          f"{result['verdict']['intervals_crossing_bar']}")


if __name__ == "__main__":
    main()
