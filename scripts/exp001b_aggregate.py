"""Aggregate EXP-001b's two seed receipts and apply the pre-registered reading.

Run only after both seeds finish with ``status == "complete"``.  The receipt commits
every case's target corners and every iteration's predicted corners, so each seed's
per-iteration summary and its reading are re-derivable from committed bytes.

Usage:
    python scripts/exp001b_aggregate.py \
        --input runs/exp001b-refine-s1/result.json \
        --input runs/exp001b-refine-s2/result.json \
        --output docs/exp001b-render-compare.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from exp001_corner_probe import P1_SCORED, P1_TOTAL, summarize
from exp001b_render_compare import (ITERATIONS, MECHANISM, mechanism_one_baseline,
                                    reading, verdict)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEEDS = (20261026, 20261027)
SUMMARY_KEYS = ("corner_mean", "corner_p95", "corner_max",
                "case_mean", "case_p95", "case_max")


def _load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError(f"{path}: status is {data.get('status')!r}, not complete")
    if data.get("experiment") != "EXP-001b":
        raise ValueError(f"{path}: not an EXP-001b receipt")
    if data.get("population", {}).get("scored_cases") != P1_SCORED:
        raise ValueError(f"{path}: scored population differs")
    if data.get("population", {}).get("total_cases") != P1_TOTAL:
        raise ValueError(f"{path}: total population differs")
    cases = data.get("cases", [])
    if len(cases) != P1_SCORED:
        raise ValueError(f"{path}: expected {P1_SCORED} case rows")
    for case in cases:
        if len(case.get("predicted_corners_px", [])) != ITERATIONS:
            raise ValueError(f"{path}: case {case.get('sample_id')} lacks {ITERATIONS} iterations")
        if len(case.get("corner_errors_cells", [])) != ITERATIONS:
            raise ValueError(f"{path}: case {case.get('sample_id')} lacks error rows")
    return data


def _same(left, right):
    return all(math.isclose(left[key], right[key], rel_tol=0, abs_tol=1e-8)
               for key in SUMMARY_KEYS)


def _recompute(data):
    return {str(index): summarize([case["corner_errors_cells"][index]
                                   for case in data["cases"]])
            for index in range(ITERATIONS)}


def combine(results):
    seeds = sorted(results, key=lambda data: data["seed"])
    if tuple(data["seed"] for data in seeds) != EXPECTED_SEEDS:
        raise ValueError(f"expected seeds {EXPECTED_SEEDS}, got {[data['seed'] for data in seeds]}")
    first = seeds[0]
    ids = [case["sample_id"] for case in first["cases"]]
    if len(ids) != P1_SCORED or len(set(ids)) != P1_SCORED:
        raise ValueError("case identities are not unique")
    failures = first["population"]["coverage_failures"]
    if len(failures) != 2:
        raise ValueError("two coverage failures must be reported")
    for data in seeds:
        if [case["sample_id"] for case in data["cases"]] != ids:
            raise ValueError("seeds scored different cases")
        if data["population"]["coverage_failures"] != failures:
            raise ValueError("seeds report different coverage failures")
        recomputed = _recompute(data)
        for index in range(ITERATIONS):
            if not _same(recomputed[str(index)], data["by_iteration"][str(index)]):
                raise ValueError(f"seed {data['seed']} iteration {index} does not re-derive")
        final, coarse = recomputed[str(ITERATIONS - 1)], recomputed["0"]
        if not _same(final, data["metrics"]) or not _same(coarse, data["metrics_coarse"]):
            raise ValueError(f"seed {data['seed']} headline metrics do not re-derive")
        if data["verdict"]["reading"] != reading(final, coarse):
            raise ValueError(f"seed {data['seed']} reading differs from its metrics")
        if data["verdict"]["pass"] != (data["verdict"]["reading"] == "refine-passes"):
            raise ValueError(f"seed {data['seed']} pass flag differs from its reading")

    merged = []
    for index, sample_id in enumerate(ids):
        source = first["cases"][index]
        for data in seeds:
            case = data["cases"][index]
            if case["target_corners_px"] != source["target_corners_px"]:
                raise ValueError("seeds scored different targets")
            if case["effective_cell_px"] != source["effective_cell_px"]:
                raise ValueError("seeds scored different scales")
        merged.append({
            "sample_id": sample_id,
            "split": source["split"],
            "client": source["client"],
            "group_index": source["group_index"],
            "view": source["view"],
            "effective_cell_px": source["effective_cell_px"],
            "target_corners_px": source["target_corners_px"],
            "seeds": {
                str(data["seed"]): {
                    "predicted_corners_px": data["cases"][index]["predicted_corners_px"],
                    "corner_errors_cells": data["cases"][index]["corner_errors_cells"],
                }
                for data in seeds
            },
        })

    aggregate = {
        str(index): summarize([case["seeds"][str(seed["seed"])]["corner_errors_cells"][index]
                               for case in merged for seed in seeds])
        for index in range(ITERATIONS)
    }
    readings = [data["verdict"]["reading"] for data in seeds]
    if any(label == "refine-fails" for label in readings):
        label = "refine-fails"
    elif any(label == "refine-moves-without-clearing" for label in readings):
        label = "refine-moves-without-clearing"
    else:
        label = "refine-passes"
    passed = label == "refine-passes"
    aggregate_verdict = {
        "mechanism": MECHANISM,
        "reading": label,
        "pass": passed,
        "pass_by_seed": [data["verdict"]["pass"] for data in seeds],
        "reading_by_seed": readings,
        "mean_bar_cells": seeds[0]["verdict"]["mean_bar_cells"],
        "p95_bar_cells": seeds[0]["verdict"]["p95_bar_cells"],
        "pooled_final_mean_cells": aggregate[str(ITERATIONS - 1)]["corner_mean"],
        "pooled_final_p95_cells": aggregate[str(ITERATIONS - 1)]["corner_p95"],
        "pooled_coarse_mean_cells": aggregate["0"]["corner_mean"],
        "pooled_coarse_p95_cells": aggregate["0"]["corner_p95"],
        "exp002_unblocked": passed,
        "candidate_b_retired": label == "refine-fails",
        "further_mechanism_required": label == "refine-moves-without-clearing",
        "reason": ("every seed meets mean <= 0.25 cell and p95 <= 0.40 cell" if passed else
                   "the worst seed's pre-registered reading applies"),
    }
    return {
        "format": "exp001b-render-compare-receipt/1",
        "status": "complete",
        "experiment": "EXP-001b",
        "date": "2026-11-17",
        "mechanism": MECHANISM,
        "population": first["population"],
        "training": {
            "split": first["training"]["split"],
            "seed": first["training"]["seed"],
            "cases": first["training"]["cases"],
            "clients": first["training"]["clients"],
            "steps_requested": first["training"]["steps_requested"],
            "batch_size": 1,
            "optimizer": first["training"]["optimizer"],
            "loss": first["training"]["loss"],
        },
        "geometry": first["model"]["geometry"],
        "seeds": [
            {
                "seed": data["seed"],
                "status": data["status"],
                "metrics": data["metrics"],
                "metrics_coarse": data["metrics_coarse"],
                "by_iteration": data["by_iteration"],
                "by_client": data["by_client"],
                "by_split": data["by_split"],
                "verdict": data["verdict"],
                "model": data["model"],
                "training": data["training"],
                "source_sha256": data["source_sha256"],
                "refine_source_sha256": data["refine_source_sha256"],
                "supervisor_sha256": data["supervisor_sha256"],
                "job_ceiling_bytes": data["job_ceiling_bytes"],
                "capture_side": data["capture_side"],
                "elapsed_seconds": data["elapsed_seconds"],
            }
            for data in seeds
        ],
        "aggregate": aggregate,
        "verdict": aggregate_verdict,
        "coverage_failures": failures,
        "references": first["references"],
        "mechanism_1_baseline": mechanism_one_baseline(),
        "cases": merged,
        "claim": ("Canonical-frame residual refinement on 326 P1 cases, two seeds. "
                  "No occupancy, type, reader or real-image accuracy is claimed."),
        "reproduction": {
            "inputs": [f"runs/exp001b-refine-s{index+1}/result.json"
                       for index in range(len(seeds))],
            "script": "scripts/exp001b_aggregate.py",
            "weights": [data["model"]["weights_path"] for data in seeds],
            "note": ("Weights and pixels are retained under runs/ and are not committed; "
                     "the per-case targets and per-iteration corners in this receipt make "
                     "every summary recomputable from committed bytes. The predictions "
                     "themselves are stored, not independently regenerable without those "
                     "weights."),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/exp001b-render-compare.json")
    args = parser.parse_args()
    receipt = combine([_load(path) for path in args.input])
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"],
        "seeds": [{"seed": seed["seed"],
                   "coarse": seed["metrics_coarse"]["corner_mean"],
                   "final": seed["metrics"]["corner_mean"],
                   "final_p95": seed["metrics"]["corner_p95"],
                   "reading": seed["verdict"]["reading"]}
                  for seed in receipt["seeds"]],
        "aggregate": {key: {name: value[name] for name in ("corner_mean", "corner_p95")}
                      for key, value in receipt["aggregate"].items()},
        "verdict": receipt["verdict"],
        "coverage_failures": [failure["sample_id"]
                              for failure in receipt["coverage_failures"]],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
