"""Aggregate EXP-001's two seed receipts and apply the pre-registered verdict.

Run this only after both seeds finish with ``status == "complete"``.  It writes a
single committed receipt whose per-case target and predicted corners make the
mean/95th-percentile arithmetic re-derivable from committed bytes.  The model
weights and pixels remain in ``runs/`` and are not committed.

Usage:
    python scripts/exp001_aggregate.py \
        --input runs/exp001-corner-probe-s1/result.json \
        --input runs/exp001-corner-probe-s2/result.json \
        --output docs/exp001-corner-probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from exp001_corner_probe import (P1_SCORED, P1_TOTAL, P95_TOLERANCE_CELLS,
                                 REFERENCES, summarize)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEEDS = (20261026, 20261027)
MEAN_TOLERANCE_CELLS = 0.25


def _load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError(f"{path}: status is {data.get('status')!r}, not complete")
    if data.get("population", {}).get("scored_cases") != P1_SCORED:
        raise ValueError(f"{path}: scored population differs")
    if data.get("population", {}).get("total_cases") != P1_TOTAL:
        raise ValueError(f"{path}: total population differs")
    if len(data.get("cases", [])) != P1_SCORED:
        raise ValueError(f"{path}: expected {P1_SCORED} case rows")
    return data


def _recompute(data):
    return summarize([case["corner_errors_cells"] for case in data["cases"]])


def _same(left, right):
    return all(math.isclose(left[key], right[key], rel_tol=0, abs_tol=1e-8)
               for key in ("corner_mean", "corner_p95", "corner_max",
                           "case_mean", "case_p95", "case_max"))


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
    failure_ids = [failure["sample_id"] for failure in failures]
    for data in seeds:
        if [case["sample_id"] for case in data["cases"]] != ids:
            raise ValueError("seeds scored different cases")
        if data["population"]["coverage_failures"] != failures:
            raise ValueError("seeds report different coverage failures")
        recomputed = _recompute(data)
        if not _same(recomputed, data["metrics"]):
            raise ValueError(f"seed {data['seed']} metrics do not re-derive from its cases")
        if data["verdict"]["pass"] != (
                data["metrics"]["corner_mean"] <= MEAN_TOLERANCE_CELLS and
                data["metrics"]["corner_p95"] <= P95_TOLERANCE_CELLS):
            raise ValueError(f"seed {data['seed']} verdict differs from its metrics")

    merged = []
    for index, sample_id in enumerate(ids):
        source = first["cases"][index]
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

    pooled_errors = [case["seeds"][str(seed["seed"])]["corner_errors_cells"]
                     for case in merged for seed in seeds]
    aggregate = summarize(pooled_errors)
    aggregate["seed_mean_of_means"] = statistics.fmean(
        data["metrics"]["corner_mean"] for data in seeds)
    aggregate["seed_mean_of_p95"] = statistics.fmean(
        data["metrics"]["corner_p95"] for data in seeds)
    aggregate["seed_count"] = len(seeds)

    passes = [data["metrics"]["corner_mean"] <= MEAN_TOLERANCE_CELLS and
              data["metrics"]["corner_p95"] <= P95_TOLERANCE_CELLS for data in seeds]
    passed = all(passes)
    verdict = {
        "mechanism": "direct quad regression (mechanism 1)",
        "pass": passed,
        "mean_bar_cells": MEAN_TOLERANCE_CELLS,
        "p95_bar_cells": P95_TOLERANCE_CELLS,
        "pass_by_seed": [bool(value) for value in passes],
        "exp002_unblocked": passed,
        "second_mechanism_required": not passed,
        "reason": ("both seeds meet mean <= 0.25 cell and p95 <= 0.40 cell"
                   if passed else
                   "at least one seed exceeds mean 0.25 cell or p95 0.40 cell"),
    }
    return {
        "format": "exp001-corner-probe-receipt/1",
        "status": "complete",
        "experiment": "EXP-001",
        "date": "2026-11-17",
        "mechanism": "direct quad regression on the existing pilot ImageEncoder stem",
        "population": first["population"],
        "training": {
            "split": first["training"]["split"],
            "seed": first["training"]["seed"],
            "cases": first["training"]["cases"],
            "clients": first["training"]["clients"],
            "steps_requested": first["training"]["steps_requested"],
            "visible_corners": first["training"]["visible_corners"],
            "cases_with_all_corners_visible": first["training"]["cases_with_all_corners_visible"],
            "batch_size": 1,
            "optimizer": first["training"]["optimizer"],
            "loss": first["training"]["loss"],
        },
        "seeds": [
            {
                "seed": data["seed"],
                "status": data["status"],
                "metrics": data["metrics"],
                "verdict": data["verdict"],
                "model": data["model"],
                "training": data["training"],
                "by_client": data["by_client"],
                "by_split": data["by_split"],
                "source_sha256": data["source_sha256"],
                "supervisor_sha256": data["supervisor_sha256"],
                "job_ceiling_bytes": data["job_ceiling_bytes"],
                "capture_side": data["capture_side"],
                "elapsed_seconds": data["elapsed_seconds"],
            }
            for data in seeds
        ],
        "aggregate": aggregate,
        "verdict": verdict,
        "coverage_failures": failures,
        "references": REFERENCES,
        "cases": merged,
        "claim": ("Direct quad-corner regression on 326 P1 cases, two seeds. "
                  "No occupancy, type, reader or real-image accuracy is claimed."),
        "reproduction": {
            "inputs": [f"runs/exp001-corner-probe-s{index+1}/result.json"
                       for index in range(len(seeds))],
            "script": "scripts/exp001_aggregate.py",
            "weights": [data["model"]["weights_path"] for data in seeds],
            "note": ("Weights and pixels are retained under runs/ and are not committed; "
                     "the per-case corners and errors in this receipt make the arithmetic "
                     "recomputable from committed bytes. The predictions themselves are "
                     "stored, not independently regenerable without those weights."),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/exp001-corner-probe.json")
    args = parser.parse_args()
    receipt = combine([_load(path) for path in args.input])
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"],
        "seeds": [seed["metrics"] for seed in receipt["seeds"]],
        "aggregate": receipt["aggregate"],
        "verdict": receipt["verdict"],
        "coverage_failures": [failure["sample_id"]
                              for failure in receipt["coverage_failures"]],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
