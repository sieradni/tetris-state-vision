#!/usr/bin/env python
"""Recompute the headline numbers in docs/DIRECTION_REVIEW.md from committed bytes.

This is a read-only evidence instrument. It never trains, never forwards a model, never
fits or moves a threshold. It reads the committed per-case results and the committed
aggregate scopes, re-derives what can be re-derived, and exits non-zero if a re-derived
value disagrees with the aggregate it is supposed to support.

Run from the repository root:

    .venv/Scripts/python.exe scripts/review_numbers.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULT = "docs/evidence/conditional-pixel-interleaved-r1/result.json"
INTERVENTION = "docs/evidence/conditional-pixel-interleaved-r1/intervention.json"
SCOPE = "docs/evidence/conditional-pixel-interleaved-r1/scope.json"
M22 = "docs/evidence/m22-stencil-r1/scope.json"
M27 = "docs/evidence/m27-three-factor-r3/scope.json"
M28 = "docs/evidence/m28-pixel-query-deciding-r3/scope.json"
M48 = "docs/evidence/m48-geometry-read-r2/scope.json"
M48_DISPLACEMENT = "docs/evidence/m48-lattice-displacement/scope.json"
PIXEL_CEILING = "docs/evidence/m3-occupancy-pixel-ceiling-r1/scope.json"


def load(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else 0.0


def exactness():
    """Re-derive the development exact-board count from raw logits and targets."""
    result = load(RESULT)
    intervention = load(INTERVENTION)
    scope = load(SCOPE)
    cases = result["cases"]
    records = intervention["records"]
    if len(cases) != 41 or len(records) != 41:
        raise AssertionError("expected 41 per-case records")

    rows = []
    for index, (case, record) in enumerate(zip(cases, records)):
        target = record["target"]
        prediction = record["original_prediction"]
        occupied = target["occupied"]
        known = target["known"]
        logits = prediction["occupancy_logits"]
        tp = fp = fn = tn = 0
        exact = True
        for row in range(len(occupied)):
            for column in range(len(occupied[row])):
                if not known[row][column]:
                    continue
                truth = bool(occupied[row][column])
                called = logits[row][column] > 0.0
                if truth and called:
                    tp += 1
                elif called:
                    fp += 1
                elif truth:
                    fn += 1
                else:
                    tn += 1
                if truth != called:
                    exact = False
        locked = case["diagnostics"]["locked"]
        if exact != bool(locked["exact_board"]):
            raise AssertionError(f"case {index}: raw-grid exactness disagrees with committed flag")
        if (tp, fp, fn, tn) != (locked["true_positive"], locked["false_positive"],
                                locked["false_negative"], locked["true_negative"]):
            raise AssertionError(f"case {index}: raw-grid counts disagree with committed counts")
        rows.append({
            "split": case["split"],
            "sample_id": case["sample_id"],
            "nonempty": locked["positive_cells"] > 0,
            "exact": exact,
            "positive_cells": locked["positive_cells"],
        })

    summary = {}
    for split in ("training", "development"):
        selected = [row for row in rows if row["split"] == split]
        nonempty = [row for row in selected if row["nonempty"]]
        summary[split] = {
            "images": len(selected),
            "exact": sum(row["exact"] for row in selected),
            "nonempty": len(nonempty),
            "nonempty_exact": sum(row["exact"] for row in nonempty),
        }

    totals = scope["totals"]
    expected = {}
    for split in ("training", "development"):
        locked = totals[split]["locked_populations"]
        expected[split] = {
            "images": sum(locked[name]["images"] for name in ("empty", "nonempty", "partial")),
            "exact": sum(locked[name]["exact_boards"] for name in ("empty", "nonempty", "partial")),
            "nonempty": locked["nonempty"]["images"],
            "nonempty_exact": locked["nonempty"]["exact_boards"],
        }
    if summary != expected:
        raise AssertionError(f"re-derived exactness {summary} != committed totals {expected}")
    if summary["development"] != {"images": 9, "exact": 2, "nonempty": 7, "nonempty_exact": 0}:
        raise AssertionError("development exactness changed")
    return summary


def read_metrics():
    """Re-derive F1 at the fixed 0.0 crossing from the committed contingency tables."""
    geometry = load(M48)["measured"]
    target = geometry["target_lattice"]
    predicted = geometry["predicted_lattice"]
    values = {}
    for name, row in (("target", target), ("predicted", predicted)):
        counts = row["counts_at_zero"]
        recomputed = f1(counts["true_positive"], counts["false_positive"], counts["false_negative"])
        if not math.isclose(recomputed, row["f1_at_zero"], rel_tol=0.0, abs_tol=1e-9):
            raise AssertionError(f"{name} F1 does not re-derive from its counts")
        values[name] = {
            "tp": counts["true_positive"],
            "fp": counts["false_positive"],
            "fn": counts["false_negative"],
            "f1": recomputed,
            "auc": row["auc"],
            "cells": row["cells"],
        }
    return values


def m22_claim():
    scope = load(M22)
    population = scope["population"]
    arm = scope["arms"]["stencil"]
    return {
        "f1": arm["f1_at_zero"],
        "auc": arm["auc"],
        "population": population,
        "has_counts": "counts_at_zero" in arm,
    }


def aucs():
    return {
        "m27 pixel_matched": load(M27)["reads"]["pixel_matched"]["auc"],
        "m28-r3 pixel": load(M28)["reads"]["pixel"]["auc"],
        "m48 target lattice": load(M48)["measured"]["target_lattice"]["auc"],
    }


def displacement():
    scope = load(M48_DISPLACEMENT)
    return scope["displacement_cells"], scope["population"]


def main() -> int:
    failures = []
    print("review-number recomputation (read-only, committed artifacts)")
    print("repository:", ROOT)
    print()

    print("[1] the development exact-board rate")
    print("artifact A:", RESULT)
    print("  sha256:", sha256(RESULT))
    print("artifact B:", INTERVENTION)
    print("  sha256:", sha256(INTERVENTION))
    print("artifact C:", SCOPE)
    print("  sha256:", sha256(SCOPE))
    summary = exactness()
    for split in ("training", "development"):
        row = summary[split]
        print(f"recomputed {split}: {row['exact']}/{row['images']} exact; "
              f"{row['nonempty_exact']}/{row['nonempty']} non-empty exact")
    print("committed totals agree: training 28/32, development 2/9, non-empty 0/7")
    print("status: RECOMPUTED")
    print()

    print("[2] the 0.480776 claim and the same-cell predicted-lattice read")
    print("artifact:", M22)
    print("  sha256:", sha256(M22))
    m22 = m22_claim()
    print(f"stored M22 stencil: F1@0 {m22['f1']:.6f}, AUC {m22['auc']:.6f}")
    print(f"M22 population: split={m22['population']['split']}, images={m22['population']['images']}, "
          f"boards={m22['population']['boards']}, known_cells={m22['population']['known_cells']}")
    print("M22 per-cell counts or prediction grids committed:", m22["has_counts"])
    print("M22 lattice: the M22 predeclaration reads the fixed lattice, never the decoded one")
    print("status: STORED AGGREGATE, NOT RECOMPUTABLE")
    print("reason: the committed M22 scope stores the arm's F1/AUC but not its per-cell counts or")
    print("        prediction grids; it is the 5,600-cell training population, not the 2,986 matched cells.")
    m27_model = load(M27)["reads"]["model_matched_as_is"]
    counts = m27_model["counts_at_zero"]
    model_f1 = f1(counts["true_positive"], counts["false_positive"], counts["false_negative"])
    if not math.isclose(model_f1, m27_model["f1_at_zero"], rel_tol=0.0, abs_tol=1e-9):
        failures.append("M27 model_matched_as_is F1 does not re-derive from its counts")
    print(f"M27 learned head at its own lattice, same {m27_model['cells']} cells: "
          f"TP/FP/FN {counts['true_positive']}/{counts['false_positive']}/{counts['false_negative']} -> "
          f"F1@0 {model_f1:.12f}; AUC stored {m27_model['auc']:.12f}")
    values = read_metrics()
    for name in ("target", "predicted"):
        row = values[name]
        print(f"M48 {name} lattice: TP/FP/FN {row['tp']}/{row['fp']}/{row['fn']} -> "
              f"F1@0 {row['f1']:.12f}; AUC stored {row['auc']:.12f}; cells {row['cells']}")
    print("status: F1 RECOMPUTED from committed counts; AUC stored, see [3]")
    print()

    print("[3] the 0.999195 AUC at the true lattice")
    print("artifacts:")
    for rel in (M27, M48, M28):
        print(" ", rel)
        print("   sha256:", sha256(rel))
    table = aucs()
    for name, value in table.items():
        print(f"stored {name}: {value:.12f}")
    if max(table.values()) - min(table.values()) > 1e-12:
        failures.append("AUC is not consistent across the committed scopes")
        print("status: INCONSISTENT")
    else:
        print("status: STORED, NOT RECOMPUTABLE")
    print("reason: no committed file contains the per-cell scores and reference labels of the")
    print("        2,986-cell read. ", PIXEL_CEILING, "stores 28x200 pixel_logits but no")
    print("        reference labels; ", RESULT, "has labels for a different model and")
    print("        population. The committed scopes therefore support the aggregate, not its re-derivation.")
    print()

    print("[4] the predicted-lattice displacement")
    print("artifact:", M48_DISPLACEMENT)
    print("  sha256:", sha256(M48_DISPLACEMENT))
    cells, population = displacement()
    print(f"stored mean_magnitude: {cells['mean_magnitude']:.6f} cells over {population['boards']} boards")
    print("per-board displacements in the committed scope: no (aggregate fields only)")
    print("status: STORED, NOT RECOMPUTABLE")
    print("reason: the per-board rows behind the mean are not committed; only the aggregate")
    print("        fields and the instrument's source digest are. The predicted-lattice F1")
    print("        collapse in [2] is the independently recomputable geometry evidence.")
    print()

    if failures:
        for failure in failures:
            print("FAIL:", failure)
        return 1
    print("all re-derived values match the committed aggregates; stored-only figures are labelled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
