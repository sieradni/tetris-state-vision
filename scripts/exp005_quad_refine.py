"""EXP-005: render-and-compare geometry refinement from a perturbed quad.

Candidate B's two learned mechanisms missed the `0.25`-cell registration bar (`3.032` and `2.333`
pooled mean cells), and EXP-003 then showed that the exact renderer's residual identifies a
discrete state on held-out clients when the geometry is given.  This harness asks the one question
that connects them: with the state given, can that same residual find the board?  It starts from
the declared 2.5-cell corner perturbation and measures the corner error the search leaves, in each
case's effective cells, on the same 32-case draw EXP-003 scored.

Nothing is trained, no renderer enters the loop after the one template render, and no threshold
touches the objective.  The pre-registered reading is in the EXP-005 card.

Usage (inside run_bounded.py):
    python scripts/exp005_quad_refine.py --receipt runs/exp005-r1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_model import require_bounded_job  # noqa: E402
from exp001_corner_probe import CAPTURE_SIDE, P1_GROUPS, P1_SEED, _p1_metadata  # noqa: E402
from exp003_oracle_recovery import (_case_client, _percentile, _population,  # noqa: E402
                                    _render_seed, draw_indices)

MECHANISM = "render-and-compare geometry refinement from a perturbed quad"
FORMAT = "exp005-quad-refine-receipt/1"
DRAW_CASES = 32
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
LATENCY_BAR_SECONDS = 2.0
RANKING_AUC_BAR = 0.90
GENERATORS = ("render_v3.py", "render_compare.py", "quad_refine.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {}
    for name in GENERATORS:
        found[name] = _file_sha256(ROOT / "src" / "tetris_vision" / name)
    found["exp005_quad_refine.py"] = _file_sha256(Path(__file__).resolve())
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts/exp003_oracle_recovery.py")
    return found


def reading_identifies(ranking_auc):
    """The primary, information-only reading: does the residual rank the truth below the start?"""
    return "geometry-identifies" if ranking_auc >= RANKING_AUC_BAR else "geometry-fails"


def reading_descent(corner_mean, corner_p95, latency):
    """The secondary, optimizer-only reading of the declared descent."""
    if latency > LATENCY_BAR_SECONDS:
        return "descent-stalls"
    if corner_mean <= PASS_MEAN and corner_p95 <= PASS_P95:
        return "descent-recovers"
    if corner_mean <= BAR_MEAN and corner_p95 <= BAR_P95:
        return "descent-partial"
    return "descent-stalls"


def verdict(summary):
    identifies = reading_identifies(summary["ranking_auc"])
    descent = reading_descent(summary["corner_mean_cells"], summary["corner_p95_cells"],
                             summary["latency_seconds"]["mean"])
    passed = identifies == "geometry-identifies" and descent == "descent-recovers"
    return {
        "mechanism": MECHANISM,
        "reading": ("quad-passes" if passed else
                    "geometry-identifies-search-stalls" if identifies == "geometry-identifies"
                    and descent != "descent-recovers" else "quad-fails"),
        "identifies": identifies,
        "descent": descent,
        "ranking_auc_bar": RANKING_AUC_BAR,
        "pass_mean_cells": PASS_MEAN,
        "pass_p95_cells": PASS_P95,
        "bar_mean_cells": BAR_MEAN,
        "bar_p95_cells": BAR_P95,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "corner_mean_cells": summary["corner_mean_cells"],
        "corner_p95_cells": summary["corner_p95_cells"],
        "ranking_auc": summary["ranking_auc"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "wall_confirmed": identifies == "geometry-fails" and descent == "descent-stalls",
        "reason": ("ranking AUC >= 0.90 and the descent reaches mean <= 0.10 / p95 <= 0.25 cell "
                   "inside the 2.0 s latency bar" if passed else
                   "see the two readings: the residual's ranking and the declared descent's "
                   "corner error are decided separately"),
    }


def _summarize(cases):
    final = [value for case in cases for value in case["final_errors_cells"]]
    start = [value for case in cases for value in case["start_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {"cases": 0, "errors": [], "latency": []})
        entry["cases"] += 1
        entry["errors"].extend(case["final_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
    for entry in per_client.values():
        entry["corner_mean_cells"] = statistics.fmean(entry["errors"])
        entry["corner_p95_cells"] = _percentile(entry["errors"], 95)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        entry["errors"] = [round(value, 10) for value in entry["errors"]]
        entry["latency"] = [round(value, 6) for value in entry["latency"]]
    return {
        "cases": len(cases),
        "corner_count": len(final),
        "corner_mean_cells": statistics.fmean(final),
        "corner_p95_cells": _percentile(final, 95),
        "corner_max_cells": max(final),
        "start_corner_mean_cells": statistics.fmean(start),
        "start_corner_p95_cells": _percentile(start, 95),
        "case_mean_cells": statistics.fmean(
            statistics.fmean(case["final_errors_cells"]) for case in cases),
        "cases_under_bar": sum(1 for case in cases
                               if statistics.fmean(case["final_errors_cells"]) <= BAR_MEAN),
        "ranking_auc": statistics.fmean(case["ranking"] for case in cases),
        "cases_ranked": sum(1 for case in cases if case["ranking"] == 1.0),
        "truth_residual_mean": statistics.fmean(case["truth_residual"] for case in cases),
        "start_residual_mean": statistics.fmean(case["start_residual"] for case in cases),
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "warps": {"mean": round(statistics.fmean(case["warps"] for case in cases), 3),
                  "max": max(case["warps"] for case in cases)},
        "accepted_moves": {"mean": round(statistics.fmean(len(case["trace"]) for case in cases), 3),
                           "max": max(len(case["trace"]) for case in cases)},
        "per_client": per_client,
    }


def _run_case(item):
    import torch
    from tetris_vision.play import simulate
    from tetris_vision.quad_refine import (corner_errors_cells, frame_from_cells, refine,
                                           start_cells, warp)
    from tetris_vision.render_compare import board_corners, canonical_board, residual
    from tetris_vision.refine import frame_from_corners
    from tetris_vision.render_v3 import render_case

    row, case, client = item["row"], item["case"], item["client"]
    if client != _case_client(case.record):
        raise RuntimeError("client reconstruction differs from the record")
    record = case.record
    lattice = case.frame.state.board.lattice
    world = simulate(record["seed"] * 3 + record["view"] + len(record["archetype"]),
                     record["archetype"], queue_length=record["queue_length"])
    if [list(line) for line in world.locked] != [list(line) for line in record["world"]["locked"]]:
        raise RuntimeError("world replay differs from the record")
    seed, offset = _render_seed(record["seed"] ^ 0x5EED, client, record["appearance"]["cell"])
    if seed is None:
        raise RuntimeError("no re-render seed reproduces the capture cell size")
    rendered = render_case(world, client, seed, queue_length=record["queue_length"])
    if rendered.state.board.lattice != lattice or rendered.image.size != case.frame.image.size:
        raise RuntimeError("template render geometry drifted from the capture")
    template = canonical_board(rendered.image, lattice)
    width, height = case.frame.image.size
    corners = torch.tensor(board_corners(lattice), dtype=torch.float32)
    base = frame_from_corners(corners / torch.tensor([float(width), float(height)]))
    effective = float(record["appearance"]["effective_cell"])

    started = time.perf_counter()
    result = refine(case.frame.image, base, template)
    latency = time.perf_counter() - started

    start_frame = frame_from_cells(start_cells(dtype=torch.float32), base)
    truth_residual = residual(warp(case.frame.image, base), template)
    start_residual = residual(warp(case.frame.image, start_frame), template)
    ranking = (1.0 if truth_residual < start_residual else
               0.5 if truth_residual == start_residual else 0.0)
    return {
        "sample_id": record["sample_id"],
        "client": row["client"],
        "split": row["split"],
        "group_index": row["group_index"],
        "view": row["view"],
        "archetype": record["archetype"],
        "cell_px": record["appearance"]["cell"],
        "effective_cell_px": effective,
        "image_size": [width, height],
        "rerender_seed_offset": offset,
        "start_errors_cells": [round(value, 10) for value in
                               corner_errors_cells(start_frame, base, effective, (width, height))],
        "final_errors_cells": [round(value, 10) for value in
                               corner_errors_cells(result["frame"], base, effective, (width, height))],
        "truth_residual": round(truth_residual, 12),
        "start_residual": round(start_residual, 12),
        "final_residual": round(result["residual"], 12),
        "ranking": ranking,
        "translation": result["translation"],
        "trace": result["trace"],
        "warps": result["warps"],
        "latency_seconds": round(latency, 6),
        "capture_warp_identity": float(warp(case.frame.image, base).sum()) > 0.0,
    }


def _run(args):
    ceiling = require_bounded_job()
    started_wall = time.time()
    started = time.monotonic()
    frozen = sources()
    population, empty, failures, skipped = _population(args.seed, args.capture_side)
    picks = draw_indices(len(population), args.cases)
    drawn = [population[index] for index in picks]
    print(f"population: {len(population)} visible non-empty, draw {len(drawn)}", flush=True)
    cases = []
    for order, item in enumerate(drawn):
        case = _run_case(item)
        cases.append(case)
        print(f"[{order + 1:02d}/{len(drawn)}] {case['sample_id']:<46} "
              f"start={statistics.fmean(case['start_errors_cells']):.3f} "
              f"final={statistics.fmean(case['final_errors_cells']):.3f} cells "
              f"lat={case['latency_seconds']:.2f}s moves={len(case['trace'])}", flush=True)
    summary = _summarize(cases)
    receipt = {
        "format": FORMAT,
        "status": "complete",
        "experiment": "EXP-005",
        "date": "2026-11-17",
        "mechanism": MECHANISM,
        "population": {
            "name": "P1 audited corner-visible, non-empty; EXP-003's draw",
            "p1_total_cases": 328,
            "visible_nonempty_cases": len(population),
            "drawn_cases": len(drawn),
            "draw_rule": "index(i) = round(i * (n - 1) / 31) over the canonical order, i = 0..31",
            "draw_indices": picks,
            "clients": sorted({case["client"] for case in cases}),
            "split_counts": {split: sum(1 for case in cases if case["split"] == split)
                             for split in ("development", "audit")},
            "coverage_failures": [failure["sample_id"] for failure in failures],
            "skipped_audit_cases": skipped,
        },
        "declaration": {
            "state": "the generator's own board (oracle state); the card measures geometry alone",
            "template": ("one render of the true state per case with EXP-003's independent "
                         "re-render seed, sampled onto the true lattice's canonical frame"),
            "objective": ("EXP-003's residual: mean absolute RGB difference over the board "
                          "interior of the candidate frame"),
            "search": {"ladder_cells": [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125],
                       "start_offsets_cells": [[2.0, 1.5], [-1.5, 2.0], [1.5, -2.0],
                                               [-2.0, -1.5]],
                       "improvement_eps": 1e-6,
                       "parameters": "four corners, u and v, in cell units of the start quad"},
            "readings": {
                "primary": ("geometry-identifies at ranking AUC >= 0.90 over the true quad "
                            "against the declared 2.5-cell perturbation (no search) "),
                "secondary": ("descent-recovers at mean <= 0.10 and p95 <= 0.25 cell, "
                              "descent-partial in (0.10, 0.25], descent-stalls above; mean "
                              "latency <= 2.0 s"),
                "pass": "both readings pass",
            },
        },
        "bounded_job": {"memory_ceiling_bytes": ceiling, "supervisor": "scripts/run_bounded.py"},
        "sources": frozen,
        "cases": cases,
        "summary": summary,
    }
    receipt["verdict"] = verdict(summary)
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    receipt["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started_wall))
    if sources() != frozen:
        raise RuntimeError("runtime source changed during the run")
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(f"verdict: {receipt['verdict']['reading']} ({receipt['verdict']['identifies']}, "
          f"{receipt['verdict']['descent']}) auc={summary['ranking_auc']:.4f} "
          f"mean={summary['corner_mean_cells']:.4f} p95={summary['corner_p95_cells']:.4f} "
          f"latency={summary['latency_seconds']['mean']:.3f}s", flush=True)
    print(f"receipt: {target}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    raise SystemExit(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
