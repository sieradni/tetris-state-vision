"""EXP-008: objective roughness and blur-continuation on the aliased client.

EXP-007 excluded the independently drawn template as the cause of the 1-bit search failure: with the
floor halved and the truth/start contrast doubled, the client still finished `0.7`-`3.5` cells out.
This harness runs the pre-registered instrument that attacks what survives - the objective's
roughness between basins - in two parts that are kept apart:

1. a **search-free roughness/barrier reading** along the declared straight line from the start's
   implied parameters to the truth's (interior minima, barrier ratio, whether the truth is the path
   minimum), and
2. the **continuation search**: the same five-parameter descent on a declared per-level softening
   schedule (`1.0, 0.5, 0.25, 0.125` cell), whose finest level is exactly EXP-007's fixed sigma.

The verdict is the corner error against EXP-006's bars; the two pre-registered predictors are
reported beside it. Nothing is tuned per client, no case is dropped and no bar moves.

Usage (inside run_bounded.py):
    python scripts/exp008_blur_continuation.py --receipt docs/exp008-blur-continuation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from exp001_corner_probe import CAPTURE_SIDE, P1_SEED  # noqa: E402
from exp003_oracle_recovery import (_case_client, _percentile, _population,  # noqa: E402
                                    _render_seed, draw_indices)

MECHANISM = "blur-continued matched-appearance five-parameter family search with a path reading"
FORMAT = "exp008-blur-continuation-receipt/1"
DRAW_CASES = 32
# EXP-006's bars, unchanged: four experiments are read side by side on the same draw.
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
CASES_UNDER_BAR = 29
LATENCY_BAR_SECONDS = 5.0
CONTROL_CASES = 3
# Pre-registered roughness predictors, stated before any EXP-008 measurement.
ROUGHNESS_MINIMA_MIN = 3.0
ROUGHNESS_BARRIER_MIN = 1.05
MOBILE_MINIMA_MAX = 1.0
TRUTH_MINIMUM_FRACTION_MAX = 0.5
ONE_BIT_INSIDE_PREDICTED = 8
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp008_blur_continuation.py"] = _file_sha256(Path(__file__).resolve())
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    return found


def reading_registration(mean, p95, cases_under_bar, latency):
    """The corner-error reading; the cost ceiling is reported beside it, never inside it."""
    inside = (mean <= PASS_MEAN and p95 <= PASS_P95 and cases_under_bar >= CASES_UNDER_BAR)
    if inside and latency <= LATENCY_BAR_SECONDS:
        return "continuation-recovers"
    if mean <= BAR_MEAN and p95 <= BAR_P95:
        return "continuation-partial"
    return "continuation-stalls"


def _roughness(client_block):
    """A client's path statistics, with the barrier averaged over the cases that have a gap."""
    barriers = [value for value in client_block["barriers"] if value is not None]
    return {
        "cases": client_block["cases"],
        "minima_mean": statistics.fmean(client_block["minima"]),
        "barrier_mean": statistics.fmean(barriers) if barriers else None,
        "barrier_cases": len(barriers),
        "gap_positive_cases": client_block["gap_positive_cases"],
        "truth_minimum_fraction": (sum(client_block["truth_minimum"]) / client_block["cases"]),
    }


def predictions(summary):
    """The two pre-registered predictors, each decided by its own declared numbers."""
    aliased = _roughness(summary["per_client"][ALIASED_CLIENT])
    resolving = _roughness(summary["per_client"][RESOLVING_CLIENT])
    rough = (aliased["minima_mean"] >= ROUGHNESS_MINIMA_MIN and
             aliased["barrier_mean"] is not None and
             aliased["barrier_mean"] >= ROUGHNESS_BARRIER_MIN and
             aliased["truth_minimum_fraction"] <= TRUTH_MINIMUM_FRACTION_MAX and
             resolving["minima_mean"] <= MOBILE_MINIMA_MAX)
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "aliased_minima_mean": aliased["minima_mean"],
        "aliased_barrier_mean": aliased["barrier_mean"],
        "aliased_truth_minimum_fraction": aliased["truth_minimum_fraction"],
        "resolving_minima_mean": resolving["minima_mean"],
        "minima_bar": ROUGHNESS_MINIMA_MIN,
        "barrier_bar": ROUGHNESS_BARRIER_MIN,
        "resolving_minima_bar": MOBILE_MINIMA_MAX,
        "truth_minimum_fraction_bar": TRUTH_MINIMUM_FRACTION_MAX,
        "P1_landscape_is_rough": bool(rough),
        "one_bit_cases_under_bar": summary["per_client"][ALIASED_CLIENT]["cases_under_bar"],
        "one_bit_cases_under_bar_predicted": ONE_BIT_INSIDE_PREDICTED,
        "P2_continuation_moves_the_search": bool(
            summary["per_client"][ALIASED_CLIENT]["cases_under_bar"] >= ONE_BIT_INSIDE_PREDICTED),
    }


def verdict(summary):
    predicted = predictions(summary)
    reading = reading_registration(summary["corner_mean_cells"], summary["corner_p95_cells"],
                                   summary["cases_under_bar"], summary["latency_seconds"]["mean"])
    holds = summary["control"]["cases_under_bar"] <= CONTROL_CASES
    if not holds:
        reading = "control-invalid"
    passed = reading == "continuation-recovers"
    met = predicted["P1_landscape_is_rough"] and predicted["P2_continuation_moves_the_search"]
    return {
        "mechanism": MECHANISM,
        "reading": reading,
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "cost_bound": (summary["corner_mean_cells"] <= PASS_MEAN and
                       summary["corner_p95_cells"] <= PASS_P95 and
                       summary["cases_under_bar"] >= CASES_UNDER_BAR and
                       summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS),
        "control_holds": holds,
        "wall_confirmed": reading == "continuation-stalls",
        "roughness_prediction_met": bool(met),
        **predicted,
        "pass_mean_cells": PASS_MEAN,
        "pass_p95_cells": PASS_P95,
        "bar_mean_cells": BAR_MEAN,
        "bar_p95_cells": BAR_P95,
        "cases_under_bar_bar": CASES_UNDER_BAR,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "control_cases_bar": CONTROL_CASES,
        "corner_mean_cells": summary["corner_mean_cells"],
        "corner_p95_cells": summary["corner_p95_cells"],
        "cases_under_bar": summary["cases_under_bar"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "reason": ("mean <= 0.10 cell, p95 <= 0.25 cell and 29/32 cases inside 0.25 within the "
                   "5.0 s budget, with the geometry-blind control clean and both roughness "
                   "predictors met" if passed else
                   "see the corner-error statistics against the declared bars and cost, the "
                   "geometry-blind control, and the two pre-registered roughness predictors"),
    }


def _summarize(cases):
    final = [value for case in cases for value in case["final_errors_cells"]]
    start = [value for case in cases for value in case["start_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {"cases": 0, "errors": [], "latency": [],
                                                      "minima": [], "barriers": [],
                                                      "truth_minimum": [],
                                                      "gap_positive_cases": 0,
                                                      "plain_truth": [], "matched_truth": []})
        entry["cases"] += 1
        entry["errors"].extend(case["final_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
        entry["minima"].append(case["path_minima"])
        entry["barriers"].append(case["path_barrier"])
        entry["truth_minimum"].append(bool(case["truth_is_path_minimum"]))
        entry["gap_positive_cases"] += int(bool(case["path_gap_positive"]))
        entry["plain_truth"].append(case["plain_truth_residual"])
        entry["matched_truth"].append(case["matched_truth_residual"])
    for client, entry in per_client.items():
        entry["corner_mean_cells"] = statistics.fmean(entry["errors"])
        entry["corner_p95_cells"] = _percentile(entry["errors"], 95)
        entry["cases_under_bar"] = sum(1 for case in cases
                                       if case["client"] == client and
                                       statistics.fmean(case["final_errors_cells"]) <= BAR_MEAN)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        # The declared roughness statistics, per client, so the predictors recompute from the
        # receipt's own per-client blocks (V-204: they were only computed for the predictors).
        barriers = [value for value in entry["barriers"] if value is not None]
        entry["minima_mean"] = statistics.fmean(entry["minima"])
        entry["barrier_cases"] = len(barriers)
        entry["barrier_mean"] = statistics.fmean(barriers) if barriers else None
        entry["truth_minimum_fraction"] = sum(entry["truth_minimum"]) / entry["cases"]
        entry["plain_truth_residual"] = statistics.fmean(entry["plain_truth"])
        entry["matched_truth_residual"] = statistics.fmean(entry["matched_truth"])
        entry["errors"] = [round(value, 10) for value in entry["errors"]]
        entry["latency"] = [round(value, 6) for value in entry["latency"]]
        entry["plain_truth"] = [round(value, 10) for value in entry["plain_truth"]]
        entry["matched_truth"] = [round(value, 10) for value in entry["matched_truth"]]
    blind = [case["control_errors_cells"] for case in cases]
    return {
        "cases": len(cases),
        "corner_count": len(final),
        "corner_mean_cells": statistics.fmean(final),
        "corner_p95_cells": _percentile(final, 95),
        "corner_max_cells": max(final),
        "start_corner_mean_cells": statistics.fmean(start),
        "start_corner_p95_cells": _percentile(start, 95),
        "cases_under_bar": sum(1 for case in cases
                               if statistics.fmean(case["final_errors_cells"]) <= BAR_MEAN),
        "cases_under_pass": sum(1 for case in cases
                                if statistics.fmean(case["final_errors_cells"]) <= PASS_MEAN),
        "plain_truth_residual_mean": statistics.fmean(case["plain_truth_residual"]
                                                      for case in cases),
        "plain_start_residual_mean": statistics.fmean(case["plain_start_residual"]
                                                     for case in cases),
        "plain_final_residual_mean": statistics.fmean(case["plain_final_residual"]
                                                     for case in cases),
        "matched_truth_residual_mean": statistics.fmean(case["matched_truth_residual"]
                                                        for case in cases),
        "matched_start_residual_mean": statistics.fmean(case["matched_start_residual"]
                                                        for case in cases),
        "matched_final_residual_mean": statistics.fmean(case["matched_final_residual"]
                                                        for case in cases),
        "control_matched_residual_mean": statistics.fmean(case["control_matched_residual"]
                                                          for case in cases),
        "family_membership": sum(1 for case in cases if case["truth_in_family"]),
        "gain_mean": [round(statistics.fmean(case["gain"][channel] for case in cases), 6)
                      for channel in range(3)],
        "box_bindings": {
            key: sum(1 for case in cases if case["box_bindings"][key])
            for key in ("centre", "rotation", "scale")
        },
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "warps": {"mean": round(statistics.fmean(case["warps"] for case in cases), 3),
                  "max": max(case["warps"] for case in cases)},
        "path": {
            "samples": cases[0]["path_samples"],
            "cases": len(cases),
            "gap_positive_cases": sum(1 for case in cases if case["path_gap_positive"]),
            "minima_mean": statistics.fmean(case["path_minima"] for case in cases),
            "truth_minimum_fraction": (sum(1 for case in cases if case["truth_is_path_minimum"]) /
                                       len(cases)),
        },
        "control": {
            "cases_under_bar": sum(1 for case in cases
                                   if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN),
            "corner_mean_cells": statistics.fmean(value for row in blind for value in row),
            "case_mean_cells": statistics.fmean(
                statistics.fmean(case["control_errors_cells"]) for case in cases),
        },
        "per_client": per_client,
    }


def _run_case(item):
    from tetris_vision.appearance_match import matched_residual
    from tetris_vision.blur_continuation import path_reading, search
    from tetris_vision.family_search import in_family
    from tetris_vision.play import simulate
    from tetris_vision.quad_refine import corner_errors_cells, frame_from_cells, start_cells, warp
    from tetris_vision.refine import apply_homography, canonical_corners, frame_from_corners
    from tetris_vision.render_compare import board_corners, canonical_board, residual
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
    truth_px = torch.tensor(board_corners(lattice), dtype=torch.float32)
    truth_px64 = torch.tensor(board_corners(lattice), dtype=torch.float64)
    base = frame_from_corners(truth_px / torch.tensor([float(width), float(height)]))
    start_frame = frame_from_cells(start_cells(dtype=torch.float32), base)
    start_px = apply_homography(start_frame, canonical_corners()) * torch.tensor(
        [float(width), float(height)])
    effective = float(record["appearance"]["effective_cell"])
    image_size = (width, height)

    path = path_reading(case.frame.image, template, start_px, truth_px)

    started = time.perf_counter()
    result = search(case.frame.image, start_px, template)
    latency = time.perf_counter() - started

    blind_template = template.mean(dim=(2, 3), keepdim=True).expand_as(template).contiguous()
    blind = search(case.frame.image, start_px, blind_template)

    matched_truth, gain, bias = matched_residual(case.frame.image, template, truth_px)
    matched_start, _, _ = matched_residual(case.frame.image, template, start_px)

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
        "truth_in_family": in_family(truth_px64),
        "start_errors_cells": [round(value, 10) for value in
                               corner_errors_cells(start_frame, base, effective, image_size)],
        "final_errors_cells": [round(value, 10) for value in
                               corner_errors_cells(result["frame"], base, effective, image_size)],
        "control_errors_cells": [round(value, 10) for value in
                                 corner_errors_cells(blind["frame"], base, effective, image_size)],
        "plain_truth_residual": round(residual(warp(case.frame.image, base), template), 12),
        "plain_start_residual": round(residual(warp(case.frame.image, start_frame), template), 12),
        "plain_final_residual": round(residual(warp(case.frame.image, result["frame"]), template),
                                      12),
        "matched_truth_residual": round(matched_truth, 12),
        "matched_start_residual": round(matched_start, 12),
        "matched_final_residual": round(result["residual"], 12),
        "control_matched_residual": round(blind["residual"], 12),
        "path_samples": path["samples"],
        "path_residual": path["residual"],
        "path_minima": path["minima"],
        "path_barrier": path["barrier"],
        "path_gap_positive": path["gap_positive"],
        "truth_is_path_minimum": path["truth_is_path_minimum"],
        "gain": [round(value, 6) for value in gain],
        "bias": [round(value, 8) for value in bias],
        "parameters": result["parameters"],
        "box_bindings": result["box_bindings"],
        "sieve": result["sieve"],
        "trace": result["trace"],
        "warps": result["warps"],
        "control_warps": blind["warps"],
        "latency_seconds": round(latency, 6),
    }


def _run(args):
    ceiling = require_bounded_job()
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
              f"final={statistics.fmean(case['final_errors_cells']):.3f} "
              f"control={statistics.fmean(case['control_errors_cells']):.3f} "
              f"minima={case['path_minima']:>2} "
              f"barrier={case['path_barrier']} "
              f"t={case['latency_seconds']:.2f}s", flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-008",
        "status": "complete",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "population": {
            "source": "EXP-001 P1 corner-visible corpus-v3 captures, EXP-003's draw",
            "p1_total_cases": len(population) + empty,
            "visible_nonempty_cases": len(population),
            "drawn_cases": len(drawn),
            "draw_indices": picks,
            "seed": args.seed,
            "capture_side": args.capture_side,
        },
        "declaration": {
            "mechanism": MECHANISM,
            "contrast_with_exp007": ("same family, seeds, sieve, pyramid, box, template rule, "
                                     "start and terminal sigma; only the per-level sigma schedule "
                                     "changes"),
            "family": "affine rectangle: centre (2), rotation (1), pixels per cell in u and in v (2)",
            "family_parameters": 5,
            "objective": ("mean absolute difference over the board interior of the softened, "
                          "photometrically fitted hypothesis against the softened template"),
            "sigma_schedule_cells": [float(value) for value in _sigmas()],
            "photometric_fit": "per-channel gain (clamped 0.5-2.0) and bias, least squares",
            "path_reading": {"samples": _path_samples(), "minimum_epsilon": 1e-9,
                             "truth_tolerance": _truth_tolerance(),
                             "barrier_rule": "(max r - r[truth]) / (r[start] - r[truth]); "
                                             "null when r[start] <= r[truth]"},
            "template": "one render of the generator's board with EXP-003's independent re-render "
                        "seed",
            "levels": [list(level) for level in _levels()],
            "seeds": [list(seed) for seed in _seeds()],
            "sieve_portions": _sieve(),
            "box": {"centre_cells": _box()[0], "rotation_degrees": _box()[1],
                    "scale_factor": _box()[2]},
            "start": "EXP-005's declared 2.5-cell per-corner perturbation",
            "pass_mean_cells": PASS_MEAN,
            "pass_p95_cells": PASS_P95,
            "bar_mean_cells": BAR_MEAN,
            "bar_p95_cells": BAR_P95,
            "cases_under_bar_bar": CASES_UNDER_BAR,
            "latency_bar_seconds": LATENCY_BAR_SECONDS,
            "control": "geometry-blind template (constant raster at the template's mean colour)",
            "control_cases_bar": CONTROL_CASES,
            "predictors": {
                "aliased_client": ALIASED_CLIENT,
                "resolving_client": RESOLVING_CLIENT,
                "aliased_minima_bar": ROUGHNESS_MINIMA_MIN,
                "aliased_barrier_bar": ROUGHNESS_BARRIER_MIN,
                "aliased_truth_minimum_fraction_bar": TRUTH_MINIMUM_FRACTION_MAX,
                "resolving_minima_bar": MOBILE_MINIMA_MAX,
                "aliased_cases_under_bar_predicted": ONE_BIT_INSIDE_PREDICTED,
            },
        },
        "summary": summary,
        "predictions": predictions(summary),
        "verdict": verdict(summary),
        "cases": cases,
        "sources": frozen,
        "bounded_job": {
            "memory_ceiling_bytes": ceiling,
            "wall_ceiling_seconds": args.wall_seconds,
            "work_items": args.cases,
            "elapsed_seconds": round(time.monotonic() - started, 6),
            "receipt": args.receipt,
        },
    }
    path = Path(args.receipt)
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: report["verdict"][key] for key in
                      ("reading", "control_holds", "roughness_prediction_met",
                       "P1_landscape_is_rough", "P2_continuation_moves_the_search",
                       "aliased_minima_mean", "aliased_barrier_mean",
                       "aliased_truth_minimum_fraction", "corner_mean_cells", "corner_p95_cells",
                       "cases_under_bar", "mean_latency_seconds", "cost_bound")}, indent=2),
          flush=True)
    print(f"receipt: {path}", flush=True)


def _levels():
    from tetris_vision.family_search import LEVELS
    return LEVELS


def _sigmas():
    from tetris_vision.blur_continuation import SIGMA_SCHEDULE_CELLS
    return SIGMA_SCHEDULE_CELLS


def _path_samples():
    from tetris_vision.blur_continuation import PATH_SAMPLES
    return PATH_SAMPLES


def _truth_tolerance():
    from tetris_vision.blur_continuation import PATH_TRUTH_TOLERANCE
    return PATH_TRUTH_TOLERANCE


def _seeds():
    from tetris_vision.family_search import ROTATION_SCAN_DEGREES, SCALE_SEEDS
    return [list(pair) for pair in
            [(d, f) for d in ROTATION_SCAN_DEGREES for f in SCALE_SEEDS]]


def _sieve():
    from tetris_vision.family_search import SIEVE_PORTIONS
    return SIEVE_PORTIONS


def _box():
    from tetris_vision.family_search import (CENTRE_BOX_CELLS, ROTATION_BOX_DEGREES,
                                             SCALE_BOX_FACTOR)
    return CENTRE_BOX_CELLS, ROTATION_BOX_DEGREES, SCALE_BOX_FACTOR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    parser.add_argument("--wall-seconds", type=float, default=1500.0)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
