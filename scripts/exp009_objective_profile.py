"""EXP-009: is the terminal objective's minimum displaced from the truth?

EXP-008's receipt says every case of the shared draw ends at a worse objective value than the
truth's, and that the aliased client's answers are a consistent displacement. This harness measures
which of two explanations holds, with the card's instrument committed before the run:

1. EXP-008's continuation search unchanged, so the answers and corner errors come from the same
   instrument that produced the pattern;
2. a declared sub-cell **translation** profile of the terminal objective around the truth, and one
   around the found answer, both refined by ternary search.

The verdict is the corner error against EXP-006's bars; the two pre-registered predictors decide an
`explanation` that is reported beside it and never folded into it.

Usage (inside run_bounded.py):
    python scripts/exp009_objective_profile.py --receipt docs/exp009-objective-profile.json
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

import torch  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from exp001_corner_probe import CAPTURE_SIDE, P1_SEED  # noqa: E402
from exp003_oracle_recovery import (_case_client, _percentile, _population,  # noqa: E402
                                    _render_seed, draw_indices)

MECHANISM = "terminal-objective sub-cell profile around truth and around the found answer"
FORMAT = "exp009-objective-profile-receipt/1"
DRAW_CASES = 32
# EXP-006's bars, unchanged: five experiments are read side by side on the same draw.
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
CASES_UNDER_BAR = 29
LATENCY_BAR_SECONDS = 5.0
CONTROL_CASES = 3
# Pre-registered profile predictors, stated before any EXP-009 measurement.
DISPLACEMENT_MIN_CELLS = 0.5
DIRECTION_COSINE_MIN = 0.5
MAGNITUDE_RATIO_BOUNDS = (0.5, 2.0)
DISPLACED_CASES_PREDICTED = 8
ANSWER_DIP_FRACTION_MAX = 0.05
LOCAL_MINIMUM_CASES_PREDICTED = 10
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "objective_profile.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp009_objective_profile.py"] = _file_sha256(Path(__file__).resolve())
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    return found


def reading_registration(mean, p95, cases_under_bar, latency):
    """The corner-error reading; cost is reported beside it, never inside it."""
    inside = (mean <= PASS_MEAN and p95 <= PASS_P95 and cases_under_bar >= CASES_UNDER_BAR)
    if inside and latency <= LATENCY_BAR_SECONDS:
        return "objective-profile-recovers"
    if mean <= BAR_MEAN and p95 <= BAR_P95:
        return "objective-profile-partial"
    return "objective-profile-stalls"


def _displaced(case):
    """P1's per-case condition, from the case's own two profiles and answer offset."""
    offset = case["answer_offset_cells"]
    minimiser = case["truth_profile"]["minimiser_cells"]
    magnitude = math.hypot(*minimiser)
    answer_magnitude = math.hypot(*offset)
    ratio = (answer_magnitude / magnitude) if magnitude > 1e-9 else None
    return {
        "magnitude": magnitude,
        "answer_magnitude": answer_magnitude,
        "cosine": case["offset_cosine"],
        "ratio": ratio,
        "condition": bool(magnitude >= DISPLACEMENT_MIN_CELLS and
                          case["offset_cosine"] >= DIRECTION_COSINE_MIN and
                          ratio is not None and
                          MAGNITUDE_RATIO_BOUNDS[0] <= ratio <= MAGNITUDE_RATIO_BOUNDS[1]),
    }


def predictions(summary):
    """The two pre-registered predictors, each decided by its own declared numbers."""
    missing = [client for client in (ALIASED_CLIENT, RESOLVING_CLIENT)
               if client not in summary["per_client"]]
    if missing:
        raise ValueError(f"the summary does not contain the declared client(s) {missing}; the "
                         "predictors are defined on the shared draw, not on a subset")
    aliased = summary["per_client"][ALIASED_CLIENT]
    displaced = aliased["P1_cases"]
    local = aliased["P2_cases"]
    p1 = displaced >= DISPLACED_CASES_PREDICTED
    p2 = local >= LOCAL_MINIMUM_CASES_PREDICTED
    explanation = ("objective-displaced" if p1 else
                   "descent-lost" if p2 else "explanation-inconclusive")
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "displacement_bar_cells": DISPLACEMENT_MIN_CELLS,
        "direction_cosine_bar": DIRECTION_COSINE_MIN,
        "magnitude_ratio_bounds": list(MAGNITUDE_RATIO_BOUNDS),
        "displaced_cases": displaced,
        "displaced_cases_predicted": DISPLACED_CASES_PREDICTED,
        "P1_objective_minimum_is_displaced": bool(p1),
        "answer_dip_fraction_bar": ANSWER_DIP_FRACTION_MAX,
        "local_minimum_cases": local,
        "local_minimum_cases_predicted": LOCAL_MINIMUM_CASES_PREDICTED,
        "P2_answers_are_local_minima": bool(p2),
        "explanation": explanation,
        "explanations_reported_as": ["objective-displaced", "descent-lost",
                                     "explanation-inconclusive"],
    }


def verdict(summary):
    predicted = predictions(summary)
    reading = reading_registration(summary["corner_mean_cells"], summary["corner_p95_cells"],
                                   summary["cases_under_bar"], summary["latency_seconds"]["mean"])
    holds = summary["control"]["cases_under_bar"] <= CONTROL_CASES
    if not holds:
        reading = "control-invalid"
    passed = reading == "objective-profile-recovers"
    met = predicted["P1_objective_minimum_is_displaced"] and \
        predicted["P2_answers_are_local_minima"]
    return {
        "mechanism": MECHANISM,
        "reading": reading,
        "explanation": predicted["explanation"],
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "cost_bound": (summary["corner_mean_cells"] <= PASS_MEAN and
                       summary["corner_p95_cells"] <= PASS_P95 and
                       summary["cases_under_bar"] >= CASES_UNDER_BAR and
                       summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS),
        "control_holds": holds,
        "wall_confirmed": reading == "objective-profile-stalls",
        "profile_prediction_met": bool(met),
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
                   "5.0 s budget, with the geometry-blind control clean" if passed else
                   "see the corner-error statistics against the declared bars and cost, the "
                   "geometry-blind control, and the two pre-registered profile predictors"),
    }


def _mean_defined(cases, key):
    """The mean over the cases where the reading is defined, `None` when none are."""
    values = [case[key] for case in cases if case[key] is not None]
    return statistics.fmean(values) if values else None


def _summarize(cases):
    final = [value for case in cases for value in case["final_errors_cells"]]
    start = [value for case in cases for value in case["start_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {
            "cases": 0, "errors": [], "latency": [], "truth_dip_fraction": [],
            "answer_dip_fraction": [], "cosine": [], "profile_magnitude": [],
            "answer_magnitude": [], "edge": 0, "P1_cases": 0, "P2_cases": 0,
            "plain_truth": [], "matched_truth": []})
        entry["cases"] += 1
        entry["errors"].extend(case["final_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
        entry["truth_dip_fraction"].append(case["truth_dip_fraction"])
        entry["answer_dip_fraction"].append(case["answer_dip_fraction"])
        entry["cosine"].append(case["offset_cosine"])
        displaced = _displaced(case)
        entry["profile_magnitude"].append(displaced["magnitude"])
        entry["answer_magnitude"].append(displaced["answer_magnitude"])
        entry["edge"] += int(bool(case["truth_profile"]["edge"]))
        entry["P1_cases"] += int(displaced["condition"])
        # An undefined dip is published as null and never satisfies P2: the predictor claims no
        # cheap improvement exists, and a case whose own gap is unsettled cannot show that.
        fraction = case["answer_dip_fraction"]
        entry["P2_cases"] += int(fraction is not None and fraction < ANSWER_DIP_FRACTION_MAX)
        entry["plain_truth"].append(case["plain_truth_residual"])
        entry["matched_truth"].append(case["matched_truth_residual"])
    for client, entry in per_client.items():
        entry["corner_mean_cells"] = statistics.fmean(entry["errors"])
        entry["corner_p95_cells"] = _percentile(entry["errors"], 95)
        entry["cases_under_bar"] = sum(1 for case in cases
                                       if case["client"] == client and
                                       statistics.fmean(case["final_errors_cells"]) <= BAR_MEAN)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        truth_fractions = [value for value in entry["truth_dip_fraction"] if value is not None]
        answer_fractions = [value for value in entry["answer_dip_fraction"] if value is not None]
        entry["dip_fraction_undefined_cases"] = (len(entry["truth_dip_fraction"]) -
                                                 len(truth_fractions))
        entry["truth_dip_fraction_mean"] = (statistics.fmean(truth_fractions)
                                            if truth_fractions else None)
        entry["answer_dip_fraction_mean"] = (statistics.fmean(answer_fractions)
                                            if answer_fractions else None)
        entry["cosine_mean"] = statistics.fmean(entry["cosine"])
        entry["profile_magnitude_mean"] = statistics.fmean(entry["profile_magnitude"])
        entry["answer_magnitude_mean"] = statistics.fmean(entry["answer_magnitude"])
        entry["plain_truth_residual"] = statistics.fmean(entry["plain_truth"])
        entry["matched_truth_residual"] = statistics.fmean(entry["matched_truth"])
        for name in ("errors", "latency", "truth_dip_fraction", "answer_dip_fraction", "cosine",
                     "profile_magnitude", "answer_magnitude", "plain_truth", "matched_truth"):
            entry[name] = [None if value is None else round(value, 10) for value in entry[name]]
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
        "box_bindings": {key: sum(1 for case in cases if case["box_bindings"][key])
                         for key in ("centre", "rotation", "scale")},
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "search_latency_seconds": {
            "mean": round(statistics.fmean(case["search_latency_seconds"] for case in cases), 6),
            "max": round(max(case["search_latency_seconds"] for case in cases), 6),
        },
        "phase_seconds": {
            name: round(statistics.fmean(case[f"{name}_latency_seconds"] for case in cases), 6)
            for name in ("search", "truth_profile", "answer_profile", "control")},
        "warps": {"search": cases[0]["warps"], "profile_mean":
                  round(statistics.fmean(case["profile_evaluations"] for case in cases), 2),
                  "total_mean": round(statistics.fmean(case["warps"] + case["profile_evaluations"]
                                                       for case in cases), 2)},
        "profile": {
            "truth_grid": cases[0]["truth_profile"]["points"],
            "truth_step_cells": cases[0]["truth_profile"]["step_cells"],
            "truth_extent_cells": cases[0]["truth_profile"]["extent_cells"],
            "answer_grid": cases[0]["answer_profile"]["points"],
            "answer_step_cells": cases[0]["answer_profile"]["step_cells"],
            "answer_extent_cells": cases[0]["answer_profile"]["extent_cells"],
            "truth_edge_cases": sum(1 for case in cases if case["truth_profile"]["edge"]),
            "answer_edge_cases": sum(1 for case in cases if case["answer_profile"]["edge"]),
            "truth_dip_fraction_mean": _mean_defined(cases, "truth_dip_fraction"),
            "answer_dip_fraction_mean": _mean_defined(cases, "answer_dip_fraction"),
            "dip_fraction_undefined_cases": sum(1 for case in cases
                                                if case["truth_dip_fraction"] is None),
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
    from tetris_vision.blur_continuation import search
    from tetris_vision.family_search import implied_parameters, in_family
    from tetris_vision.objective_profile import (ANSWER_PROFILE, TRUTH_PROFILE,
                                                 TerminalObjective, cosine, offset_cells,
                                                 profile)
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
    image_size = (width, height)
    truth_px = torch.tensor(board_corners(lattice), dtype=torch.float32)
    truth_px64 = torch.tensor(board_corners(lattice), dtype=torch.float64)
    base = frame_from_corners(truth_px / torch.tensor([float(width), float(height)]))
    start_frame = frame_from_cells(start_cells(dtype=torch.float32), base)
    start_px = apply_homography(start_frame, canonical_corners()) * torch.tensor(
        [float(width), float(height)])
    effective = float(record["appearance"]["effective_cell"])

    started = time.perf_counter()
    search_started = time.perf_counter()
    result = search(case.frame.image, start_px, template)
    search_latency = time.perf_counter() - search_started

    reader = TerminalObjective(case.frame.image, template)
    truth_params = implied_parameters(truth_px, dtype=torch.float32)
    truth_started = time.perf_counter()
    truth_profile = profile(reader, *truth_params, **TRUTH_PROFILE)
    truth_latency = time.perf_counter() - truth_started
    answer_params = result["parameters"]
    answer_centre = torch.tensor(answer_params["centre"], dtype=torch.float32)
    answer_started = time.perf_counter()
    answer_profile = profile(reader, answer_centre,
                             torch.tensor(float(answer_params["rotation_radians"])),
                             torch.tensor(float(answer_params["pixels_per_cell_u"])),
                             torch.tensor(float(answer_params["pixels_per_cell_v"])),
                             **ANSWER_PROFILE)
    answer_latency = time.perf_counter() - answer_started
    latency = time.perf_counter() - started
    profile_evaluations = reader.evaluations

    blind_started = time.perf_counter()
    blind_template = template.mean(dim=(2, 3), keepdim=True).expand_as(template).contiguous()
    blind = search(case.frame.image, start_px, blind_template)
    control_latency = time.perf_counter() - blind_started

    matched_truth, gain, bias = matched_residual(case.frame.image, template, truth_px)
    matched_start, _, _ = matched_residual(case.frame.image, template, start_px)
    gap = matched_start - matched_truth
    truth_dip_fraction = (truth_profile["dip"] / gap) if gap > 1e-12 else None
    answer_dip_fraction = (answer_profile["dip"] / gap) if gap > 1e-12 else None
    answer_offset = offset_cells(torch.tensor(result["corners_px"], dtype=torch.float32), truth_px)
    cosine_value = cosine(answer_offset, tuple(truth_profile["minimiser_cells"]))
    truth_gap_positive = bool(gap > 1e-12)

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
        "matched_gap_positive": truth_gap_positive,
        "truth_profile": truth_profile,
        "answer_profile": answer_profile,
        "truth_dip_fraction": None if truth_dip_fraction is None else round(truth_dip_fraction, 6),
        "answer_dip_fraction": (None if answer_dip_fraction is None
                                else round(answer_dip_fraction, 6)),
        "answer_offset_cells": [round(answer_offset[0], 6), round(answer_offset[1], 6)],
        "offset_cosine": round(cosine_value, 6),
        "gain": [round(value, 6) for value in gain],
        "bias": [round(value, 8) for value in bias],
        "parameters": answer_params,
        "box_bindings": result["box_bindings"],
        "sieve": result["sieve"],
        "trace": result["trace"],
        "warps": result["warps"],
        "control_warps": blind["warps"],
        "profile_evaluations": profile_evaluations,
        "search_latency_seconds": round(search_latency, 6),
        "truth_profile_latency_seconds": round(truth_latency, 6),
        "answer_profile_latency_seconds": round(answer_latency, 6),
        "control_latency_seconds": round(control_latency, 6),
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
              f"ans={math.hypot(*case['answer_offset_cells']):.3f} "
              f"prof={math.hypot(*case['truth_profile']['minimiser_cells']):.3f} "
              f"cos={case['offset_cosine']:+.2f} "
              f"dip={case['truth_dip_fraction']} "
              f"adip={case['answer_dip_fraction']} "
              f"t={case['latency_seconds']:.2f}s", flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-009",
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
            "answers_from": "EXP-008's continuation search, unchanged",
            "terminal_sigma_cells": _sigma(),
            "profile": {
                "truth": _profile_defaults(),
                "answer": _profile_defaults(answer=True),
                "refine_steps": _refine(),
                "refine_resolution_cells": 0.01,
                "translation_only": True,
                "centres": "truth (instrument reading) and the found answer",
            },
            "family": "affine rectangle: centre (2), rotation (1), pixels per cell in u and in v (2)",
            "family_parameters": 5,
            "objective": "mean absolute difference over the board interior of the softened, "
                         "photometrically fitted hypothesis against the softened template",
            "sigma_schedule_cells": [float(value) for value in _schedule()],
            "photometric_fit": "per-channel gain (clamped 0.5-2.0) and bias, least squares",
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
                "displacement_bar_cells": DISPLACEMENT_MIN_CELLS,
                "direction_cosine_bar": DIRECTION_COSINE_MIN,
                "magnitude_ratio_bounds": list(MAGNITUDE_RATIO_BOUNDS),
                "displaced_cases_predicted": DISPLACED_CASES_PREDICTED,
                "answer_dip_fraction_bar": ANSWER_DIP_FRACTION_MAX,
                "local_minimum_cases_predicted": LOCAL_MINIMUM_CASES_PREDICTED,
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
                      ("reading", "explanation", "control_holds", "profile_prediction_met",
                       "P1_objective_minimum_is_displaced", "P2_answers_are_local_minima",
                       "displaced_cases", "local_minimum_cases", "corner_mean_cells",
                       "corner_p95_cells", "cases_under_bar", "mean_latency_seconds",
                       "cost_bound")}, indent=2), flush=True)
    print(f"receipt: {path}", flush=True)


def _sigma():
    from tetris_vision.objective_profile import TERMINAL_SIGMA_CELLS
    return float(TERMINAL_SIGMA_CELLS)


def _schedule():
    from tetris_vision.blur_continuation import SIGMA_SCHEDULE_CELLS
    return SIGMA_SCHEDULE_CELLS


def _profile_defaults(answer=False):
    from tetris_vision.objective_profile import ANSWER_PROFILE, TRUTH_PROFILE
    return dict(ANSWER_PROFILE if answer else TRUTH_PROFILE)


def _refine():
    from tetris_vision.objective_profile import REFINE_STEPS
    return REFINE_STEPS


def _levels():
    from tetris_vision.family_search import LEVELS
    return LEVELS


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
