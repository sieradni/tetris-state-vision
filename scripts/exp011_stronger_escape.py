"""EXP-011: can a stronger escape cross the ridge EXP-010 measured?

EXP-010 found a real ridge on the aliased client (barrier ratio `2.274`, boundary separation `1.20`
cell) and showed its declared `0.75`/`1.5`-cell ring crossed only `0.199` cell of a `1.254`-cell gap.
The card's branch is a stronger escape over the **same committed answers** - the same eight directions
at `2.0` and `2.5` cell, the same halving descent ladder in a `3.5`-cell box - profile-only, with no
search, no new objective and no learned head.

Per case the harness re-derives EXP-008's committed answer (the fidelity clause), takes EXP-010's
answer-to-truth line reading for the crest and barrier, runs the wide escape, runs the same budget
against a geometry-blind template as the control, and prices every point in effective cells against
the same `0.25` bar.

Usage (inside run_bounded.py):
    python scripts/exp011_stronger_escape.py --receipt docs/exp011-stronger-escape.json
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
from exp003_oracle_recovery import _percentile, _population, draw_indices  # noqa: E402
from exp010_basin_escape import _build  # noqa: E402

# Imported at module scope on purpose: a missing name must fail at import time, which any contract
# that loads this harness catches, rather than 100 s into a run (V-208).
from tetris_vision.basin_escape import corners_of, offset_of  # noqa: E402
from tetris_vision.objective_profile import (TerminalObjective, offset_cells,  # noqa: E402
                                             offset_px)
from tetris_vision.quad_refine import corner_errors_cells  # noqa: E402
from tetris_vision.refine import frame_from_corners  # noqa: E402
from tetris_vision.stronger_escape import (ESCAPE_BOX_CELLS, RING_RADII_CELLS,  # noqa: E402
                                           line_with_crest, stronger_escape)

MECHANISM = "stronger translation escape over EXP-008's committed answers"
FORMAT = "exp011-stronger-escape-receipt/1"
DRAW_CASES = 32
ANSWERS_FROM = "docs/exp008-blur-continuation.json"
# EXP-006's bars, unchanged and not re-scored, priced on the escaped points.
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
CASES_UNDER_BAR = 29
PASS_CASES_UNDER_010 = 18
LATENCY_BAR_SECONDS = 5.0
CONTROL_CASES = 3
# Pre-registered predictors, stated before any EXP-011 measurement.
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
ESCAPE_CASES_PREDICTED = 8
CREST_CASES_PREDICTED = 8
FIDELITY_TOLERANCE_CELLS = 1e-6
# Overshoot: the wide ring makes the client worse than its committed answers, and it helps fewer than
# half of its cases. Declared before the run so a wide ring cannot be read as progress by inertia.
OVERSHOOT_IMPROVED_MIN = 6
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "objective_profile.py", "basin_escape.py",
              "stronger_escape.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp011_stronger_escape.py"] = _file_sha256(Path(__file__).resolve())
    found["exp010_basin_escape.py"] = _file_sha256(ROOT / "scripts" / "exp010_basin_escape.py")
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    found["exp008-blur-continuation.json"] = _file_sha256(ROOT / ANSWERS_FROM)
    return found


def overshoot(summary):
    """The declared overshoot branch: worse than the committed answers and helping under half."""
    alias = summary["per_client"].get(ALIASED_CLIENT)
    if alias is None:
        raise ValueError(f"the summary does not contain {ALIASED_CLIENT}; the branches are defined "
                         "on the shared draw, not on a subset")
    return bool(alias["escape_mean_cells"] >= alias["baseline_mean_cells"] and
                alias["improved"] < OVERSHOOT_IMPROVED_MIN)


def reading_registration(mean, p95, cases_under_bar, latency, control_under_bar, overshot):
    """The escaped-point reading; fidelity and control are separate clauses a caller checks first."""
    if control_under_bar > CONTROL_CASES:
        return "control-invalid"
    if overshot:
        return "basin-escape2-overshoots"
    if (mean <= PASS_MEAN and p95 <= PASS_P95 and cases_under_bar >= CASES_UNDER_BAR and
            latency <= LATENCY_BAR_SECONDS):
        return "basin-escape2-recovers"
    if mean <= BAR_MEAN and p95 <= BAR_P95:
        return "basin-escape2-crosses-short"
    return "basin-escape2-stalls"


def predictions(summary):
    alias = summary["per_client"].get(ALIASED_CLIENT)
    if alias is None:
        raise ValueError(f"the summary does not contain {ALIASED_CLIENT}; the predictors are "
                         "defined on the shared draw, not on a subset")
    p1 = alias["escape_cases_at_bar"] >= ESCAPE_CASES_PREDICTED
    p2 = alias["crossed_cases"] >= CREST_CASES_PREDICTED
    p3 = summary["fidelity"]["max_deviation_cells"] <= FIDELITY_TOLERANCE_CELLS
    explanation = ("shortcut-diverges" if not p3 else
                   "ridge-crossing-supported" if p1 else
                   "crossed-without-reaching" if p2 else "ridge-not-crossed")
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "escape_bar_cells": BAR_MEAN,
        "escape_cases": alias["escape_cases_at_bar"],
        "escape_cases_predicted": ESCAPE_CASES_PREDICTED,
        "P1_the_escape_reaches_the_bar": bool(p1),
        "crest_cases": alias["crossed_cases"],
        "crest_cases_predicted": CREST_CASES_PREDICTED,
        "P2_the_escape_passes_the_crest": bool(p2),
        "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
        "fidelity_max_deviation_cells": summary["fidelity"]["max_deviation_cells"],
        "P3_the_shortcut_is_faithful": bool(p3),
        "overshoot": overshoot(summary),
        "overshoot_rule": "aliased escaped mean >= committed mean and fewer than 6/12 improving",
        "explanation": explanation,
        "explanations_reported_as": ["shortcut-diverges", "ridge-crossing-supported",
                                     "crossed-without-reaching", "ridge-not-crossed"],
    }


def verdict(summary):
    predicted = predictions(summary)
    reading = reading_registration(summary["escape_mean_cells"], summary["escape_p95_cells"],
                                   summary["escape_cases_under_bar"],
                                   summary["latency_seconds"]["mean"],
                                   summary["control"]["cases_under_bar"],
                                   predicted["overshoot"])
    if not predicted["P3_the_shortcut_is_faithful"]:
        reading = "shortcut-diverges"
    passed = reading == "basin-escape2-recovers"
    return {
        "mechanism": MECHANISM,
        "reading": reading,
        "explanation": predicted["explanation"],
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "control_holds": summary["control"]["cases_under_bar"] <= CONTROL_CASES,
        "cost_bound": (summary["escape_mean_cells"] <= PASS_MEAN and
                       summary["escape_p95_cells"] <= PASS_P95 and
                       summary["escape_cases_under_bar"] >= CASES_UNDER_BAR and
                       summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS),
        "wall_confirmed": reading == "basin-escape2-stalls",
        **predicted,
        "pass_mean_cells": PASS_MEAN,
        "pass_p95_cells": PASS_P95,
        "bar_mean_cells": BAR_MEAN,
        "bar_p95_cells": BAR_P95,
        "cases_under_bar_bar": CASES_UNDER_BAR,
        "pass_cases_under_010": PASS_CASES_UNDER_010,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "control_cases_bar": CONTROL_CASES,
        "escape_mean_cells": summary["escape_mean_cells"],
        "escape_p95_cells": summary["escape_p95_cells"],
        "escape_cases_under_bar": summary["escape_cases_under_bar"],
        "escape_cases_under_pass": summary["escape_cases_under_pass"],
        "baseline_mean_cells": summary["baseline_mean_cells"],
        "baseline_p95_cells": summary["baseline_p95_cells"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "reason": ("mean <= 0.10 cell, p95 <= 0.25 cell, 29/32 escaped cases inside 0.25 within the "
                   "5.0 s budget, blind control clean and the shortcut faithful"
                   if passed else
                   "see the escaped-point statistics against the declared bars, the blind control, "
                   "the fidelity clause, the crest reaching and the two pre-registered predictors"),
    }


def _summarize(cases):
    escaped = [value for case in cases for value in case["escaped_errors_cells"]]
    baseline = [value for case in cases for value in case["answer_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {
            "cases": 0, "escaped": [], "baseline": [], "latency": [], "barrier_ratio": [],
            "separation": [], "escape_distance": [], "answer_distance": [], "improved": 0,
            "towards": 0, "crossed_cases": 0, "escape_cases_at_bar": 0, "barrier_cases": 0,
            "control": []})
        entry["cases"] += 1
        entry["escaped"].extend(case["escaped_errors_cells"])
        entry["baseline"].extend(case["answer_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
        entry["control"].extend(case["control_errors_cells"])
        entry["improved"] += int(case["escape"]["improved"])
        entry["towards"] += int(case["escape"]["towards_truth"])
        entry["crossed_cases"] += int(bool(case["escape"]["crossed_crest"]))
        entry["escape_cases_at_bar"] += int(
            statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN and
            case["escape"]["improved"])
        entry["barrier_cases"] += int(case["line"]["barrier_ratio"] is not None and
                                      case["line"]["barrier_ratio"] > 1.05)
        entry["barrier_ratio"].append(case["line"]["barrier_ratio"])
        entry["separation"].append(case["line"]["boundary_separation_cells"])
        entry["escape_distance"].append(case["escape"]["escaped_distance_cells"])
        entry["answer_distance"].append(case["escape"]["answer_distance_cells"])
    for client, entry in per_client.items():
        entry["escape_mean_cells"] = statistics.fmean(entry["escaped"])
        entry["escape_p95_cells"] = _percentile(entry["escaped"], 95)
        entry["baseline_mean_cells"] = statistics.fmean(entry["baseline"])
        entry["baseline_p95_cells"] = _percentile(entry["baseline"], 95)
        entry["escape_cases_under_bar"] = sum(
            1 for case in cases if case["client"] == client and
            statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        ratios = [value for value in entry["barrier_ratio"] if value is not None]
        entry["barrier_ratio_mean"] = statistics.fmean(ratios) if ratios else None
        entry["barrier_undefined_cases"] = len(entry["barrier_ratio"]) - len(ratios)
        entry["barrier_ratio"] = [None if value is None else round(value, 6)
                                  for value in entry["barrier_ratio"]]
        entry["separation_cells_mean"] = statistics.fmean(entry["separation"])
        entry["escape_distance_cells_mean"] = statistics.fmean(entry["escape_distance"])
        entry["answer_distance_cells_mean"] = statistics.fmean(entry["answer_distance"])
        entry["escaped"] = [round(value, 10) for value in entry["escaped"]]
        entry["baseline"] = [round(value, 10) for value in entry["baseline"]]
        entry["control"] = [round(value, 10) for value in entry["control"]]
        entry["latency"] = [round(value, 6) for value in entry["latency"]]
    blind = [value for case in cases for value in case["control_errors_cells"]]
    ratios = [case["line"]["barrier_ratio"] for case in cases
              if case["line"]["barrier_ratio"] is not None]
    return {
        "cases": len(cases),
        "corner_count": len(escaped),
        "escape_mean_cells": statistics.fmean(escaped),
        "escape_p95_cells": _percentile(escaped, 95),
        "escape_max_cells": max(escaped),
        "escape_cases_under_bar": sum(1 for case in cases
                                      if statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN),
        "escape_cases_under_pass": sum(1 for case in cases
                                       if statistics.fmean(case["escaped_errors_cells"]) <= PASS_MEAN),
        "baseline_mean_cells": statistics.fmean(baseline),
        "baseline_p95_cells": _percentile(baseline, 95),
        "baseline_max_cells": max(baseline),
        "committed_cases_under_bar": sum(1 for case in cases
                                         if statistics.fmean(case["answer_errors_cells"]) <= BAR_MEAN),
        "improved_cases": sum(1 for case in cases if case["escape"]["improved"]),
        "towards_truth_cases": sum(1 for case in cases if case["escape"]["towards_truth"]),
        "crossed_cases": sum(1 for case in cases if case["escape"]["crossed_crest"]),
        "escape_distance_cells_mean": statistics.fmean(case["escape"]["escaped_distance_cells"]
                                                       for case in cases),
        "answer_distance_cells_mean": statistics.fmean(case["escape"]["answer_distance_cells"]
                                                       for case in cases),
        "barrier_ratio_cases": len(ratios),
        "barrier_ratio_mean": statistics.fmean(ratios) if ratios else None,
        "barrier_cases_over_1_05": sum(1 for value in ratios if value > 1.05),
        "separation_cells_mean": statistics.fmean(case["line"]["boundary_separation_cells"]
                                                  for case in cases),
        "interior_minima_mean": statistics.fmean(case["line"]["interior_minima"] for case in cases),
        "truth_is_line_minimum_cases": sum(1 for case in cases
                                           if case["line"]["truth_is_line_minimum"]),
        "fidelity": {
            "cases_compared": len(cases),
            "max_deviation_cells": max(case["fidelity_deviation_cells"] for case in cases),
            "cases_within_tolerance": sum(1 for case in cases
                                          if case["fidelity_deviation_cells"] <=
                                          FIDELITY_TOLERANCE_CELLS),
        },
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "phase_seconds": {
            name: round(statistics.fmean(case[f"{name}_latency_seconds"] for case in cases), 6)
            for name in ("line", "escape", "control")},
        "evaluations_mean": round(statistics.fmean(case["evaluations"] for case in cases), 2),
        "control": {
            "cases_under_bar": sum(1 for case in cases
                                   if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN),
            "corner_mean_cells": statistics.fmean(blind),
            "case_mean_cells": statistics.fmean(statistics.fmean(case["control_errors_cells"])
                                                for case in cases),
        },
        "per_client": per_client,
    }


def _run_case(item, previous):
    started = time.perf_counter()
    built = _build(item)
    width, height = built["image_size"]
    size = torch.tensor([float(width), float(height)])
    record = item["case"].record
    if record["sample_id"] != previous["sample_id"]:
        raise RuntimeError("the committed answer's case does not match this draw's case")

    parameters = previous["parameters"]
    answer_corners = corners_of(parameters)
    answer_centre = answer_corners.mean(dim=0)
    rotation = torch.tensor(float(parameters["rotation_radians"]))
    su = torch.tensor(float(parameters["pixels_per_cell_u"]))
    sv = torch.tensor(float(parameters["pixels_per_cell_v"]))
    answer_errors = [float(value) for value in corner_errors_cells(
        frame_from_corners(answer_corners / size), built["base"], built["effective"],
        built["image_size"])]
    deviation = max(abs(left - right) for left, right in
                    zip(answer_errors, previous["final_errors_cells"]))
    answer_offset = offset_cells(answer_corners, built["truth_px"])
    truth_offset = offset_of(built["truth_px"].mean(dim=0), answer_corners)

    def geometry(centre_offset):
        centre = answer_centre + offset_px(rotation, su, sv, *centre_offset)
        corners = corners_of({"centre": [float(value) for value in centre],
                              "rotation_radians": float(rotation),
                              "pixels_per_cell_u": float(su),
                              "pixels_per_cell_v": float(sv)})
        return [float(value) for value in corner_errors_cells(
            frame_from_corners(corners / size), built["base"], built["effective"],
            built["image_size"])]

    reader = TerminalObjective(built["capture"], built["template"])
    line_started = time.perf_counter()
    line = line_with_crest(reader, answer_centre, rotation, su, sv, (0.0, 0.0), truth_offset)
    line_latency = time.perf_counter() - line_started
    escape_started = time.perf_counter()
    escape = stronger_escape(reader, answer_centre, rotation, su, sv, (0.0, 0.0), truth_offset,
                             crest_cells=line["crest_cells"])
    escape_latency = time.perf_counter() - escape_started
    escaped_errors = geometry(escape["escaped_cells"])

    blind_template = built["template"].mean(dim=(2, 3), keepdim=True).expand_as(
        built["template"]).contiguous()
    control_started = time.perf_counter()
    control = stronger_escape(TerminalObjective(built["capture"], blind_template),
                              answer_centre, rotation, su, sv, (0.0, 0.0), truth_offset,
                              crest_cells=line["crest_cells"])
    control_latency = time.perf_counter() - control_started
    control_errors = geometry(control["escaped_cells"])
    latency = time.perf_counter() - started

    return {
        "sample_id": record["sample_id"],
        "client": item["row"]["client"],
        "split": item["row"]["split"],
        "group_index": item["row"]["group_index"],
        "view": item["row"]["view"],
        "archetype": record["archetype"],
        "cell_px": record["appearance"]["cell"],
        "effective_cell_px": built["effective"],
        "image_size": [width, height],
        "rerender_seed_offset": built["offset"],
        "truth_in_family": built["in_family"],
        "answer_parameters": {key: parameters[key] for key in
                              ("centre", "rotation_radians", "pixels_per_cell_u",
                               "pixels_per_cell_v")},
        "answer_errors_cells": [round(value, 10) for value in answer_errors],
        "answer_offset_cells": [round(value, 6) for value in answer_offset],
        "fidelity_deviation_cells": round(deviation, 12),
        "line": line,
        "escape": escape,
        "escaped_errors_cells": [round(value, 10) for value in escaped_errors],
        "control": control,
        "control_errors_cells": [round(value, 10) for value in control_errors],
        "evaluations": line["samples"] + escape["evaluations"] + control["evaluations"],
        "line_latency_seconds": round(line_latency, 6),
        "escape_latency_seconds": round(escape_latency, 6),
        "control_latency_seconds": round(control_latency, 6),
        "latency_seconds": round(latency, 6),
    }


def _run(args):
    ceiling = require_bounded_job()
    started = time.monotonic()
    frozen = sources()
    with open(ROOT / ANSWERS_FROM, encoding="utf-8") as stream:
        previous_receipt = json.load(stream)
    by_id = {case["sample_id"]: case for case in previous_receipt["cases"]}
    population, empty, failures, skipped = _population(args.seed, args.capture_side)
    picks = draw_indices(len(population), args.cases)
    drawn = [population[index] for index in picks]
    committed = [by_id[item["case"].record["sample_id"]] for item in drawn]
    if [case["sample_id"] for case in committed] != [case["sample_id"] for case in
                                                    previous_receipt["cases"]]:
        raise RuntimeError("the draw does not reproduce EXP-008's committed case order")
    print(f"population: {len(population)} visible non-empty, draw {len(drawn)}, "
          f"answers from {ANSWERS_FROM}", flush=True)
    cases = []
    for order, (item, prior) in enumerate(zip(drawn, committed)):
        case = _run_case(item, prior)
        cases.append(case)
        print(f"[{order + 1:02d}/{len(drawn)}] {case['sample_id']:<46} "
              f"ans={statistics.fmean(case['answer_errors_cells']):.3f} "
              f"esc={statistics.fmean(case['escaped_errors_cells']):.3f} "
              f"ctrl={statistics.fmean(case['control_errors_cells']):.3f} "
              f"crest={case['line']['crest_cells']:.2f} "
              f"crossed={case['escape']['crossed_crest']} "
              f"d={case['escape']['escaped_distance_cells']:.2f} "
              f"dev={case['fidelity_deviation_cells']:.2e} "
              f"t={case['latency_seconds']:.2f}s", flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-011",
        "status": "complete",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "population": {
            "source": "EXP-001 P1 corner-visible corpus-v3 captures, EXP-003's draw",
            "answers_from": ANSWERS_FROM,
            "p1_total_cases": len(population) + empty,
            "visible_nonempty_cases": len(population),
            "drawn_cases": len(drawn),
            "draw_indices": picks,
            "seed": args.seed,
            "capture_side": args.capture_side,
        },
        "declaration": {
            "mechanism": MECHANISM,
            "answers_from": ANSWERS_FROM,
            "instrument": "terminal matched objective, instrument only",
            "terminal_sigma_cells": _sigma(),
            "line": {"samples": _line_samples(), "truth_tolerance": 0.01,
                     "boundary_separation": "twice the crest's distance from the answer"},
            "escape": {"radii_cells": list(RING_RADII_CELLS), "directions": 8,
                       "steps_cells": list(_steps()), "sweeps": _sweeps(),
                       "box_cells": ESCAPE_BOX_CELLS, "seed_count": 16},
            "translation_only": True,
            "control": "same escape budget against a constant raster at the template's mean colour",
            "pass_mean_cells": PASS_MEAN,
            "pass_p95_cells": PASS_P95,
            "bar_mean_cells": BAR_MEAN,
            "bar_p95_cells": BAR_P95,
            "cases_under_bar_bar": CASES_UNDER_BAR,
            "latency_bar_seconds": LATENCY_BAR_SECONDS,
            "control_cases_bar": CONTROL_CASES,
            "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
            "predictors": {"aliased_client": ALIASED_CLIENT,
                           "escape_cases_predicted": ESCAPE_CASES_PREDICTED,
                           "crest_cases_predicted": CREST_CASES_PREDICTED,
                           "overshoot_improved_min": OVERSHOOT_IMPROVED_MIN,
                           "overshoot_rule": "aliased escaped mean >= committed mean and fewer "
                                             "than 6/12 improving"},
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
                      ("reading", "explanation", "control_holds", "overshoot",
                       "P1_the_escape_reaches_the_bar", "P2_the_escape_passes_the_crest",
                       "P3_the_shortcut_is_faithful", "escape_cases", "crest_cases",
                       "escape_mean_cells", "escape_p95_cells", "escape_cases_under_bar",
                       "baseline_mean_cells", "mean_latency_seconds")}, indent=2), flush=True)
    print(f"receipt: {path}", flush=True)


def _sigma():
    from tetris_vision.objective_profile import TERMINAL_SIGMA_CELLS
    return float(TERMINAL_SIGMA_CELLS)


def _line_samples():
    from tetris_vision.basin_escape import LINE_SAMPLES
    return LINE_SAMPLES


def _steps():
    from tetris_vision.basin_escape import ESCAPE_STEPS_CELLS
    return ESCAPE_STEPS_CELLS


def _sweeps():
    from tetris_vision.basin_escape import ESCAPE_SWEEPS
    return ESCAPE_SWEEPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    parser.add_argument("--wall-seconds", type=float, default=1200.0)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
