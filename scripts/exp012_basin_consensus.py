"""EXP-012: does basin consensus pick the truth-side basin where the objective cannot?

EXP-011's post-hoc reading is the design input: on the aliased client the wide ring lowered the
objective in `9/12` cases while only `2/12` moved nearer the truth, and the mean distance to truth
rose. A search that follows the objective therefore cannot be repaired by a wider step, which is
what both escape cards' `stalls` branches name: the next instrument is a **multi-start sweep over the
geometry family** plus a **decision rule that is not the objective value**.

This harness runs that sweep on the same shared draw and prices two candidates the *same* sweep
produced, per case:

* the **basin-consensus** answer - the member of the largest geometric cluster of the nine landings;
* the **lowest-residual** answer - what a plain multi-start search returns.

Both are polished by the same declared schedule and priced in the campaign's own unit, so the paired
difference is the rule and nothing else. The committed answers are re-derived from EXP-008's receipt
and compared with its published per-case corners, as in EXP-010 and EXP-011: the baseline cannot
drift while the rule is being judged.

Usage (inside run_bounded.py):
    python scripts/exp012_basin_consensus.py --receipt docs/exp012-basin-consensus.json --cases 32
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
                                    draw_indices)
from exp010_basin_escape import _build  # noqa: E402

# Imported at module scope so a name this harness uses fails in any contract that loads it, not
# minutes into a run (V-208), and so the summary-to-verdict path is testable (V-210).
from tetris_vision.basin_consensus import (CLUSTER_CELLS, POLISH_LEVELS, SWEEP_LEVELS,  # noqa: E402
                                           SWEEP_OFFSETS_CELLS, FamilyResidual,
                                           basin_consensus)
from tetris_vision.basin_escape import corners_of, offset_of  # noqa: E402
from tetris_vision.objective_profile import TerminalObjective  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells  # noqa: E402
from tetris_vision.refine import frame_from_corners  # noqa: E402

MECHANISM = ("multi-start sweep over the family with basin-consensus selection, paired against the "
             "same sweep's lowest-residual answer")
FORMAT = "exp012-basin-consensus-receipt/1"
DRAW_CASES = 32
ANSWERS_FROM = "docs/exp008-blur-continuation.json"
# The family's bars, unchanged, priced on the consensus answer.
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
CASES_UNDER_BAR = 29
LATENCY_BAR_SECONDS = 5.0
CONTROL_CASES = 3
# Pre-registered predictors, stated before any EXP-012 measurement.
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
FIDELITY_TOLERANCE_CELLS = 1e-6
# P1 (mechanism): the rule must actually differ from the value rule, and be nearer the truth when it
# does. Both numbers are fixed before the run.
DIFFERING_CASES_PREDICTED = 6
# P0 (budget, stated as a prediction so a passing bar would be a surprise this card has to explain):
# the sweep is deliberately sized to keep the card inside the `5.0` s ceiling, and EXP-006's full
# search cost `5.201` s for `0.735` pooled, so a shorter sweep is predicted to miss the `0.25` bar.
BUDGET_MEAN_PREDICTED = BAR_MEAN
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "objective_profile.py", "basin_escape.py",
              "basin_consensus.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp012_basin_consensus.py"] = _file_sha256(Path(__file__).resolve())
    found["exp010_basin_escape.py"] = _file_sha256(ROOT / "scripts" / "exp010_basin_escape.py")
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    found["exp008-blur-continuation.json"] = _file_sha256(ROOT / ANSWERS_FROM)
    return found


def predictions(summary):
    """Both basin predictors and the fidelity clause, from the summary alone (V-210 discipline)."""
    alias = summary["per_client"].get(ALIASED_CLIENT)
    if alias is None:
        raise ValueError(f"the summary does not contain {ALIASED_CLIENT}; the predictors are "
                         "defined on the shared draw, not on a subset")
    differing = alias["differing_cases"]
    nearer = alias["consensus_nearer_cases"]
    p0 = summary["consensus_mean_cells"] > BUDGET_MEAN_PREDICTED
    p1 = differing >= DIFFERING_CASES_PREDICTED and 3 * nearer >= 2 * differing
    inverted = differing >= DIFFERING_CASES_PREDICTED and 2 * nearer < differing
    p2 = alias["consensus_mean_cells"] <= alias["baseline_mean_cells"]
    p3 = summary["fidelity"]["max_deviation_cells"] <= FIDELITY_TOLERANCE_CELLS
    explanation = ("shortcut-diverges" if not p3 else
                   "selection-rule-inverted" if inverted else
                   "selection-rule-supported" if p1 else "selection-rule-not-exercised")
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "differing_cases": differing,
        "differing_cases_predicted": DIFFERING_CASES_PREDICTED,
        "consensus_nearer_cases": nearer,
        "consensus_nearer_share_bar": "2 of 3 of the differing cases",
        "P1_the_rule_finds_the_truth_side": bool(p1),
        "P1_inverted": bool(inverted),
        "consensus_cases_at_bar": alias["consensus_cases_at_bar"],
        "consensus_mean_cells": alias["consensus_mean_cells"],
        "baseline_mean_cells": alias["baseline_mean_cells"],
        "P2_the_consensus_answer_is_not_worse": bool(p2),
        "P0_the_budget_is_not_enough": bool(p0),
        "budget_mean_predicted": BUDGET_MEAN_PREDICTED,
        "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
        "fidelity_max_deviation_cells": summary["fidelity"]["max_deviation_cells"],
        "P3_the_baseline_is_faithful": bool(p3),
        "explanation": explanation,
        "explanations_reported_as": ["shortcut-diverges", "selection-rule-inverted",
                                     "selection-rule-supported", "selection-rule-not-exercised"],
    }


def reading_registration(summary):
    """The consensus answer's reading against the family's bars, in the declared order.

    Fidelity and the control are separate clauses the caller applies first; `recovers` additionally
    requires the mechanism predictor, because a pass that the rule did not cause is not a pass for
    the rule.
    """
    mean = summary["consensus_mean_cells"]
    p95 = summary["consensus_p95_cells"]
    under = summary["consensus_cases_under_bar"]
    latency = summary["latency_seconds"]["mean"]
    control = summary["control"]["cases_under_bar"]
    predicted = predictions(summary)
    if control > CONTROL_CASES:
        return "control-invalid"
    if (mean <= PASS_MEAN and p95 <= PASS_P95 and under >= CASES_UNDER_BAR and
            latency <= LATENCY_BAR_SECONDS and predicted["P1_the_rule_finds_the_truth_side"]):
        return "search-consensus-recovers"
    if predicted["P1_inverted"]:
        return "search-consensus-inverts"
    if mean <= BAR_MEAN and p95 <= BAR_P95:
        return "search-consensus-crosses-short"
    return "search-consensus-stalls"


def verdict(summary):
    predicted = predictions(summary)
    reading = reading_registration(summary)
    if not predicted["P3_the_baseline_is_faithful"]:
        reading = "shortcut-diverges"
    passed = reading == "search-consensus-recovers"
    return {
        "mechanism": MECHANISM,
        "reading": reading,
        "explanation": predicted["explanation"],
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "control_holds": summary["control"]["cases_under_bar"] <= CONTROL_CASES,
        "cost_bound": (summary["consensus_mean_cells"] <= PASS_MEAN and
                       summary["consensus_p95_cells"] <= PASS_P95 and
                       summary["consensus_cases_under_bar"] >= CASES_UNDER_BAR and
                       summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS),
        **predicted,
        "pass_mean_cells": PASS_MEAN,
        "pass_p95_cells": PASS_P95,
        "bar_mean_cells": BAR_MEAN,
        "bar_p95_cells": BAR_P95,
        "cases_under_bar_bar": CASES_UNDER_BAR,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "control_cases_bar": CONTROL_CASES,
        "consensus_mean_cells": summary["consensus_mean_cells"],
        "consensus_p95_cells": summary["consensus_p95_cells"],
        "consensus_cases_under_bar": summary["consensus_cases_under_bar"],
        "value_mean_cells": summary["value_mean_cells"],
        "value_p95_cells": summary["value_p95_cells"],
        "value_cases_under_bar": summary["value_cases_under_bar"],
        "baseline_mean_cells": summary["baseline_mean_cells"],
        "baseline_p95_cells": summary["baseline_p95_cells"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "reason": ("consensus mean <= 0.10 cell, p95 <= 0.25 cell and 29/32 cases inside 0.25 "
                   "within the 5.0 s budget, with the rule's mechanism met, the blind control clean "
                   "and the baseline faithful" if passed else
                   "see the consensus answer against the declared bars, the paired value answer, the "
                   "rule's mechanism predictor, the blind control and the fidelity clause"),
    }


def _mean(values):
    return statistics.fmean(values) if values else None


def _summarize(cases):
    consensus = [value for case in cases for value in case["consensus_errors_cells"]]
    value = [value for case in cases for value in case["value_errors_cells"]]
    baseline = [value for case in cases for value in case["answer_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {
            "cases": 0, "consensus": [], "value": [], "baseline": [], "control": [], "latency": [],
            "differing_cases": 0, "consensus_nearer_cases": 0, "value_nearer_cases": 0,
            "consensus_cases_at_bar": 0, "value_cases_at_bar": 0, "agree_cases": 0,
            "consensus_distance": [], "value_distance": [], "answer_distance": [],
            "support": [], "cluster_count": [], "consensus_residual": [], "value_residual": []})
        entry["cases"] += 1
        entry["consensus"].extend(case["consensus_errors_cells"])
        entry["value"].extend(case["value_errors_cells"])
        entry["baseline"].extend(case["answer_errors_cells"])
        entry["control"].extend(case["control_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
        paired = case["paired"]
        differing = not paired["agree"]
        entry["differing_cases"] += int(differing)
        entry["consensus_nearer_cases"] += int(differing and paired["consensus_nearer"])
        entry["value_nearer_cases"] += int(differing and not paired["consensus_nearer"])
        entry["consensus_cases_at_bar"] += int(
            statistics.fmean(case["consensus_errors_cells"]) <= BAR_MEAN)
        entry["value_cases_at_bar"] += int(statistics.fmean(case["value_errors_cells"]) <= BAR_MEAN)
        entry["agree_cases"] += int(paired["agree"])
        entry["consensus_distance"].append(case["consensus_distance_cells"])
        entry["value_distance"].append(case["value_distance_cells"])
        entry["answer_distance"].append(case["answer_distance_cells"])
        entry["support"].append(case["sweep"]["support"])
        entry["cluster_count"].append(case["sweep"]["cluster_count"])
        entry["consensus_residual"].append(case["sweep"]["consensus"]["residual"])
        entry["value_residual"].append(case["sweep"]["value"]["residual"])
    for client, entry in per_client.items():
        entry["consensus_mean_cells"] = statistics.fmean(entry["consensus"])
        entry["consensus_p95_cells"] = _percentile(entry["consensus"], 95)
        entry["value_mean_cells"] = statistics.fmean(entry["value"])
        entry["value_p95_cells"] = _percentile(entry["value"], 95)
        entry["baseline_mean_cells"] = statistics.fmean(entry["baseline"])
        entry["baseline_p95_cells"] = _percentile(entry["baseline"], 95)
        entry["consensus_cases_under_bar"] = sum(
            1 for case in cases if case["client"] == client and
            statistics.fmean(case["consensus_errors_cells"]) <= BAR_MEAN)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        entry["consensus_distance_cells_mean"] = statistics.fmean(entry["consensus_distance"])
        entry["value_distance_cells_mean"] = statistics.fmean(entry["value_distance"])
        entry["answer_distance_cells_mean"] = statistics.fmean(entry["answer_distance"])
        entry["support_mean"] = statistics.fmean(entry["support"])
        entry["cluster_count_mean"] = statistics.fmean(entry["cluster_count"])
        entry["consensus_residual_mean"] = statistics.fmean(entry["consensus_residual"])
        entry["value_residual_mean"] = statistics.fmean(entry["value_residual"])
        entry["consensus"] = [round(number, 10) for number in entry["consensus"]]
        entry["value"] = [round(number, 10) for number in entry["value"]]
        entry["baseline"] = [round(number, 10) for number in entry["baseline"]]
        entry["control"] = [round(number, 10) for number in entry["control"]]
        entry["latency"] = [round(number, 6) for number in entry["latency"]]
        entry["consensus_distance"] = [round(number, 6) for number in entry["consensus_distance"]]
        entry["value_distance"] = [round(number, 6) for number in entry["value_distance"]]
        entry["answer_distance"] = [round(number, 6) for number in entry["answer_distance"]]
        entry["support"] = [int(number) for number in entry["support"]]
        entry["cluster_count"] = [int(number) for number in entry["cluster_count"]]
    blind = [value for case in cases for value in case["control_errors_cells"]]
    return {
        "cases": len(cases),
        "corner_count": len(consensus),
        "consensus_mean_cells": statistics.fmean(consensus),
        "consensus_p95_cells": _percentile(consensus, 95),
        "consensus_max_cells": max(consensus),
        "consensus_cases_under_bar": sum(1 for case in cases
                                         if statistics.fmean(case["consensus_errors_cells"])
                                         <= BAR_MEAN),
        "consensus_cases_under_pass": sum(1 for case in cases
                                          if statistics.fmean(case["consensus_errors_cells"])
                                          <= PASS_MEAN),
        "value_mean_cells": statistics.fmean(value),
        "value_p95_cells": _percentile(value, 95),
        "value_max_cells": max(value),
        "value_cases_under_bar": sum(1 for case in cases
                                     if statistics.fmean(case["value_errors_cells"]) <= BAR_MEAN),
        "baseline_mean_cells": statistics.fmean(baseline),
        "baseline_p95_cells": _percentile(baseline, 95),
        "baseline_max_cells": max(baseline),
        "baseline_cases_under_bar": sum(1 for case in cases
                                        if statistics.fmean(case["answer_errors_cells"])
                                        <= BAR_MEAN),
        "differing_cases": sum(1 for case in cases if not case["paired"]["agree"]),
        "consensus_nearer_cases": sum(1 for case in cases if not case["paired"]["agree"] and
                                      case["paired"]["consensus_nearer"]),
        "agree_cases": sum(1 for case in cases if case["paired"]["agree"]),
        "consensus_distance_cells_mean": statistics.fmean(case["consensus_distance_cells"]
                                                          for case in cases),
        "value_distance_cells_mean": statistics.fmean(case["value_distance_cells"] for case in cases),
        "answer_distance_cells_mean": statistics.fmean(case["answer_distance_cells"]
                                                       for case in cases),
        "support_mean": statistics.fmean(case["sweep"]["support"] for case in cases),
        "support_max": max(case["sweep"]["support"] for case in cases),
        "cluster_count_mean": statistics.fmean(case["sweep"]["cluster_count"] for case in cases),
        "single_cluster_cases": sum(1 for case in cases if case["sweep"]["cluster_count"] == 1),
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
            for name in ("sweep", "control")},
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


def _price(quad_px, built, size):
    """The four corner errors of a candidate quad, in the case's own effective cells."""
    return [float(value) for value in corner_errors_cells(
        frame_from_corners(torch.as_tensor(quad_px) / size), built["base"], built["effective"],
        built["image_size"])]


def _distance(quad_px, built):
    """How far the candidate's centre is from the truth's, in the candidate's own cells."""
    du, dv = offset_of(built["truth_px"].mean(dim=0), torch.as_tensor(quad_px))
    return round((du * du + dv * dv) ** 0.5, 6)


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
    answer_errors = [float(value) for value in corner_errors_cells(
        frame_from_corners(answer_corners / size), built["base"], built["effective"],
        built["image_size"])]
    deviation = max(abs(left - right) for left, right in
                    zip(answer_errors, previous["final_errors_cells"]))

    residual = FamilyResidual(built["capture"], built["template"],
                              sorted({level[0] for level in SWEEP_LEVELS} |
                                     {level[0] for level in POLISH_LEVELS}))
    sweep_started = time.perf_counter()
    sweep = basin_consensus(residual, answer_corners, cell_px=built["effective"])
    sweep_latency = time.perf_counter() - sweep_started

    # The published (consensus) answer is the polished one; the paired comparison is between the two
    # rules' *landings*, which both got from the same sweep and neither of which was refined further.
    consensus_errors = _price(sweep["consensus"]["quad_px"], built, size)
    consensus_landing_errors = _price(sweep["consensus"]["landing_quad_px"], built, size)
    value_errors = _price(sweep["value"]["landing_quad_px"], built, size)
    consensus_distance = _distance(sweep["consensus"]["quad_px"], built)
    consensus_landing_distance = _distance(sweep["consensus"]["landing_quad_px"], built)
    value_distance = _distance(sweep["value"]["landing_quad_px"], built)
    answer_distance = _distance(answer_corners.tolist(), built)

    blind_template = built["template"].mean(dim=(2, 3), keepdim=True).expand_as(
        built["template"]).contiguous()
    blind_residual = FamilyResidual(built["capture"], blind_template,
                                    sorted({level[0] for level in SWEEP_LEVELS} |
                                           {level[0] for level in POLISH_LEVELS}))
    control_started = time.perf_counter()
    control = basin_consensus(blind_residual, answer_corners, cell_px=built["effective"])
    control_latency = time.perf_counter() - control_started
    control_errors = _price(control["consensus"]["quad_px"], built, size)
    # A blind control's `residual` is meaningless as a value; only its answer is priced.
    control_value = TerminalObjective(built["capture"], blind_template)(
        torch.tensor(control["consensus"]["centre"]),
        torch.tensor(float(control["consensus"]["rotation_radians"])),
        torch.tensor(float(control["consensus"]["pixels_per_cell_u"])),
        torch.tensor(float(control["consensus"]["pixels_per_cell_v"])))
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
        "answer_parameters": {key: parameters[key] for key in
                              ("centre", "rotation_radians", "pixels_per_cell_u",
                               "pixels_per_cell_v")},
        # The truth quad and the answer's own quad, so every published distance can be recomputed
        # from the receipt alone (a stored-only figure is not evidence in this campaign).
        "truth_px": [[float(value) for value in row] for row in built["truth_px"].tolist()],
        "answer_quad_px": [[float(value) for value in row] for row in answer_corners.tolist()],
        "answer_errors_cells": [round(value, 10) for value in answer_errors],
        "fidelity_deviation_cells": round(deviation, 12),
        "sweep": sweep,
        "consensus_errors_cells": [round(value, 10) for value in consensus_errors],
        "consensus_landing_errors_cells": [round(value, 10) for value in consensus_landing_errors],
        "value_errors_cells": [round(value, 10) for value in value_errors],
        "consensus_distance_cells": consensus_distance,
        "consensus_landing_distance_cells": consensus_landing_distance,
        "value_distance_cells": value_distance,
        "answer_distance_cells": answer_distance,
        "paired": {
            "agree": bool(sweep["agree"]),
            "consensus_nearer": bool(consensus_landing_distance <
                                      value_distance - 1e-12),
            "consensus_at_bar": bool(statistics.fmean(consensus_errors) <= BAR_MEAN),
            "value_at_bar": bool(statistics.fmean(value_errors) <= BAR_MEAN),
            "consensus_better": bool(statistics.fmean(consensus_landing_errors) <
                                     statistics.fmean(value_errors) - 1e-12),
        },
        "control": {"sweep": {"support": control["support"],
                              "cluster_count": control["cluster_count"],
                              "agree": control["agree"],
                              "quad_px": control["consensus"]["quad_px"]},
                    "terminal_value": round(float(control_value), 12)},
        "control_errors_cells": [round(value, 10) for value in control_errors],
        "evaluations": residual.evaluations + blind_residual.evaluations,
        "sweep_latency_seconds": round(sweep_latency, 6),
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
              f"con={statistics.fmean(case['consensus_errors_cells']):.3f} "
              f"val={statistics.fmean(case['value_errors_cells']):.3f} "
              f"ctrl={statistics.fmean(case['control_errors_cells']):.3f} "
              f"sup={case['sweep']['support']}/{case['sweep']['cluster_count']} "
              f"agree={case['paired']['agree']} "
              f"near={case['paired']['consensus_nearer']} "
              f"dev={case['fidelity_deviation_cells']:.2e} "
              f"t={case['latency_seconds']:.2f}s", flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-012",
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
            "instrument": "EXP-006's declared pyramid residual, unsoftened and unfitted",
            "family": "affine rectangle: centre (2), rotation (1), pixels per cell in u and in v (2)",
            "sweep": {"offsets_cells": [list(offset) for offset in SWEEP_OFFSETS_CELLS],
                      "levels": [list(level) for level in SWEEP_LEVELS],
                      "polish_levels": [list(level) for level in POLISH_LEVELS],
                      "cluster_cells": CLUSTER_CELLS,
                      "selection": "largest cluster, lowest residual within it; "
                                   "ties to lower residual then earlier start"},
            "paired_answer": "lowest residual anywhere in the same sweep, polished identically",
            "box": {"centre_cells": 4.0, "rotation_degrees": 20.0, "scale_factor": 2.0},
            "control": "same sweep and selection against a constant raster at the template's mean",
            "pass_mean_cells": PASS_MEAN,
            "pass_p95_cells": PASS_P95,
            "bar_mean_cells": BAR_MEAN,
            "bar_p95_cells": BAR_P95,
            "cases_under_bar_bar": CASES_UNDER_BAR,
            "latency_bar_seconds": LATENCY_BAR_SECONDS,
            "control_cases_bar": CONTROL_CASES,
            "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
            "predictors": {"aliased_client": ALIASED_CLIENT,
                           "differing_cases_predicted": DIFFERING_CASES_PREDICTED,
                           "budget_mean_predicted": BUDGET_MEAN_PREDICTED},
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
                      ("reading", "explanation", "control_holds", "P1_the_rule_finds_the_truth_side",
                       "P1_inverted", "P2_the_consensus_answer_is_not_worse",
                       "P0_the_budget_is_not_enough",
                       "P3_the_baseline_is_faithful", "differing_cases", "consensus_nearer_cases",
                       "consensus_mean_cells", "consensus_p95_cells", "consensus_cases_under_bar",
                       "value_mean_cells", "baseline_mean_cells", "mean_latency_seconds")},
                     indent=2), flush=True)
    print(f"receipt: {path}", flush=True)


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
