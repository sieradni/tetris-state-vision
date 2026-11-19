"""EXP-014: is the aliased client's ridge a template-draw artefact?

Every instrument in this campaign compares a capture against **one** appearance draw of the truth
state. On `heldout_handheld_1bit` the residual at the correct geometry is `0.009156` against a
`0.096` start-to-truth contrast, and EXP-010 measured a ridge of `2.274` between the committed answer
and the truth on that client. This harness asks whether that ridge belongs to the draw or to the
state: it scores the campaign's own answer-to-truth line under the mean of `K` independent appearance
draws of the same state (identical geometry, different stochastic detail) and compares the landscape
across draws.

Profile only: no search, no descent, no escape ring, and no published reading is re-scored. `K = 1` is
the campaign's published single-draw instrument, so the control is exact rather than approximate -
both EXP-010's receipt and EXP-008's committed answers are reproduced row by row before any number is
published.

Usage (inside run_bounded.py, from the pre-registration commit):
    python scripts/exp014_appearance_ensemble.py --receipt docs/exp014-appearance-ensemble.json \\
        --cases 32 --expect-head <pre-registration commit>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from exp001_corner_probe import CAPTURE_SIDE, P1_SEED  # noqa: E402
from exp003_oracle_recovery import (RERENDER_XOR, _case_client, _percentile,  # noqa: E402
                                   _population, _render_seed, draw_indices)
from exp010_basin_escape import _build  # noqa: E402

# Imported at module scope so a name this harness uses fails in any contract that loads it (V-208).
from tetris_vision.appearance_ensemble import (DRAW_SCAN, ENSEMBLE_SIZES, draw_seeds,  # noqa: E402
                                              nested_ensembles, spread)
from tetris_vision.basin_escape import LINE_SAMPLES, corners_of, line_trace, offset_of  # noqa: E402
from tetris_vision.family_search import in_family  # noqa: E402
from tetris_vision.objective_profile import TerminalObjective, offset_cells  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells  # noqa: E402
from tetris_vision.refine import frame_from_corners  # noqa: E402
from tetris_vision.render_compare import board_corners, canonical_board  # noqa: E402
from tetris_vision.render_v3 import render_case  # noqa: E402

MECHANISM = ("mean appearance over independent draws of the truth state's render, identical "
             "geometry, scored on the campaign's answer-to-truth line")
FORMAT = "exp014-appearance-ensemble-receipt/1"
# EXP-010's own base seed constant: the published single-draw template is the first match of this
# base, so `K = 1` here is that instrument and not a re-implementation of it.
BASE_XOR = 0x5EED
DRAW_CASES = 32
ANSWERS_FROM = "docs/exp008-blur-continuation.json"
LINE_FROM = "docs/exp010-basin-escape.json"
# The campaign's own ridge bar, unchanged from EXP-008 and EXP-010.
BARRIER_BAR = 1.05
# P1: the draws must move the landscape at all before an ensemble can be the mechanism.
DRAW_MOVES_BAR = 0.10
# P2: the mean over all declared draws must flatten the aliased ridge on this many of its cases.
ALIASED_CASES_PREDICTED = 8
# A fall smaller than this is inside the ridge's own scale and is not a mechanism result.
MATERIAL_FALL = 0.25
# P3: averaging may not buy the aliased client by degrading the clients that already resolve.
SOLVED_TOLERANCE = 0.02
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
SOLVED_CLIENTS = ("heldout_mobile_dark", "heldout_custom_same")
FIDELITY_TOLERANCE_CELLS = 1e-6
# The K = 1 line is the published instrument, so it must reproduce EXP-010's values, not merely
# resemble them.
LINE_TOLERANCE = 1e-9
IDENTITY_TOLERANCE = 1e-9
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "objective_profile.py", "basin_escape.py",
              "appearance_ensemble.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*arguments):
    return subprocess.run(("git", *arguments), cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def tree_state():
    """The commit the run was launched from and whether anything was uncommitted at that moment."""
    return {"head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
            "tracked_files": len(_git("ls-files").splitlines())}


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp014_appearance_ensemble.py"] = _file_sha256(Path(__file__).resolve())
    found["exp010_basin_escape.py"] = _file_sha256(ROOT / "scripts" / "exp010_basin_escape.py")
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    found["exp008-blur-continuation.json"] = _file_sha256(ROOT / ANSWERS_FROM)
    found["exp010-basin-escape.json"] = _file_sha256(ROOT / LINE_FROM)
    return found


def _settings(summary, client, size):
    block = summary["per_client"].get(client)
    if block is None:
        return None
    return block["ensembles"][str(size)]


def predictions(summary):
    """Every predictor from the summary alone, in the declared order (V-210 discipline)."""
    alias = summary["per_client"].get(ALIASED_CLIENT)
    if alias is None:
        raise ValueError(f"the summary does not contain {ALIASED_CLIENT}; the predictors are "
                         "defined on the shared draw, not on a subset")
    single = alias["ensembles"]["1"]
    full = alias["ensembles"][str(ENSEMBLE_SIZES[-1])]
    fall = single["barrier_mean"] - full["barrier_mean"]
    p0 = (summary["fidelity"]["max_deviation_cells"] <= FIDELITY_TOLERANCE_CELLS and
          summary["line_fidelity"]["max_deviation"] <= LINE_TOLERANCE and
          summary["ensemble_identity"]["max_deviation"] <= IDENTITY_TOLERANCE)
    p1 = alias["draw_barrier_range_mean"] >= DRAW_MOVES_BAR
    p2 = (full["barrier_mean"] <= BARRIER_BAR and
          full["cases_at_or_below_bar"] >= ALIASED_CASES_PREDICTED)
    solved = [_settings(summary, client, ENSEMBLE_SIZES[-1])["barrier_mean"] <=
              _settings(summary, client, 1)["barrier_mean"] + SOLVED_TOLERANCE and
              _settings(summary, client, ENSEMBLE_SIZES[-1])["cases_truth_is_line_minimum"] >=
              _settings(summary, client, 1)["cases_truth_is_line_minimum"]
              for client in SOLVED_CLIENTS]
    p3 = all(solved)
    material = fall >= MATERIAL_FALL
    explanation = ("shortcut-diverges" if not p0 else
                   "ensembles-flatten-the-ridge" if p2 else
                   "draws-do-not-move-the-landscape" if not p1 else
                   "ensembles-move-without-flattening" if material else
                   "draw-noise-is-a-second-order-term")
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "ensembles": list(ENSEMBLE_SIZES),
        "aliased_barrier_single": single["barrier_mean"],
        "aliased_barrier_full": full["barrier_mean"],
        "aliased_barrier_fall": round(fall, 6),
        "material_fall_bar": MATERIAL_FALL,
        "barrier_bar": BARRIER_BAR,
        "aliased_cases_at_or_below_bar": full["cases_at_or_below_bar"],
        "aliased_cases_predicted": ALIASED_CASES_PREDICTED,
        "aliased_draw_barrier_range_mean": alias["draw_barrier_range_mean"],
        "draw_moves_bar": DRAW_MOVES_BAR,
        "P0_the_single_draw_control_is_exact": bool(p0),
        "P1_the_draws_move_the_landscape": bool(p1),
        "P2_the_mean_flattens_the_ridge": bool(p2),
        "P3_the_mean_does_not_cost_the_solved_clients": bool(p3),
        "solved_client_bars_met": [bool(entry) for entry in solved],
        "explanation": explanation,
        "explanations_reported_as": ["shortcut-diverges", "ensembles-flatten-the-ridge",
                                     "draws-do-not-move-the-landscape",
                                     "ensembles-move-without-flattening",
                                     "draw-noise-is-a-second-order-term"],
    }


def reading(summary):
    """The mechanism reading, control first, then the flattening bar, then the fall."""
    predicted = predictions(summary)
    if not predicted["P0_the_single_draw_control_is_exact"]:
        return "control-diverges"
    if not predicted["P1_the_draws_move_the_landscape"]:
        return "ensemble-inert"
    if predicted["P2_the_mean_flattens_the_ridge"] and \
            predicted["P3_the_mean_does_not_cost_the_solved_clients"]:
        return "ensemble-flattens"
    if predicted["aliased_barrier_fall"] >= MATERIAL_FALL:
        return "ensemble-partial"
    return "ensemble-inert"


BRANCH_ROWS = {
    "control-diverges": "P0 fails: K = 1 does not reproduce EXP-010 and EXP-008, so no claim",
    "ensemble-flattens": "the mean over draws reaches the ridge bar on 8/12 without costing the "
                         "solved clients",
    "ensemble-partial": "the ridge falls by at least 0.25 but the bar or the solved-client clause "
                        "is missed: one more mechanism",
    "ensemble-inert": "the draws do not move the landscape, or the mean does not fall by 0.25: "
                      "the ridge is not draw noise",
}


def verdict(summary):
    predicted = predictions(summary)
    label = reading(summary)
    flattened = label == "ensemble-flattens"
    return {
        "mechanism": MECHANISM,
        "reading": label,
        "branch_row": BRANCH_ROWS[label],
        "explanation": predicted["explanation"],
        "registration_mechanism": flattened,
        "exp002_unblocked": flattened,
        **predicted,
        "line_tolerance": LINE_TOLERANCE,
        "identity_tolerance": IDENTITY_TOLERANCE,
        "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
        "fidelity_max_deviation_cells": summary["fidelity"]["max_deviation_cells"],
        "line_max_deviation": summary["line_fidelity"]["max_deviation"],
        "ensemble_identity_max_deviation": summary["ensemble_identity"]["max_deviation"],
        "latency_seconds_mean": summary["latency_seconds"]["mean"],
        "reason": ("the aliased client's mean barrier at K = 8 is at or below 1.05 on 8 of 12 cases "
                   "and the solved clients do not pay for it, with the single-draw control exact"
                   if flattened else
                   "see the per-client barrier curve, the draw-to-draw range, the solved-client "
                   "clause and the two fidelity readings"),
    }


def progress_line(case):
    """One progress line per case, with every card-nullable field rendered safely (V-216).

    `barrier_ratio` is `null` when a case's answer is not above its truth, which EXP-010 permits, and
    the draw-to-draw spread is then undefined too. A report that formats such a value crashes the run
    after the case is already measured; this helper is the instrument that keeps that class from
    reaching a launch.
    """
    curve = " ".join(f"K{size}={case['ensembles'][str(size)]['barrier_ratio']}"
                     for size in ENSEMBLE_SIZES)
    block = case["draw_spread"]["barrier_ratio"]
    spread_range = "n/a" if block is None else f"{block['range']:.3f}"
    cv = case["draw_spread"]["truth_value"]["coefficient_of_variation"]
    return (f"{case['sample_id']:<46} "
            f"ans={statistics.fmean(case['answer_errors_cells']):.3f} {curve} "
            f"rng={spread_range} cv={'n/a' if cv is None else cv} "
            f"t={case['latency_seconds']:.2f}s")


def _summarize(cases):
    sizes = [str(size) for size in ENSEMBLE_SIZES]
    per_client = {}
    latencies = [case["latency_seconds"] for case in cases]
    for case in cases:
        entry = per_client.setdefault(case["client"], {
            "cases": 0, "ensembles": {size: {"barrier": [], "minima": [], "truth_min": 0,
                                             "barrier_cases": 0, "at_or_below": 0}
                                      for size in sizes},
            "draw_barrier_range": [], "draw_truth_value": [], "latency": [],
            "answer_distance": [], "truth_value": []})
        entry["cases"] += 1
        for size in sizes:
            line = case["ensembles"][size]
            bucket = entry["ensembles"][size]
            if line["barrier_ratio"] is not None:
                bucket["barrier"].append(line["barrier_ratio"])
            bucket["minima"].append(line["interior_minima"])
            bucket["truth_min"] += int(line["truth_is_line_minimum"])
            bucket["barrier_cases"] += int(line["barrier_ratio"] is not None)
            bucket["at_or_below"] += int(line["barrier_ratio"] is not None and
                                         line["barrier_ratio"] <= BARRIER_BAR)
        barriers = [row["barrier_ratio"] for row in case["draws"]
                    if row["barrier_ratio"] is not None]
        entry["draw_barrier_range"].append(
            round(max(barriers) - min(barriers), 8) if len(barriers) > 1 else None)
        entry["draw_truth_value"].append(case["draw_spread"]["truth_value"]
                                         ["coefficient_of_variation"])
        entry["truth_value"].append(case["ensembles"][sizes[-1]]["truth_value"])
        entry["latency"].append(case["latency_seconds"])
        entry["answer_distance"].append(case["answer_distance_cells"])
    for client, entry in per_client.items():
        for size in sizes:
            bucket = entry["ensembles"][size]
            bucket["barrier_mean"] = (statistics.fmean(bucket["barrier"])
                                      if bucket["barrier"] else None)
            bucket["cases_at_or_below_bar"] = bucket["at_or_below"]
            bucket["cases_truth_is_line_minimum"] = bucket["truth_min"]
            bucket["interior_minima_mean"] = statistics.fmean(bucket["minima"])
            bucket["cases"] = entry["cases"]
            bucket["barrier"] = [round(value, 6) for value in bucket["barrier"]]
        defined_ranges = [value for value in entry["draw_barrier_range"]
                          if value is not None]
        entry["draw_barrier_range_mean"] = (statistics.fmean(defined_ranges)
                                            if defined_ranges else None)
        entry["draw_barrier_range_defined_cases"] = len(defined_ranges)
        defined = [value for value in entry["draw_truth_value"] if value is not None]
        entry["draw_truth_value_cv_mean"] = statistics.fmean(defined) if defined else None
        entry["draw_truth_value_cv_defined_cases"] = len(defined)
        entry["barrier_mean"] = entry["ensembles"][sizes[0]]["barrier_mean"]
        entry["barrier_mean_full"] = entry["ensembles"][sizes[-1]]["barrier_mean"]
        entry["truth_value_mean"] = statistics.fmean(entry["truth_value"])
        entry["answer_distance_cells_mean"] = statistics.fmean(entry["answer_distance"])
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        entry["draw_barrier_range"] = [None if value is None else round(value, 6)
                                       for value in entry["draw_barrier_range"]]
        entry["draw_truth_value"] = [None if value is None else round(value, 6)
                                     for value in entry["draw_truth_value"]]
        entry["latency"] = [round(value, 6) for value in entry["latency"]]
        entry["answer_distance"] = [round(value, 6) for value in entry["answer_distance"]]

    def pooled(size):
        barriers = [case["ensembles"][size]["barrier_ratio"] for case in cases
                    if case["ensembles"][size]["barrier_ratio"] is not None]
        return {
            "barrier_mean": statistics.fmean(barriers) if barriers else None,
            "defined_cases": len(barriers),
            "cases_at_or_below_bar": sum(1 for case in cases
                                         if case["ensembles"][size]["barrier_ratio"] is not None and
                                         case["ensembles"][size]["barrier_ratio"] <= BARRIER_BAR),
            "cases_truth_is_line_minimum": sum(1 for case in cases
                                               if case["ensembles"][size]
                                               ["truth_is_line_minimum"]),
            "interior_minima_mean": statistics.fmean(case["ensembles"][size]["interior_minima"]
                                                     for case in cases),
        }

    return {
        "cases": len(cases),
        "ensembles": {size: pooled(size) for size in sizes},
        "draw_barrier_range_mean": statistics.fmean(
            case["draw_spread"]["barrier_ratio"]["range"] for case in cases
            if case["draw_spread"]["barrier_ratio"] is not None),
        "draw_truth_value_cv_mean": statistics.fmean(
            case["draw_spread"]["truth_value"]["coefficient_of_variation"] for case in cases
            if case["draw_spread"]["truth_value"]["coefficient_of_variation"] is not None),
        "answer_distance_cells_mean": statistics.fmean(case["answer_distance_cells"]
                                                       for case in cases),
        "fidelity": {
            "cases_compared": len(cases),
            "max_deviation_cells": max(case["fidelity_deviation_cells"] for case in cases),
            "cases_within_tolerance": sum(1 for case in cases
                                          if case["fidelity_deviation_cells"] <=
                                          FIDELITY_TOLERANCE_CELLS),
        },
        "line_fidelity": {
            "cases_compared": len(cases),
            "max_deviation": max(case["line_deviation"] for case in cases),
            "cases_within_tolerance": sum(1 for case in cases
                                          if case["line_deviation"] <= LINE_TOLERANCE),
        },
        "ensemble_identity": {
            "comparisons": len(cases),
            "max_deviation": max(case["ensemble_identity_deviation"] for case in cases),
        },
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "phase_seconds": {
            name: round(statistics.fmean(case[f"{name}_latency_seconds"] for case in cases), 6)
            for name in ("case_build", "draws", "ensembles")},
        "evaluations_mean": round(statistics.fmean(case["evaluations"] for case in cases), 2),
        "per_client": per_client,
    }


def _templates(item):
    """The declared appearance draws of the truth state, all at the capture's own geometry."""
    row, case, client = item["row"], item["case"], item["client"]
    record = case.record
    if client != _case_client(record):
        raise RuntimeError("client reconstruction differs from the record")
    lattice = case.frame.state.board.lattice
    world = simulate(record["seed"] * 3 + record["view"] + len(record["archetype"]),
                     record["archetype"], queue_length=record["queue_length"])
    if [list(line) for line in world.locked] != [list(line) for line in record["world"]["locked"]]:
        raise RuntimeError("world replay differs from the record")
    # The published template is EXP-003's re-render seed: EXP-010's base XORed with the campaign's
    # re-render constant. The ensemble starts from that same base, so the first draw is the published
    # one and the extra draws are the next offsets of the identical rule.
    base = (record["seed"] ^ BASE_XOR) ^ RERENDER_XOR
    seeds = draw_seeds(base, client, record["appearance"]["cell"])
    published, _ = _render_seed(record["seed"] ^ BASE_XOR, client, record["appearance"]["cell"])
    if seeds[0][0] != published:
        raise RuntimeError("the ensemble's first draw is not EXP-003's declared re-render seed")
    templates = []
    for seed, offset in seeds:
        rendered = render_case(world, client, seed, queue_length=record["queue_length"])
        if rendered.state.board.lattice != lattice or rendered.image.size != case.frame.image.size:
            raise RuntimeError(f"draw {offset} drifted from the capture's geometry")
        templates.append(canonical_board(rendered.image, lattice))
    return templates, [int(offset) for _, offset in seeds]


def _line(reader, centre, rotation, su, sv, answer, truth):
    trace = line_trace(reader, centre, rotation, su, sv, answer, truth)
    trace["truth_value"] = trace["values"][-1]
    return trace


def _run_case(item, previous, expected):
    started = time.perf_counter()
    built = _build(item)
    build_latency = time.perf_counter() - started
    templates, offsets = _templates(item)
    if not torch.equal(templates[0], built["template"]):
        raise RuntimeError("the first appearance draw is not the campaign's published template")
    draw_started = time.perf_counter()

    width, height = built["image_size"]
    size = torch.tensor([float(width), float(height)])
    record = item["case"].record
    if record["sample_id"] != previous["sample_id"] or record["sample_id"] != expected["sample_id"]:
        raise RuntimeError("the case does not match the committed answer or EXP-010's row")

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
    truth_offset = offset_of(built["truth_px"].mean(dim=0), answer_corners)
    answer_offset = offset_cells(answer_corners, built["truth_px"])
    answer_distance = (answer_offset[0] ** 2 + answer_offset[1] ** 2) ** 0.5

    draws = []
    for template in templates:
        draws.append(_line(TerminalObjective(built["capture"], template), answer_centre, rotation,
                           su, sv, (0.0, 0.0), truth_offset))
    draw_latency = time.perf_counter() - draw_started

    ensemble_started = time.perf_counter()
    means = nested_ensembles(templates)
    ensembles = {}
    for ensemble_size, mean in means.items():
        ensembles[str(ensemble_size)] = _line(TerminalObjective(built["capture"], mean),
                                              answer_centre, rotation, su, sv, (0.0, 0.0),
                                              truth_offset)
    ensemble_latency = time.perf_counter() - ensemble_started

    # K = 1 over the first draw must be the single-draw instrument itself, and the mean line of the
    # published K = 1 template must reproduce EXP-010's line values exactly.
    single = ensembles["1"]
    identity = max(abs(left - right) for left, right in zip(single["values"],
                                                           draws[0]["values"]))
    expected_line = expected["line"]
    line_deviation = max([abs(single["values"][index] - expected_line["values"][index])
                          for index in range(LINE_SAMPLES)] +
                         [abs(single["answer_value"] - expected_line["answer_value"]),
                          abs(single["truth_value"] - expected_line["truth_value"]),
                          abs(single["crest_cells"] - expected_line["crest_cells"]),
                          abs(single["boundary_separation_cells"] -
                              expected_line["boundary_separation_cells"])])
    if single["interior_minima"] != expected_line["interior_minima"] or \
            single["truth_is_line_minimum"] != expected_line["truth_is_line_minimum"] or \
            single["gap_positive"] != expected_line["gap_positive"]:
        raise RuntimeError("the K = 1 line's discrete reading differs from EXP-010's")

    truth_values = [row["truth_value"] for row in draws]
    barriers = [row["barrier_ratio"] for row in draws if row["barrier_ratio"] is not None]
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
        "truth_in_family": built["in_family"],
        "draw_offsets": offsets,
        "draw_scan": DRAW_SCAN,
        "answer_errors_cells": [round(value, 10) for value in answer_errors],
        "fidelity_deviation_cells": round(deviation, 12),
        "line_deviation": round(line_deviation, 12),
        "ensemble_identity_deviation": round(identity, 12),
        "truth_corner_px": [[float(value) for value in corner] for corner in
                            built["truth_px"].tolist()],
        "answer_offset_cells": [round(value, 6) for value in answer_offset],
        "answer_distance_cells": round(answer_distance, 6),
        "draws": [{"offset": offset,
                   "answer_value": row["answer_value"],
                   "truth_value": row["truth_value"],
                   "gap_positive": row["gap_positive"],
                   "barrier_ratio": row["barrier_ratio"],
                   "crest_cells": row["crest_cells"],
                   "interior_minima": row["interior_minima"],
                   "truth_is_line_minimum": row["truth_is_line_minimum"]}
                  for offset, row in zip(offsets, draws)],
        "draw_spread": {
            "truth_value": spread(truth_values),
            "barrier_ratio": spread(barriers) if barriers else None,
            "values": spread([row["values"][LINE_SAMPLES // 2] for row in draws]),
        },
        "ensembles": {key: {"barrier_ratio": value["barrier_ratio"],
                            "answer_value": value["answer_value"],
                            "truth_value": value["truth_value"],
                            "gap_positive": value["gap_positive"],
                            "crest_cells": value["crest_cells"],
                            "interior_minima": value["interior_minima"],
                            "truth_is_line_minimum": value["truth_is_line_minimum"]}
                      for key, value in ensembles.items()},
        "evaluations": len(templates) * LINE_SAMPLES + len(ensembles) * LINE_SAMPLES,
        "case_build_latency_seconds": round(build_latency, 6),
        "draws_latency_seconds": round(draw_latency, 6),
        "ensembles_latency_seconds": round(ensemble_latency, 6),
        "latency_seconds": round(latency, 6),
    }


def _run(args):
    ceiling = require_bounded_job()
    started = time.monotonic()
    tree = tree_state()
    if args.expect_head and tree["head"] != args.expect_head:
        raise RuntimeError(f"the tree head {tree['head']} is not the declared pre-registration "
                           f"commit {args.expect_head}")
    if tree["dirty"]:
        raise RuntimeError("the tree is dirty; a receipt must come from a committed tree")
    frozen = sources()
    with open(ROOT / ANSWERS_FROM, encoding="utf-8") as stream:
        answers = json.load(stream)
    with open(ROOT / LINE_FROM, encoding="utf-8") as stream:
        lines = json.load(stream)
    if lines.get("verdict", {}).get("reading") != "basin-escape-stalls":
        raise RuntimeError("EXP-010's receipt is not the settled basin-escape-stalls reading")
    committed = {case["sample_id"]: case for case in answers["cases"]}
    expected = {case["sample_id"]: case for case in lines["cases"]}
    population, empty, failures, skipped = _population(args.seed, args.capture_side)
    picks = draw_indices(len(population), args.cases)
    drawn = [population[index] for index in picks]
    print(f"population: {len(population)} visible non-empty, draw {len(drawn)}, "
          f"answers from {ANSWERS_FROM}, line from {LINE_FROM}", flush=True)
    cases = []
    for order, item in enumerate(drawn):
        sample = item["case"].record["sample_id"]
        if sample not in committed or sample not in expected:
            raise RuntimeError(f"{sample} is missing from a source receipt")
        case = _run_case(item, committed[sample], expected[sample])
        cases.append(case)
        print(f"[{order + 1:02d}/{len(drawn)}] {progress_line(case)}", flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-014",
        "status": "complete",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tree": {**tree, "expect_head": args.expect_head},
        "population": {
            "source": "EXP-001 P1 corner-visible corpus-v3 captures, EXP-003's draw",
            "answers_from": ANSWERS_FROM,
            "line_from": LINE_FROM,
            "p1_total_cases": len(population) + empty,
            "visible_nonempty_cases": len(population),
            "drawn_cases": len(drawn),
            "draw_indices": picks,
            "seed": args.seed,
            "capture_side": args.capture_side,
        },
        "declaration": {
            "mechanism": MECHANISM,
            "estimator": "mean over the first K independent appearance draws of the truth state, "
                         "identical geometry (same cell size, layout and canvas)",
            "ensemble_sizes": list(ENSEMBLE_SIZES),
            "draw_scan": DRAW_SCAN,
            "base_xor": BASE_XOR,
            "line": {"samples": LINE_SAMPLES, "end_points": "committed answer to truth",
                     "source": LINE_FROM},
            "controls": ["K = 1 reproduces EXP-010's line values per case",
                         "the committed answers reproduce EXP-008 within 1e-6 cell",
                         "the K = 1 ensemble mean equals the single draw bit for bit"],
            "bars": {"barrier_bar": BARRIER_BAR, "aliased_cases_predicted":
                     ALIASED_CASES_PREDICTED, "draw_moves_bar": DRAW_MOVES_BAR,
                     "material_fall": MATERIAL_FALL, "solved_tolerance": SOLVED_TOLERANCE,
                     "line_tolerance": LINE_TOLERANCE,
                     "identity_tolerance": IDENTITY_TOLERANCE,
                     "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS},
            "bounds": {"translation_only": True,
                       "note": "the line holds rotation and scale at the answer's own values, as "
                               "EXP-010's reading did; it can move a basin's centre and cannot "
                               "rotate or rescale it",
                       "ridge_proxy": "1-D line, EXP-010/EXP-011 form, not a 2-D basin map"},
            "learning_path_check": "condition 1 (registration): a lower-variance template "
                                   "estimator changes what the read-out must explain",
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
                      ("reading", "branch_row", "explanation",
                       "P0_the_single_draw_control_is_exact",
                       "P1_the_draws_move_the_landscape",
                       "P2_the_mean_flattens_the_ridge",
                       "P3_the_mean_does_not_cost_the_solved_clients",
                       "aliased_barrier_single", "aliased_barrier_full",
                       "aliased_barrier_fall", "aliased_cases_at_or_below_bar",
                       "aliased_draw_barrier_range_mean", "latency_seconds_mean")},
                     indent=2), flush=True)
    print(f"receipt: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    parser.add_argument("--wall-seconds", type=float, default=1800.0)
    parser.add_argument("--expect-head", default=None)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
