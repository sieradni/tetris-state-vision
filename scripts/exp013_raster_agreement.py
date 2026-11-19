"""EXP-013: does two-raster agreement select better quads than one raster's value?

EXP-012 closed the search side at the `5.0` s ceiling and its `stalls` branch names the next
instrument: change the *selection information*, not the search. This harness holds the candidate set
fixed - the quads EXP-012's receipt already publishes for each case - and asks a single question:

    when the campaign's terminal raster and a declared soft raster disagree about which published
    geometry is best, is the fine raster's choice the aliased one?

The declared rule is a gate: the fine winner is published only when the soft raster picks the same
geometry within `0.25` cell; otherwise the case falls back to the committed answer. Three controls run
beside it on the same budget - the accept-all baseline (the fine winner, no gate), the same gate with a
**permuted** template as its soft raster, and the family's blind constant-raster control - so a gain
cannot be claimed without showing that a broken soft raster does not produce it.

Profile only: no descent, no search, no escape ring, and no published reading is re-scored. The
committed answers are re-derived from EXP-008's receipt and checked against its published corners, as
in EXP-010 through EXP-012.

Usage (inside run_bounded.py, from the pre-registration commit):
    python scripts/exp013_raster_agreement.py --receipt docs/exp013-raster-agreement.json \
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
from exp003_oracle_recovery import _percentile, _population, draw_indices  # noqa: E402
from exp010_basin_escape import _build  # noqa: E402

# Imported at module scope so a name this harness uses fails in any contract that loads it (V-208) and
# so the summary-to-verdict path is testable before a run (V-210).
from tetris_vision.basin_escape import offset_of  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells  # noqa: E402
from tetris_vision.raster_agreement import (AGREEMENT_CELLS, SOFT_SIGMA_CELLS,  # noqa: E402
                                            MatchedReader, acceptance, candidate_quads,
                                            gate_winner, quad_distance_cells,
                                            FALLBACK_INDEX,
                                            terminal_sigma_cells, winner)
from tetris_vision.refine import frame_from_corners  # noqa: E402

MECHANISM = ("profile-only raster-agreement acceptance over EXP-012's published candidate quads: "
             "the terminal raster's winner is published only when a declared soft raster agrees")
FORMAT = "exp013-raster-agreement-receipt/2"
# The commit the card, the predictors, the bars, the candidate set and the rule were fixed in. The
# corrective run is bound to its own clean tree and still records this one, so no reader has to
# guess which pre-registration a receipt belongs to.
PRE_REGISTRATION_HEAD = "4b777d95afc03d93d4bb9e19ad72c7aad4503621"
AMENDMENT = ("V-213 corrective run: both controls are priced on the rule's own winner with the "
             "committed-answer fallback disabled. No predictor, threshold, bar, candidate or "
             "branch changed; the superseded control-invalid receipt is kept as evidence.")
POST_HOC = {
    "id": "V-214-ambiguous",
    "kind": "explanation label only - no predictor, threshold, bar, candidate or branch moved",
    "clause": "P1 met, P2 missed and not inverted: the rule is exercised and points neither way",
    "declared": "post-hoc, written after the superseded receipt and before this corrective run",
    "label": "raster-agreement-ambiguous",
    "reading_unchanged": "the card's rest row still decides the reading",
}
DRAW_CASES = 32
CANDIDATES_FROM = "docs/exp012-basin-consensus.json"
ANSWERS_FROM = "docs/exp008-blur-continuation.json"
# The family's bars, unchanged, priced on the accepted answer.
PASS_MEAN = 0.10
PASS_P95 = 0.25
BAR_MEAN = 0.25
BAR_P95 = 0.40
CASES_UNDER_BAR = 29
LATENCY_BAR_SECONDS = 5.0
CONTROL_CASES = 3
# Pre-registered predictors, stated before any EXP-013 measurement.
ALIASED_CLIENT = "heldout_handheld_1bit"
RESOLVING_CLIENT = "heldout_mobile_dark"
FIDELITY_TOLERANCE_CELLS = 1e-6
# P1 (the information exists): the two rasters must actually disagree on enough cases for the rule to
# have anything to decide.
DISAGREEMENTS_PREDICTED = 8
# P2 (the direction): when they disagree, the soft raster's winner must be the one nearer the truth -
# the hypothesis that a raster wider than one cell suppresses the aliasing that attracts the fine one.
# P3 (the gate's cost): accepting only under agreement must not degrade the committed answers.
BASELINE_TOLERANCE_CELLS = 0.02
ALIASED_ACCEPTED_MEAN_PREDICTED = 1.28
# P0 (the candidate set cannot reach the bar): the set is coarse landings plus the committed answers,
# so its best member per case is bounded well above `0.25`; the card predicts the reading is a miss.
BUDGET_MEAN_PREDICTED = BAR_MEAN
GENERATORS = ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
              "blur_continuation.py", "objective_profile.py", "basin_escape.py",
              "basin_consensus.py", "raster_agreement.py", "refine.py")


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
    """The commit the run was launched from and whether anything was uncommitted at that moment.

    A receipt is accepted only when this tree is clean and its head is the pre-registration commit, so
    a stale or orphaned process cannot publish a result from code the card does not describe.
    """
    return {"head": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
            "tracked_files": len(_git("ls-files").splitlines())}


def sources():
    found = {name: _file_sha256(ROOT / "src" / "tetris_vision" / name) for name in GENERATORS}
    found["exp013_raster_agreement.py"] = _file_sha256(Path(__file__).resolve())
    found["exp010_basin_escape.py"] = _file_sha256(ROOT / "scripts" / "exp010_basin_escape.py")
    found["exp003_oracle_recovery.py"] = _file_sha256(ROOT / "scripts" / "exp003_oracle_recovery.py")
    found["exp008-blur-continuation.json"] = _file_sha256(ROOT / ANSWERS_FROM)
    found["exp012-basin-consensus.json"] = _file_sha256(ROOT / CANDIDATES_FROM)
    return found


def predictions(summary):
    """Every predictor and the fidelity clause, from the summary alone (V-210 discipline)."""
    alias = summary["per_client"].get(ALIASED_CLIENT)
    if alias is None:
        raise ValueError(f"the summary does not contain {ALIASED_CLIENT}; the predictors are "
                         "defined on the shared draw, not on a subset")
    differing = summary["disagreement_cases"]
    nearer = summary["soft_nearer_cases"]
    p0 = summary["accepted_mean_cells"] > BUDGET_MEAN_PREDICTED
    p1 = differing >= DISAGREEMENTS_PREDICTED
    p2 = p1 and 3 * nearer >= 2 * differing
    inverted = p1 and 2 * nearer < differing
    p3 = (summary["accepted_mean_cells"] <= summary["baseline_mean_cells"] +
          BASELINE_TOLERANCE_CELLS and
          alias["accepted_mean_cells"] <= ALIASED_ACCEPTED_MEAN_PREDICTED)
    p4 = summary["accept_all_mean_cells"] > BUDGET_MEAN_PREDICTED
    p5 = summary["fidelity"]["max_deviation_cells"] <= FIDELITY_TOLERANCE_CELLS
    ambiguous = p1 and not p2 and not inverted
    explanation = ("shortcut-diverges" if not p5 else
                   "raster-agreement-inverted" if inverted else
                   "raster-agreement-supported" if p2 else
                   "raster-agreement-ambiguous" if ambiguous else
                   "raster-agreement-not-exercised")
    return {
        "aliased_client": ALIASED_CLIENT,
        "resolving_client": RESOLVING_CLIENT,
        "disagreement_cases": differing,
        "disagreements_predicted": DISAGREEMENTS_PREDICTED,
        "soft_nearer_cases": nearer,
        "soft_nearer_share_bar": "2 of 3 of the disagreement cases",
        "P1_the_rasters_disagree": bool(p1),
        "P2_the_soft_winner_is_nearer_the_truth": bool(p2),
        "P1_inverted": bool(inverted),
        "accepted_mean_cells": summary["accepted_mean_cells"],
        "aliased_accepted_mean_cells": alias["accepted_mean_cells"],
        "aliased_accepted_mean_predicted": ALIASED_ACCEPTED_MEAN_PREDICTED,
        "baseline_mean_cells": summary["baseline_mean_cells"],
        "baseline_tolerance_cells": BASELINE_TOLERANCE_CELLS,
        "P3_the_gate_does_not_degrade_the_baseline": bool(p3),
        "accept_all_mean_cells": summary["accept_all_mean_cells"],
        "P4_accept_all_fails_the_bar": bool(p4),
        "P0_the_candidate_set_cannot_reach_the_bar": bool(p0),
        "budget_mean_predicted": BUDGET_MEAN_PREDICTED,
        "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS,
        "fidelity_max_deviation_cells": summary["fidelity"]["max_deviation_cells"],
        "P5_the_baseline_is_faithful": bool(p5),
        "explanation": explanation,
        "explanation_post_hoc": bool(ambiguous),
        "explanations_reported_as": ["shortcut-diverges", "raster-agreement-inverted",
                                     "raster-agreement-supported",
                                     "raster-agreement-ambiguous (post-hoc, V-214)",
                                     "raster-agreement-not-exercised"],
    }


def reading_registration(summary):
    """The accepted answer against the family's bars, in the declared order (fidelity, control first).

    `recovers` additionally requires the mechanism predictor, because a pass the rule did not cause is
    not a pass for the rule.
    """
    mean = summary["accepted_mean_cells"]
    p95 = summary["accepted_p95_cells"]
    under = summary["accepted_cases_under_bar"]
    latency = summary["latency_seconds"]["mean"]
    control = summary["control"]["cases_under_bar"]
    predicted = predictions(summary)
    if control > CONTROL_CASES:
        return "control-invalid"
    if (mean <= PASS_MEAN and p95 <= PASS_P95 and under >= CASES_UNDER_BAR and
            latency <= LATENCY_BAR_SECONDS and
            predicted["P2_the_soft_winner_is_nearer_the_truth"]):
        return "raster-agreement-recovers"
    if mean <= BAR_MEAN and p95 <= BAR_P95:
        return "raster-agreement-crosses-short"
    if predicted["P1_inverted"]:
        return "raster-agreement-inverts"
    if predicted["P2_the_soft_winner_is_nearer_the_truth"]:
        return "raster-agreement-helps"
    return "raster-agreement-stalls"


BRANCH_ROWS = {
    "shortcut-diverges": "fidelity fails (P5): the baseline is the finding, no gate claim",
    "control-invalid": "the card's override: the blind control passes the pre-registered bar",
    "raster-agreement-recovers": "P2 met and every bar met (recovers)",
    "raster-agreement-crosses-short": "mean <= 0.25 and p95 <= 0.40 but the pass band missed",
    "raster-agreement-inverts": "P1 met and the soft winner nearer in fewer than half",
    "raster-agreement-helps": "P2 met with the bars missed (helps)",
    "raster-agreement-stalls": "the card's rest row: bars missed, P2 missed, not inverted",
}


def branch_row(reading):
    """The card row that decided the reading, named so a fall-through cannot pass as a decision."""
    if reading not in BRANCH_ROWS:
        raise ValueError(f"{reading} is not a declared branch reading")
    return BRANCH_ROWS[reading]


def verdict(summary):
    predicted = predictions(summary)
    reading = reading_registration(summary)
    if not predicted["P5_the_baseline_is_faithful"]:
        reading = "shortcut-diverges"
    passed = reading == "raster-agreement-recovers"
    return {
        "mechanism": MECHANISM,
        "reading": reading,
        "branch_row": branch_row(reading),
        "explanation": predicted["explanation"],
        "post_hoc": {**POST_HOC, "applies": predicted["explanation_post_hoc"]},
        "registration_mechanism": passed,
        "exp002_unblocked": passed,
        "control_holds": summary["control"]["cases_under_bar"] <= CONTROL_CASES,
        "shuffled_control_holds": (summary["control"]["shuffled_cases_under_bar"] <=
                                   summary["accepted_cases_under_bar"]),
        "cost_bound": (summary["accepted_mean_cells"] <= PASS_MEAN and
                       summary["accepted_p95_cells"] <= PASS_P95 and
                       summary["accepted_cases_under_bar"] >= CASES_UNDER_BAR and
                       summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS),
        **predicted,
        "pass_mean_cells": PASS_MEAN,
        "pass_p95_cells": PASS_P95,
        "bar_mean_cells": BAR_MEAN,
        "bar_p95_cells": BAR_P95,
        "cases_under_bar_bar": CASES_UNDER_BAR,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "control_cases_bar": CONTROL_CASES,
        "accepted_p95_cells": summary["accepted_p95_cells"],
        "accepted_cases_under_bar": summary["accepted_cases_under_bar"],
        "accept_all_p95_cells": summary["accept_all_p95_cells"],
        "accept_all_cases_under_bar": summary["accept_all_cases_under_bar"],
        "soft_only_mean_cells": summary["soft_only_mean_cells"],
        "baseline_mean_cells": summary["baseline_mean_cells"],
        "baseline_p95_cells": summary["baseline_p95_cells"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "reason": ("accepted mean <= 0.10 cell, p95 <= 0.25 cell and 29/32 cases inside 0.25 within "
                   "the 5.0 s budget, with the two rasters actually disagreeing and agreeing on the "
                   "truth side, the blind control clean and the baseline faithful" if passed else
                   "see the accepted answer against the declared bars, the accept-all and soft-only "
                   "comparisons, the mechanism predictor, the blind and permuted controls, and the "
                   "fidelity clause"),
    }


def _mean(values):
    return statistics.fmean(values) if values else None


def _summarize(cases):
    accepted = [value for case in cases for value in case["accepted_errors_cells"]]
    accept_all = [value for case in cases for value in case["accept_all_errors_cells"]]
    soft_only = [value for case in cases for value in case["soft_only_errors_cells"]]
    baseline = [value for case in cases for value in case["answer_errors_cells"]]
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {
            "cases": 0, "accepted": [], "accept_all": [], "soft_only": [], "baseline": [],
            "control": [], "latency": [], "disagreements": 0, "soft_nearer": 0, "fallbacks": 0,
            "accepted_cases_at_bar": 0, "accept_all_cases_at_bar": 0, "accepted_distance": [],
            "accept_all_distance": [], "answer_distance": []})
        entry["cases"] += 1
        entry["accepted"].extend(case["accepted_errors_cells"])
        entry["accept_all"].extend(case["accept_all_errors_cells"])
        entry["soft_only"].extend(case["soft_only_errors_cells"])
        entry["baseline"].extend(case["answer_errors_cells"])
        entry["control"].extend(case["control_errors_cells"])
        entry["latency"].append(case["latency_seconds"])
        entry["disagreements"] += int(not case["agreement"]["agree"])
        entry["soft_nearer"] += int(not case["agreement"]["agree"] and
                                    case["agreement"]["soft_nearer"])
        entry["fallbacks"] += int(case["agreement"]["accepted_by_fallback"])
        entry["accepted_cases_at_bar"] += int(
            statistics.fmean(case["accepted_errors_cells"]) <= BAR_MEAN)
        entry["accept_all_cases_at_bar"] += int(
            statistics.fmean(case["accept_all_errors_cells"]) <= BAR_MEAN)
        entry["accepted_distance"].append(case["accepted_distance_cells"])
        entry["accept_all_distance"].append(case["accept_all_distance_cells"])
        entry["answer_distance"].append(case["answer_distance_cells"])
    for client, entry in per_client.items():
        entry["accepted_mean_cells"] = statistics.fmean(entry["accepted"])
        entry["accepted_p95_cells"] = _percentile(entry["accepted"], 95)
        entry["accept_all_mean_cells"] = statistics.fmean(entry["accept_all"])
        entry["soft_only_mean_cells"] = statistics.fmean(entry["soft_only"])
        entry["baseline_mean_cells"] = statistics.fmean(entry["baseline"])
        entry["baseline_p95_cells"] = _percentile(entry["baseline"], 95)
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        entry["accepted_distance_cells_mean"] = statistics.fmean(entry["accepted_distance"])
        entry["accept_all_distance_cells_mean"] = statistics.fmean(entry["accept_all_distance"])
        entry["answer_distance_cells_mean"] = statistics.fmean(entry["answer_distance"])
        entry["accepted"] = [round(number, 10) for number in entry["accepted"]]
        entry["accept_all"] = [round(number, 10) for number in entry["accept_all"]]
        entry["soft_only"] = [round(number, 10) for number in entry["soft_only"]]
        entry["baseline"] = [round(number, 10) for number in entry["baseline"]]
        entry["control"] = [round(number, 10) for number in entry["control"]]
        entry["latency"] = [round(number, 6) for number in entry["latency"]]
        entry["accepted_distance"] = [round(number, 6) for number in entry["accepted_distance"]]
        entry["accept_all_distance"] = [round(number, 6) for number in entry["accept_all_distance"]]
        entry["answer_distance"] = [round(number, 6) for number in entry["answer_distance"]]
    blind = [value for case in cases for value in case["control_errors_cells"]]
    return {
        "cases": len(cases),
        "corner_count": len(accepted),
        "accepted_mean_cells": statistics.fmean(accepted),
        "accepted_p95_cells": _percentile(accepted, 95),
        "accepted_max_cells": max(accepted),
        "accepted_cases_under_bar": sum(1 for case in cases
                                        if statistics.fmean(case["accepted_errors_cells"])
                                        <= BAR_MEAN),
        "accepted_cases_under_pass": sum(1 for case in cases
                                         if statistics.fmean(case["accepted_errors_cells"])
                                         <= PASS_MEAN),
        "accept_all_mean_cells": statistics.fmean(accept_all),
        "accept_all_p95_cells": _percentile(accept_all, 95),
        "accept_all_max_cells": max(accept_all),
        "accept_all_cases_under_bar": sum(1 for case in cases
                                          if statistics.fmean(case["accept_all_errors_cells"])
                                          <= BAR_MEAN),
        "soft_only_mean_cells": statistics.fmean(soft_only),
        "soft_only_p95_cells": _percentile(soft_only, 95),
        "soft_only_cases_under_bar": sum(1 for case in cases
                                         if statistics.fmean(case["soft_only_errors_cells"])
                                         <= BAR_MEAN),
        "baseline_mean_cells": statistics.fmean(baseline),
        "baseline_p95_cells": _percentile(baseline, 95),
        "baseline_max_cells": max(baseline),
        "baseline_cases_under_bar": sum(1 for case in cases
                                        if statistics.fmean(case["answer_errors_cells"])
                                        <= BAR_MEAN),
        "agreement_cases": sum(1 for case in cases if case["agreement"]["agree"]),
        "disagreement_cases": sum(1 for case in cases if not case["agreement"]["agree"]),
        "soft_nearer_cases": sum(1 for case in cases if not case["agreement"]["agree"] and
                                 case["agreement"]["soft_nearer"]),
        "fallback_cases": sum(1 for case in cases if case["agreement"]["accepted_by_fallback"]),
        "accepted_distance_cells_mean": statistics.fmean(case["accepted_distance_cells"]
                                                         for case in cases),
        "accept_all_distance_cells_mean": statistics.fmean(case["accept_all_distance_cells"]
                                                           for case in cases),
        "answer_distance_cells_mean": statistics.fmean(case["answer_distance_cells"]
                                                       for case in cases),
        "candidates_mean": statistics.fmean(case["candidate_count"] for case in cases),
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
            for name in ("score", "control")},
        "evaluations_mean": round(statistics.fmean(case["evaluations"] for case in cases), 2),
        "control": {
            "fallback_disabled": all(case["control"]["fallback_disabled"] for case in cases),
            "winner_is_committed_cases": sum(1 for case in cases
                                             if case["control"]["winner_is_committed"]),
            "cases_under_bar": sum(1 for case in cases
                                   if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN),
            "corner_mean_cells": statistics.fmean(blind),
            "case_mean_cells": statistics.fmean(statistics.fmean(case["control_errors_cells"])
                                                for case in cases),
            "shuffled_mean_cells": statistics.fmean(
                statistics.fmean(case["shuffled_errors_cells"]) for case in cases),
            "shuffled_cases_under_bar": sum(1 for case in cases
                                            if statistics.fmean(case["shuffled_errors_cells"])
                                            <= BAR_MEAN),
        },
        "per_client": per_client,
    }


def _price(quad_px, built, size):
    return [float(value) for value in corner_errors_cells(
        frame_from_corners(torch.as_tensor(quad_px) / size), built["base"], built["effective"],
        built["image_size"])]


def _distance(quad_px, built):
    du, dv = offset_of(built["truth_px"].mean(dim=0), torch.as_tensor(quad_px))
    return round((du * du + dv * dv) ** 0.5, 6)


def _run_case(item, previous, row):
    started = time.perf_counter()
    built = _build(item)
    width, height = built["image_size"]
    size = torch.tensor([float(width), float(height)])
    record = item["case"].record
    if record["sample_id"] != previous["sample_id"] or record["sample_id"] != row["sample_id"]:
        raise RuntimeError("the case does not match the committed answer or EXP-012's row")

    answer_corners = torch.as_tensor(row["answer_quad_px"], dtype=torch.float32)
    answer_errors = [float(value) for value in corner_errors_cells(
        frame_from_corners(answer_corners / size), built["base"], built["effective"],
        built["image_size"])]
    deviation = max(abs(left - right) for left, right in
                    zip(answer_errors, previous["final_errors_cells"]))

    quads = candidate_quads(row)
    fine = MatchedReader(built["capture"], built["template"], terminal_sigma_cells())
    soft = MatchedReader(built["capture"], built["template"], SOFT_SIGMA_CELLS)
    score_started = time.perf_counter()
    fine_scores = [fine(entry["quad_px"]) for entry in quads]
    soft_scores = [soft(entry["quad_px"]) for entry in quads]
    score_latency = time.perf_counter() - score_started
    gate = acceptance(quads, fine_scores, soft_scores, built["effective"])
    accept_all_index = winner(fine_scores)
    soft_only_index = winner(soft_scores)
    fine_index, soft_index = gate["fine_index"], gate["soft_index"]
    fine_distance = _distance(quads[fine_index]["quad_px"], built)
    soft_distance = _distance(quads[soft_index]["quad_px"], built)
    gate["fine_distance_cells"] = fine_distance
    gate["soft_distance_cells"] = soft_distance
    gate["soft_nearer"] = bool(soft_distance < fine_distance - 1e-12)

    # Controls: the same gate with a permuted template as its soft raster, and the family's blind
    # constant raster at both levels. Neither may produce an accepted answer the real gate could.
    shifted = torch.roll(built["template"], shifts=(built["template"].shape[-2] // 3,
                                                    built["template"].shape[-1] // 3),
                         dims=(-2, -1)).contiguous()
    permuted = MatchedReader(built["capture"], shifted, SOFT_SIGMA_CELLS)
    control_started = time.perf_counter()
    permuted_scores = [permuted(entry["quad_px"]) for entry in quads]
    # Both controls price the rule's own winner with the committed-answer fallback disabled: a
    # control that keeps the fallback is handed the committed answer on every disagreement and
    # measures the baseline instead of the instrument (V-213).
    shuffled_gate = gate_winner(quads, fine_scores, permuted_scores, built["effective"])
    blind_template = built["template"].mean(dim=(2, 3), keepdim=True).expand_as(
        built["template"]).contiguous()
    blind_fine = MatchedReader(built["capture"], blind_template, terminal_sigma_cells())
    blind_soft = MatchedReader(built["capture"], blind_template, SOFT_SIGMA_CELLS)
    blind_scores_fine = [blind_fine(entry["quad_px"]) for entry in quads]
    blind_scores_soft = [blind_soft(entry["quad_px"]) for entry in quads]
    blind_gate = gate_winner(quads, blind_scores_fine, blind_scores_soft, built["effective"])
    # The fallback's own publication is recorded for disclosure only: it is what the superseded
    # receipt priced by mistake, and it must never be what a control or the verdict reads.
    blind_fallback = acceptance(quads, blind_scores_fine, blind_scores_soft, built["effective"])
    control_latency = time.perf_counter() - control_started

    accepted_room = quads[gate["accepted_index"]]["quad_px"]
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
        "truth_px": [[float(value) for value in corner] for corner in built["truth_px"].tolist()],
        "answer_quad_px": [[float(value) for value in corner] for corner in answer_corners.tolist()],
        "answer_errors_cells": [round(value, 10) for value in answer_errors],
        "fidelity_deviation_cells": round(deviation, 12),
        "candidates": quads,
        "candidate_count": len(quads),
        "fine_scores": [round(value, 12) for value in fine_scores],
        "soft_scores": [round(value, 12) for value in soft_scores],
        "permuted_scores": [round(value, 12) for value in permuted_scores],
        "agreement": gate,
        "accept_all": {"index": accept_all_index, "name": quads[accept_all_index]["name"],
                       "quad_px": quads[accept_all_index]["quad_px"]},
        "soft_only": {"index": soft_only_index, "name": quads[soft_only_index]["name"],
                      "quad_px": quads[soft_only_index]["quad_px"]},
        "accepted_errors_cells": [round(value, 10) for value in
                                  _price(accepted_room, built, size)],
        "accept_all_errors_cells": [round(value, 10) for value in
                                    _price(quads[accept_all_index]["quad_px"], built, size)],
        "soft_only_errors_cells": [round(value, 10) for value in
                                   _price(quads[soft_only_index]["quad_px"], built, size)],
        "shuffled_errors_cells": [round(value, 10) for value in
                                  _price(quads[shuffled_gate["accepted_index"]]["quad_px"],
                                         built, size)],
        "shuffled_gate": {"agree": shuffled_gate["agree"],
                          "fine_index": shuffled_gate["fine_index"],
                          "soft_index": shuffled_gate["soft_index"],
                          "accepted_index": shuffled_gate["accepted_index"],
                          "fallback": shuffled_gate["fallback"],
                          "accepted_by_fallback": shuffled_gate["accepted_by_fallback"],
                          "winner_distance_cells": shuffled_gate["winner_distance_cells"]},
        "control": {"agree": blind_gate["agree"],
                    "fallback": blind_gate["fallback"],
                    "fallback_disabled": not blind_gate["fallback"],
                    "accepted_index": blind_gate["accepted_index"],
                    "fine_index": blind_gate["fine_index"],
                    "soft_index": blind_gate["soft_index"],
                    "winner_is_committed": blind_gate["accepted_index"] == FALLBACK_INDEX,
                    "fallback_publication_index": blind_fallback["accepted_index"],
                    "accepted_quad_px": quads[blind_gate["accepted_index"]]["quad_px"]},
        "control_errors_cells": [round(value, 10) for value in
                                 _price(quads[blind_gate["accepted_index"]]["quad_px"], built,
                                        size)],
        "accepted_distance_cells": _distance(accepted_room, built),
        "accept_all_distance_cells": _distance(quads[accept_all_index]["quad_px"], built),
        "soft_only_distance_cells": _distance(quads[soft_only_index]["quad_px"], built),
        "answer_distance_cells": _distance(answer_corners.tolist(), built),
        "evaluations": fine.evaluations + soft.evaluations + permuted.evaluations +
        blind_fine.evaluations + blind_soft.evaluations,
        "score_latency_seconds": round(score_latency, 6),
        "control_latency_seconds": round(control_latency, 6),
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
        previous_receipt = json.load(stream)
    with open(ROOT / CANDIDATES_FROM, encoding="utf-8") as stream:
        candidates_receipt = json.load(stream)
    if candidates_receipt.get("verdict", {}).get("reading") != "search-consensus-stalls":
        raise RuntimeError("EXP-012's receipt is not the settled search-consensus-stalls reading")
    rows = {case["sample_id"]: case for case in candidates_receipt["cases"]}
    committed = {case["sample_id"]: case for case in previous_receipt["cases"]}
    population, empty, failures, skipped = _population(args.seed, args.capture_side)
    picks = draw_indices(len(population), args.cases)
    drawn = [population[index] for index in picks]
    print(f"population: {len(population)} visible non-empty, draw {len(drawn)}, "
          f"candidates from {CANDIDATES_FROM}, answers from {ANSWERS_FROM}", flush=True)
    cases = []
    for order, item in enumerate(drawn):
        sample = item["case"].record["sample_id"]
        if sample not in rows or sample not in committed:
            raise RuntimeError(f"{sample} is missing from a source receipt")
        case = _run_case(item, committed[sample], rows[sample])
        cases.append(case)
        print(f"[{order + 1:02d}/{len(drawn)}] {case['sample_id']:<46} "
              f"ans={statistics.fmean(case['answer_errors_cells']):.3f} "
              f"acc={statistics.fmean(case['accepted_errors_cells']):.3f} "
              f"all={statistics.fmean(case['accept_all_errors_cells']):.3f} "
              f"soft={statistics.fmean(case['soft_only_errors_cells']):.3f} "
              f"shuf={statistics.fmean(case['shuffled_errors_cells']):.3f} "
              f"ctrl={statistics.fmean(case['control_errors_cells']):.3f} "
              f"agree={case['agreement']['agree']} near={case['agreement'].get('soft_nearer')} "
              f"dev={case['fidelity_deviation_cells']:.2e} t={case['latency_seconds']:.2f}s",
              flush=True)
    summary = _summarize(cases)
    report = {
        "format": FORMAT,
        "experiment": "EXP-013",
        "status": "complete",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tree": {**tree, "expect_head": args.expect_head},
        "instrument_amendment": {
            "pre_registration_head": PRE_REGISTRATION_HEAD,
            "amends": AMENDMENT,
            "supersedes": "docs/exp013-raster-agreement-r1-control-invalid.json",
            "thresholds_bar_predictors_candidates_unchanged": True,
        },
        "post_hoc": dict(POST_HOC),
        "population": {
            "source": "EXP-001 P1 corner-visible corpus-v3 captures, EXP-003's draw",
            "candidates_from": CANDIDATES_FROM,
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
            "instrument": "terminal matched objective at two declared softenings, profile only",
            "fine_sigma_cells": terminal_sigma_cells(),
            "soft_sigma_cells": SOFT_SIGMA_CELLS,
            "agreement_cells": AGREEMENT_CELLS,
            "candidates": "EXP-012's published quads: committed answer, consensus answer, five "
                          "sweep landings, consensus landing, value landing, deduplicated",
            "rule": "publish the fine winner when the soft raster picks the same geometry within "
                    "0.25 cell, otherwise fall back to the committed answer",
            "controls": ["accept-all (fine winner, no gate)",
                         "permuted template as the soft raster",
                         "blind constant raster at both levels"],
            "control_pricing": "every control prices the rule's own winner with the committed-answer fallback disabled (V-213)",
            "bars": {"pass_mean_cells": PASS_MEAN, "pass_p95_cells": PASS_P95,
                     "bar_mean_cells": BAR_MEAN, "bar_p95_cells": BAR_P95,
                     "cases_under_bar_bar": CASES_UNDER_BAR,
                     "latency_bar_seconds": LATENCY_BAR_SECONDS,
                     "control_cases_bar": CONTROL_CASES,
                     "fidelity_tolerance_cells": FIDELITY_TOLERANCE_CELLS},
            "predictors": {"aliased_client": ALIASED_CLIENT,
                           "disagreements_predicted": DISAGREEMENTS_PREDICTED,
                           "baseline_tolerance_cells": BASELINE_TOLERANCE_CELLS,
                           "aliased_accepted_mean_predicted": ALIASED_ACCEPTED_MEAN_PREDICTED,
                           "budget_mean_predicted": BUDGET_MEAN_PREDICTED},
            "bounds": {"translation_only": False,
                       "note": "the candidate quads carry all five family parameters, so this "
                               "reading is not translation-only; EXP-011's 1.20-cell line proxy is "
                               "not used as a selection signal here and stands as a bound on "
                               "EXP-010/EXP-011 only",
                       "ridge_proxy": "1-D line, EXP-010/EXP-011 only"},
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
                      ("reading", "branch_row", "explanation", "control_holds",
                       "shuffled_control_holds",
                       "P0_the_candidate_set_cannot_reach_the_bar",
                       "P1_the_rasters_disagree",
                       "P2_the_soft_winner_is_nearer_the_truth", "P1_inverted",
                       "P3_the_gate_does_not_degrade_the_baseline",
                       "P4_accept_all_fails_the_bar", "P5_the_baseline_is_faithful",
                       "disagreement_cases", "soft_nearer_cases", "accepted_mean_cells",
                       "accepted_cases_under_bar", "accept_all_mean_cells", "baseline_mean_cells",
                       "mean_latency_seconds")}, indent=2), flush=True)
    print(f"receipt: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    parser.add_argument("--wall-seconds", type=float, default=1200.0)
    parser.add_argument("--expect-head", default=None)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
