"""EXP-116: can any corpus size admit this read, and what does each size buy?

EXP-115 measured that the declared corpus (`2,304` non-training states) cannot separate the
`0.000083` gap at a clustered `95%` interval, so "how many states decide" was answered with "more
than exist". It did not ask the prior question, which is arithmetic:

- admission is decided by the **upper** bound (`EXP-111`'s rule: `admitted` iff
  `upper <= 0.000870657`), and
- a percentile-bootstrap interval brackets its own point,

so admission at any `n` requires `point <= requirement - half_width(n) < requirement`. The
measured point is `0.000953568`, already `1.0952x` the requirement. Corpus growth narrows the
interval around a read that sits **above** the bar, so it can only ever produce a decisive
**miss**. This instrument measures that inequality on the record's own estimator and prices the
sizes it would take.

Three phases, one job:

1. **Control.** The committed census is re-decoded exactly as EXP-113's reconcile decoded it, and
   the record's cluster bootstrap is run at `1,728` clusters (must reproduce EXP-112's point and
   interval) and at `2,304` (must reproduce EXP-115's interval, exponent and `n*`).
2. **The admission inequality.** For each considered size, the point the read would have to reach
   to be admitted, the point it would have to exceed to be refused decisively, and the extreme
   bound: the corpus at which the *added* states would have to read zero error.
3. **The purchase curve.** The same bootstrap at each size, with the new states, boards,
   rendering seconds and additive group space each requires - and the modelled probability of a
   decisive miss, labelled as a model calibrated on the two measured endpoints, never as a
   measurement.

Nothing is rendered, nothing is fitted, and no threshold, requirement, verdict or corpus moves.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import numpy as np  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from exact_decode import decode_exact  # noqa: E402
from holdout_v4 import BOARD_BLOCKS, GROUP_SPACE  # noqa: E402
import exp113_partial_decode as recon  # noqa: E402
import exp112_variance as census  # noqa: E402
import exp111_admission as prev  # noqa: E402
import exp115_corpus_ceiling as ceiling_pass  # noqa: E402

CARD = "EXP-116"
REQUIREMENT = ceiling_pass.REQUIREMENT
RECORDED = ceiling_pass.RECORDED
# EXP-115's committed report, docs/exp115-ceiling-r1.json - the second control endpoint.
EXP115 = {"lower": 0.000865122548835774, "upper": 0.001046036692137028,
          "half_width": 9.0457071650627e-05, "draws": 2304,
          "exponent": 0.5503714665056292, "n_star": 2699.116186378275}
SIZES = (1728, 2304, 2699, 3264, 6737)
TOLERANCE = 1e-6
Z = 1.959963984540054
RENDER_SECONDS_PER_BOARD = 1.453   # EXP-112's measured census rate
VIEWS = 3


def say(message):
    print(message, flush=True)


def bootstrap(wrong, known, draws):
    """The record's own estimator (EXP-112/EXP-115): states resampled at `draws` per replicate."""
    return ceiling_pass.bootstrap(wrong, known, draws)


def probability(entry):
    """Modelled chance of each verdict at this size, from the measured interval at this size.

    A percentile-bootstrap endpoint is approximated by `point -+ 1.96 x SE`, with `SE` taken from
    the *measured* half-width at the same size, so the model is anchored on the record's own
    interval at each point rather than on a fitted law. Calibration against the two measured
    endpoints is reported beside it; this term is never presented as a measurement.
    """
    half = entry["half_width"]
    point = entry["point"]
    se = half / Z
    normal = NormalDist()
    miss = 1.0 - normal.cdf((REQUIREMENT + half - point) / se)
    admitted = normal.cdf((REQUIREMENT - half - point) / se)
    return {"decisive_miss": miss, "admitted": admitted,
            "unresolved": max(0.0, 1.0 - miss - admitted)}


class ControlRefused(SystemExit):
    """The control did not reproduce the record, so the instrument reports no curve number."""


def control_refusals(control):
    """Name every control arm that missed the record, so a refusal says which one broke."""
    failing = []
    if not control["exp112"]["passes"]:
        failing.append("exp112 (point and interval at 1,728 states)")
    if not control["exp115"]["passes"]:
        failing.append("exp115 (interval at 2,304 states)")
    if not control["scaling"]["passes"]:
        failing.append("scaling exponent")
    if not control["scaling"]["n_star_passes"]:
        failing.append("scaling n*")
    return failing


def refuse_a_control_that_misses(control):
    """Refuse to report: the plan says no number exists before the control reproduces the record."""
    failing = control_refusals(control)
    if failing:
        raise ControlRefused("refusing to report: the control does not reproduce the record ("
                             + ", ".join(failing)
                             + "); no curve, identity or audit bound is written")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=900)
    args = parser.parse_args()
    require_bounded_job()
    started = time.monotonic()

    import torch
    prev.base.single_thread(torch)
    recon.model_global = recon.load_model()

    store = census.open_census()
    rows = []
    for index in range(census.BOARDS):
        known = np.asarray(store["known"][index], dtype=bool)
        if int(np.count_nonzero(known)) != recon.CELLS:
            continue
        if not bool(store["truth_supported"][index]):
            continue
        margin, _ = recon.margins(store, index)
        _, board, _, _ = decode_exact(margin)
        board = np.asarray(board, dtype=bool)
        labels = np.asarray(store["labels"][index], dtype=bool)
        rows.append({"group": int(store["group"][index]),
                     "wrong_after": int(np.sum((board != labels) & known)),
                     "known": int(known.sum())})
    say(f"scored rows {len(rows)}")

    groups = sorted({row["group"] for row in rows})
    position = {group: index for index, group in enumerate(groups)}
    wrong = np.zeros(len(groups), dtype=np.float64)
    known = np.zeros(len(groups), dtype=np.float64)
    for row in rows:
        wrong[position[row["group"]]] += row["wrong_after"]
        known[position[row["group"]]] += row["known"]
    say(f"states {len(groups)}")

    # ---- phase 1: control on both measured endpoints, before any curve number -------------------
    current = bootstrap(wrong, known, len(groups))
    at_ceiling = bootstrap(wrong, known, EXP115["draws"])
    control = {
        "exp112": {"passes": all(ceiling_pass.close(current[key], RECORDED[key])
                                 for key in ("point", "lower", "upper")),
                   "recorded": RECORDED,
                   "reproduced": {key: current[key] for key in ("point", "lower", "upper")},
                   "tolerance": TOLERANCE},
        "exp115": {"passes": all(ceiling_pass.close(at_ceiling[key], EXP115[key])
                                 for key in ("lower", "upper", "half_width")),
                   "recorded": {key: EXP115[key] for key in ("lower", "upper", "half_width", "draws")},
                   "reproduced": {key: at_ceiling[key] for key in ("point", "lower", "upper", "half_width")},
                   "tolerance": TOLERANCE},
    }
    gap = abs(current["point"] - REQUIREMENT)
    exponent = math.log(current["half_width"] / at_ceiling["half_width"]) / math.log(
        EXP115["draws"] / len(groups))
    n_star = len(groups) * (current["half_width"] / gap) ** (1 / exponent)
    control["scaling"] = {"exponent": exponent, "recorded": EXP115["exponent"],
                          "passes": ceiling_pass.close(exponent, EXP115["exponent"]),
                          "n_star": n_star, "recorded_n_star": EXP115["n_star"],
                          "n_star_passes": ceiling_pass.close(n_star, EXP115["n_star"])}
    control_ok = not control_refusals(control)
    say(f"control {'ok' if control_ok else 'FAILED'}: {current['point']:.9f} "
        f"[{current['lower']:.9f}, {current['upper']:.9f}]; at {EXP115['draws']} "
        f"[{at_ceiling['lower']:.9f}, {at_ceiling['upper']:.9f}]; exponent {exponent:.4f}; "
        f"n* {n_star:.3f}")
    # The plan's control-first clause is a gate, not a label: no curve, identity or audit number is
    # written until both measured endpoints reproduce. The card's third verdict (`control-failed`) is
    # this refusal - a failed receipt at this head, with no report to misread.
    refuse_a_control_that_misses(control)

    # ---- phase 2: the inequality, on the measured numbers --------------------------------------
    blocks = {split: list(block) for split, block in BOARD_BLOCKS.items()}
    development = blocks["development"][1] - blocks["development"][0]
    audit = blocks["audit"][1] - blocks["audit"][0]
    non_training = development + audit
    point = current["point"]

    curve = []
    for draws in SIZES:
        entry = current if draws == development else (at_ceiling if draws == EXP115["draws"] else None)
        if entry is None:
            entry = bootstrap(wrong, known, draws)
        half = entry["half_width"]
        new_states = max(0, draws - development)
        fresh = max(0, draws - non_training)
        # What a corpus of `draws` would have to read on its *added* states for the combined point
        # to reach the requirement; negative means no reading can (the point is already above it).
        added_required = ((REQUIREMENT * draws - point * development) / new_states) if new_states else None
        curve.append({
            "draws": draws,
            "interval": {"lower": entry["lower"], "upper": entry["upper"], "half_width": half,
                         "replicates": entry["replicates"], "seed": entry["seed"]},
            "point": entry["point"],
            "half_width_predicted_by_measured_exponent": current["half_width"] * (development / draws) ** exponent,
            "admission_requires_point_at_most": REQUIREMENT - half,
            "decisive_miss_requires_point_above": REQUIREMENT + half,
            "adds_states_to_development": new_states,
            "fresh_states_beyond_declared_corpus": fresh,
            "boards_at_three_views": new_states * VIEWS,
            "render_seconds": new_states * VIEWS * RENDER_SECONDS_PER_BOARD,
            "additive_group_space": GROUP_SPACE + fresh,
            "added_states_would_have_to_read": added_required,
            "probability": probability({"half_width": half, "point": entry["point"]}),
        })
    say(f"curve: {len(curve)} sizes through {SIZES[-1]} states")

    calib = [{"draws": item["draws"],
              "measured_half_width": item["interval"]["half_width"],
              "predicted_half_width": item["half_width_predicted_by_measured_exponent"],
              "relative_error": abs(item["half_width_predicted_by_measured_exponent"]
                                    - item["interval"]["half_width"]) / item["interval"]["half_width"]}
             for item in curve]

    informative = [item for item in curve if item["adds_states_to_development"] > 0]
    admits = [item["draws"] for item in informative
              if item["admission_requires_point_at_most"] >= item["point"]]
    # The extreme bound: even a corpus whose added states read exactly zero error only reaches the
    # requirement at this size, so no plausible corpus admits this point.
    zero_error_states = development * point / REQUIREMENT
    identity = {
        "requirement": REQUIREMENT,
        "point": point,
        "point_over_requirement": point / REQUIREMENT,
        "point_above_requirement": bool(point > REQUIREMENT),
        "half_width_at_development": current["half_width"],
        "admission_requires_point_at_most": {str(item["draws"]): item["admission_requires_point_at_most"]
                                             for item in curve},
        "decisive_miss_requires_point_above": {str(item["draws"]): item["decisive_miss_requires_point_above"]
                                               for item in curve},
        "improvement_to_admit_at_development": 1 - (REQUIREMENT - current["half_width"]) / point,
        "improvement_to_admit_at_any_size": 1 - REQUIREMENT / point,
        "improvement_to_miss_at_development": 1 - (REQUIREMENT + current["half_width"]) / point,
        "zero_error_corpus": {"states": zero_error_states,
                              "fresh_states_beyond_declared_corpus": zero_error_states - non_training,
                              "meaning": "a corpus of this size whose *added* states read exactly zero error "
                                         "is the smallest corpus whose combined point could reach the "
                                         "requirement - and any corpus smaller than this cannot admit the "
                                         "read at any reading of its added states"},
    }
    audit_bound = {
        "combined_states": non_training,
        "development_point": point,
        "audit_states": audit,
        "audit_point_that_would_put_the_combined_point_at_the_requirement":
            (REQUIREMENT * non_training - point * development) / audit,
        "audit_point_over_development_point":
            ((REQUIREMENT * non_training - point * development) / audit) / point,
        "meaning": "the audit split would have to read this far below the development read for the "
                   "combined `2,304`-state point to reach the requirement; the two splits draw from the "
                   "same generator, so this is a bound on the route, not a forecast",
    }

    verdict = "exp116-corpus-cannot-admit" if not admits else "exp116-admission-reachable"

    report = {
        "instrument": "exp116-admission-reach",
        "card": CARD,
        "verdict": verdict,
        "control": control,
        "identity": identity,
        "audit_bound": audit_bound,
        "curve": curve,
        "curve_calibration": calib,
        "admits_at": admits,
        "corpus": {"training": blocks["training"], "development": development, "audit": audit,
                   "declared_group_space": GROUP_SPACE, "non_training": non_training},
        "model_note": ("probability is modelled, not measured: a percentile endpoint is approximated by "
                       "`point -+ 1.96 x SE` with `SE` read from the measured half-width at the same size; "
                       "the calibration block reports the measured-exponent prediction error at every size"),
        "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for item in curve:
        say(f"{item['draws']:>5} states: [{item['interval']['lower']:.9f}, {item['interval']['upper']:.9f}] "
            f"admit needs point <= {item['admission_requires_point_at_most']:.9f}, "
            f"miss needs > {item['decisive_miss_requires_point_above']:.9f}, "
            f"P(miss) {item['probability']['decisive_miss']:.3f}")
    say(f"zero-error corpus {zero_error_states:.1f} states; audit bound "
        f"{audit_bound['audit_point_that_would_put_the_combined_point_at_the_requirement']:.9f}")
    say(f"verdict {verdict}")
    say(f"report {path.as_posix()}")


if __name__ == "__main__":
    main()
