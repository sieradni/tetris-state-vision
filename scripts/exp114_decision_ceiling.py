"""EXP-114: what decision the declared corpus can support - the cluster ceiling on the requirement.

EXP-112 priced `n* = 2,824` states to separate the `0.000083` gap at a clustered `95%` two-sided interval and had
`1,728`. This instrument asks the question that pricing leaves open: whether *any* allocation inside the declared
v4b corpus reaches `n*`, because if none does, the requirement is unreachable at this corpus and more rendering
costs hours without deciding anything.

The variance is the cluster-robust variance of the per-cell ratio, computed from the committed census's own
per-state totals `(wrong, known)`. It is admitted only after reproducing EXP-112's recorded half-width
(`0.000105975`) from the same `1,728` clusters, which is the control: the closed form must agree with the
bootstrap it replaces before its extrapolation is believed.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import numpy as np  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from exact_decode import decode_exact  # noqa: E402
from holdout_v4 import BOARD_BLOCKS  # noqa: E402
import exp113_partial_decode as recon  # noqa: E402
import exp112_variance as census  # noqa: E402
import exp111_admission as prev  # noqa: E402

CARD = "EXP-114"
REQUIREMENT = 0.000870657
RECORDED_POINT = 0.000953568
RECORDED_HALF = 0.000105975
RECORDED_N_STAR = 2824
CLUSTERS = census.CENSUS_GROUPS
Z_TWO_SIDED_95 = 1.959963984540054
Z_ONE_SIDED_95 = 1.6448536269514722
Z_ONE_SIDED_90 = 1.2815515655446004


def say(message):
    print(message, flush=True)


def cluster_se(totals):
    """Standard error of `sum(wrong)/sum(known)` under a cluster bootstrap over states."""
    n = len(totals)
    wrong = np.asarray([row["wrong_after"] for row in totals], dtype=np.float64)
    known = np.asarray([row["known"] for row in totals], dtype=np.float64)
    ratio = wrong.sum() / known.sum()
    residual = wrong - ratio * known
    variance = float(np.sum(residual ** 2)) * n / (n - 1) if n > 1 else 0.0
    return ratio, math.sqrt(variance) / float(known.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=2800)
    args = parser.parse_args()
    require_bounded_job()
    started = time.monotonic()

    import torch
    prev.base.single_thread(torch)
    recon.model_global = recon.load_model()

    store = census.open_census()
    total = census.BOARDS
    rows = []
    for index in range(total):
        known = np.asarray(store["known"][index], dtype=bool)
        labelled = int(np.count_nonzero(known))
        if labelled != recon.CELLS:
            continue
        margin, _ = recon.margins(store, index)
        _, board, _, _ = decode_exact(margin)
        board = np.asarray(board, dtype=bool)
        labels = np.asarray(store["labels"][index], dtype=bool)
        rows.append({"group": int(store["group"][index]), "view": int(store["view"][index]),
                     "client": str(store["client"][index]),
                     "wrong_after": int(np.sum((board != labels) & known)), "known": labelled,
                     "truth_supported": bool(store["truth_supported"][index])})
    scored = [row for row in rows if row["truth_supported"]]
    say(f"scored rows: {len(scored)} over {len({row['group'] for row in scored})} states")

    point, se = cluster_se(scored)
    half = Z_TWO_SIDED_95 * se
    control_ok = abs(half - RECORDED_HALF) / RECORDED_HALF <= 0.01

    gap = abs(point - REQUIREMENT)
    n_two_sided = CLUSTERS * (Z_TWO_SIDED_95 * se / gap) ** 2
    n_one_sided = CLUSTERS * (Z_ONE_SIDED_95 * se / gap) ** 2
    n_one_sided_90 = CLUSTERS * (Z_ONE_SIDED_90 * se / gap) ** 2

    blocks = {split: list(block) for split, block in BOARD_BLOCKS.items()}
    development = blocks["development"][1] - blocks["development"][0]
    audit = blocks["audit"][1] - blocks["audit"][0]
    ceiling = development + audit
    witness = sum(1 for row in scored if row["truth_supported"])
    state_count = len({row["group"] for row in scored})

    def se_at(clusters):
        return se * math.sqrt(CLUSTERS / clusters)

    def gap_at(clusters, z):
        return z * se_at(clusters)

    # The requirement is cleared when the interval's nearer bound passes it, so the smallest point that
    # decides at a given cluster count is the requirement plus that rule's half-width at that count.
    point_needed = {str(clusters): REQUIREMENT + gap_at(clusters, Z_TWO_SIDED_95)
                    for clusters in (CLUSTERS, ceiling)}
    z_at_ceiling = gap / se_at(ceiling)
    z_at_current = gap / se
    alpha_two_sided = {str(clusters): 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
                       for clusters, z in ((CLUSTERS, z_at_current), (ceiling, z_at_ceiling))}
    alpha_one_sided = {str(clusters): 1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))
                       for clusters, z in ((CLUSTERS, z_at_current), (ceiling, z_at_ceiling))}

    verdict = "exp114-corpus-cannot-decide" if n_two_sided > ceiling else "exp114-corpus-can-decide"
    if not control_ok:
        verdict = "exp114-control-failed"

    report = {
        "instrument": "exp114-decision-ceiling", "card": CARD, "verdict": verdict,
        "point": point, "requirement": REQUIREMENT, "gap": gap, "clusters": CLUSTERS,
        "scored_rows": len(scored), "states": state_count, "views_per_state": len(scored) / state_count,
        "standard_error": se, "half_width_two_sided_95": half,
        "control": {"recorded_half_width": RECORDED_HALF, "reproduced": half,
                    "relative_error": abs(half - RECORDED_HALF) / RECORDED_HALF, "passes": control_ok},
        "n_star": {"two_sided_95": n_two_sided, "one_sided_95": n_one_sided, "one_sided_90": n_one_sided_90,
                   "recorded_two_sided_95": RECORDED_N_STAR,
                   "relative_error_vs_recorded": abs(n_two_sided - RECORDED_N_STAR) / RECORDED_N_STAR},
        "corpus": {"training": blocks["training"], "development": development, "audit": audit,
                   "declared_total": sum(b[1] - b[0] for b in blocks.values()),
                   "non_training_ceiling": ceiling,
                   "shortfall_two_sided_95": n_two_sided - ceiling},
        "at_ceiling": {"clusters": ceiling, "standard_error": se_at(ceiling),
                       "gap_needed_two_sided_95": gap_at(ceiling, Z_TWO_SIDED_95),
                       "point_needed_two_sided_95": point_needed[str(ceiling)],
                       "current_point": point,
                       "point_would_need_to_rise_by": max(0.0, point_needed[str(ceiling)] - point)},
        "alpha_that_decides": {"two_sided": alpha_two_sided, "one_sided": alpha_one_sided,
                               "z_at_current": z_at_current, "z_at_ceiling": z_at_ceiling},
        "routes": {
            "corpus": f"a declared corpus with at least {math.ceil(n_two_sided)} non-training states "
                      f"({math.ceil(n_two_sided - ceiling)} more than development plus audit)",
            "rule_one_sided_95": f"one-sided 95% needs {math.ceil(n_one_sided)} states, "
                                 f"{'inside' if n_one_sided <= ceiling else 'outside'} the declared block; "
                                 f"adopting it now would be post-hoc and is refused",
        },
        "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"point {point:.9f}  se {se:.9f}  half {half:.9f}  control {'ok' if control_ok else 'FAILED'}")
    say(f"n*: two-sided {n_two_sided:.1f}  one-sided95 {n_one_sided:.1f}  one-sided90 {n_one_sided_90:.1f}  "
        f"ceiling {ceiling}")
    say(f"verdict {verdict}")
    say(f"report {path.as_posix()}")


if __name__ == "__main__":
    main()
