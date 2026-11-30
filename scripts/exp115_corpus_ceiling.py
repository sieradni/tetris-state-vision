"""EXP-115: the declared corpus's ceiling on the requirement, measured by the same bootstrap that set the record.

EXP-114 tried to answer this with a closed-form cluster-robust standard error and was refused by its own admission:
that error is not the percentile half-width the record carries, and it missed the recorded `0.000105975` by
`1.21%`. This instrument uses the estimator that *is* the record - EXP-112's cluster bootstrap over states, same
seed, same percentiles, same replicates - and controls on it exactly:

1. at the committed `1,728` clusters it must reproduce EXP-112's point and interval, and
2. at the declared ceiling `2,304` it resamples that many states so the half-width is measured, not extrapolated.

`n*` then comes from the measured pair, with the scaling exponent checked against `1/sqrt(n)` rather than assumed.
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

CARD = "EXP-115"
REQUIREMENT = 0.000870657
RECORDED = {"point": 0.000953568, "lower": 0.000849379, "upper": 0.001061330}
CLUSTERS = census.CENSUS_GROUPS
REPLICATES = census.REPLICATES
SEED = census.BOOTSTRAP_SEED
TOLERANCE = 1e-6


def say(message):
    print(message, flush=True)


def bootstrap(wrong, known, draws, replicates=REPLICATES, seed=SEED):
    """Percentile cluster bootstrap at `draws` resampled clusters per replicate."""
    rng = np.random.default_rng(seed)
    n = len(wrong)
    means = []
    remaining = replicates
    while remaining > 0:
        take = min(512, remaining)
        pick = rng.integers(0, n, size=(take, draws))
        means.append(wrong[pick].sum(1) / known[pick].sum(1))
        remaining -= take
    means = np.concatenate(means)
    return {"point": float(wrong.sum() / known.sum()),
            "lower": float(np.percentile(means, 2.5)), "upper": float(np.percentile(means, 97.5)),
            "half_width": float((np.percentile(means, 97.5) - np.percentile(means, 2.5)) / 2),
            "draws": draws, "replicates": replicates, "seed": seed}


def close(a, b):
    return abs(a - b) <= TOLERANCE * abs(b)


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
                     "wrong_after": int(np.sum((board != labels) & known)), "known": int(known.sum())})

    groups = sorted({row["group"] for row in rows})
    position = {group: index for index, group in enumerate(groups)}
    wrong = np.zeros(len(groups), dtype=np.float64)
    known = np.zeros(len(groups), dtype=np.float64)
    for row in rows:
        wrong[position[row["group"]]] += row["wrong_after"]
        known[position[row["group"]]] += row["known"]
    say(f"scored rows {len(rows)} over {len(groups)} states")

    current = bootstrap(wrong, known, len(groups))
    control_ok = (close(current["point"], RECORDED["point"])
                  and close(current["lower"], RECORDED["lower"]) and close(current["upper"], RECORDED["upper"]))

    blocks = {split: list(block) for split, block in BOARD_BLOCKS.items()}
    development = blocks["development"][1] - blocks["development"][0]
    audit = blocks["audit"][1] - blocks["audit"][0]
    ceiling = development + audit
    projected = bootstrap(wrong, known, ceiling)

    gap = abs(current["point"] - REQUIREMENT)
    exponent = math.log(current["half_width"] / projected["half_width"]) / math.log(ceiling / len(groups))
    n_star = len(groups) * (current["half_width"] / gap) ** (1 / exponent)
    point_needed = REQUIREMENT + projected["half_width"]

    verdict = "exp115-corpus-cannot-decide" if n_star > ceiling else "exp115-corpus-can-decide"
    if not control_ok:
        verdict = "exp115-control-failed"

    report = {
        "instrument": "exp115-corpus-ceiling", "card": CARD, "verdict": verdict,
        "replaced": "EXP-114 (exp114-control-failed on a closed-form standard error)",
        "control": {"recorded": RECORDED, "reproduced": {k: current[k] for k in ("point", "lower", "upper")},
                    "passes": control_ok, "tolerance": TOLERANCE,
                    "clusters": len(groups), "replicates": REPLICATES, "seed": SEED},
        "current": current,
        "at_ceiling": projected,
        "gap": gap,
        "scaling": {"exponent": exponent, "predicted": 0.5,
                    "half_width_ratio": current["half_width"] / projected["half_width"]},
        "n_star": n_star,
        "corpus": {"training": blocks["training"], "development": development, "audit": audit,
                   "declared_total": sum(b[1] - b[0] for b in blocks.values()),
                   "non_training_ceiling": ceiling,
                   "shortfall": n_star - ceiling},
        "decision_at_ceiling": {"point_needed": point_needed, "current_point": current["point"],
                                "point_rise_needed": point_needed - current["point"],
                                "interval_at_ceiling": [projected["lower"], projected["upper"]],
                                "covers_requirement": bool(projected["lower"] <= REQUIREMENT <= projected["upper"])},
        "routes": {
            "corpus": f"at least {math.ceil(n_star)} non-training states, "
                      f"{math.ceil(n_star - ceiling)} more than development plus audit",
            "rule": "a weaker pre-registered rule; choosing it now, after this number exists, is post-hoc and is "
                    "refused by this pass",
        },
        "complete_state": prev.complete_state(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"control {'ok' if control_ok else 'FAILED'}: {current['point']:.9f} "
        f"[{current['lower']:.9f}, {current['upper']:.9f}]")
    say(f"at {ceiling} clusters: [{projected['lower']:.9f}, {projected['upper']:.9f}] half {projected['half_width']:.9f}")
    say(f"n* {n_star:.1f} vs ceiling {ceiling}  verdict {verdict}")
    say(f"report {path.as_posix()}")


if __name__ == "__main__":
    main()
