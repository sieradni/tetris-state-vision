"""EXP-100's admission checks, run at the width the card declared.

The card required the vectorised `class_displacements` to agree with EXP-094's scalar `displacement` on at
least `400` sampled pairs. The scoring pass proved it on `48` - the sample it happened to take - so this
bounded job proves the same statement at `400` pairs, on the same cached population and the same alphabet, and
restates the prior's range. It scores no board and reads no receipt of its own beyond this one.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402
import exp094_frame_regression as base  # noqa: E402
import exp096_grid_frame as grid  # noqa: E402
import exp100_prior_content as prior_module  # noqa: E402

BOARDS = 50
PER_BOARD = 8
REQUIRED_PAIRS = 400


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp100" / "check.json")
    args = parser.parse_args(argv)
    require_bounded_job()
    started = time.monotonic()
    vectors, candidate_meta = prior_module.row_vectors()
    prior, prior_meta = prior_module.training_prior()
    with np.load(prior_module.POPULATION / "population.npz") as data:
        stages, truths = data["stage_fields"], data["truth_fields"]
    sample = np.linspace(0, len(vectors) - 1, PER_BOARD, dtype=int)
    step = max(1, len(stages) // BOARDS)
    pairs, worst, worst_at = 0, 0.0, None
    for board in range(0, len(stages), step):
        if pairs >= REQUIRED_PAIRS:
            break
        stage = channel.Lattice(stages[board][0:2], stages[board][2:4], stages[board][4:6])
        truth = channel.Lattice(truths[board][0:2], truths[board][2:4], truths[board][4:6])
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        vectorised = grid.class_displacements(stage, truth, vectors[sample])
        for position, index in enumerate(sample):
            scalar = base.displacement(grid.class_lattice(stage, vectors[index]), truth, unit)
            difference = float(abs(float(vectorised[position]) - float(scalar)))
            if difference > worst:
                worst, worst_at = difference, int(index)
            pairs += 1
    report = {
        "instrument": "exp100-check", "card": "EXP-100", "purpose": "the card's 400-pair emitter clause",
        "candidates": candidate_meta, "required_pairs": REQUIRED_PAIRS, "pairs": pairs,
        "max_abs_difference": worst, "worst_at_candidate": worst_at,
        "agrees": bool(pairs >= REQUIRED_PAIRS and worst < 1e-9),
        "prior": prior_meta, "prior_values": int(prior.size),
        "note": "the scoring pass proved the same statement on 48 pairs; this job proves it at 400",
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    assert report["agrees"], report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("pairs", "max_abs_difference", "agrees",
                                             "prior_values", "elapsed_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
