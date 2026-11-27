"""EXP-081: score the pre-registered per-cell gate (`docs/PERCELL95_RULE.md`) and time the stage.

Two modes, one invocation each:

``--mode read``
    Arm A - the committed deterministic ink read at the deterministic stage lattice, no fitted
    parameter: per-cell `ink >= INK_FILLED_SHARE` (0.35) against the board's own paper colour,
    scaled by the raster's grey standard deviation (the same `float(pixels.mean(2).std())` the
    committed admissions use). Arm B - the learned reader (`--run`, default EXP-044's 240/1024
    v4-native fit) at the *same* lattice, `0.0` crossing. Both arms are scored on the same
    prepared pixels and the same `known` labels, over the held-out development rows of
    `reader_trial_read.heldout_population(trial="EXP-045")`.

``--mode timing``
    The isolated cost of ``detect_box -> anchor_lattice -> floor_snap`` per board, one warm-up
    discarded, `--repeats` measured, reported per step and per board.

Nothing is fitted, no threshold is searched, no board is excluded and no label is used by either
read. Read-only; refuses to run outside a bounded job.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402
from box_search import detect_box  # noqa: E402
from column_consensus import anchor_lattice  # noqa: E402
from floor_snap import floor_snap  # noqa: E402
from joint_layer_read import Lattice  # noqa: E402
from pixel_ceiling import cell_features, raster  # noqa: E402
from regime_cell_admission import INK_FILLED_SHARE, ink, paper_colour  # noqa: E402

TRIAL = "EXP-045"
SEED = 20261026
CELLS_PER_BOARD = 200
EXPECTED_BOARDS = 15
EXPECTED_CELLS = EXPECTED_BOARDS * CELLS_PER_BOARD
PASS_ACCURACY = 0.95


def stage_lattice(pixels, steps=None):
    """`detect_box -> anchor_lattice -> floor_snap`, optionally timed per step."""
    marks = {}
    started = time.perf_counter()
    box = detect_box(pixels)
    marks["detect_s"] = time.perf_counter() - started
    started = time.perf_counter()
    anchored = anchor_lattice(pixels, box)
    marks["anchor_s"] = time.perf_counter() - started
    started = time.perf_counter()
    snapped, _report = floor_snap(anchored)
    marks["snap_s"] = time.perf_counter() - started
    marks["total_s"] = marks["detect_s"] + marks["anchor_s"] + marks["snap_s"]
    return snapped, marks


def read_arm_a(pixels):
    """The committed deterministic read: ink against the board's own paper, locked at 0.35."""
    snapped, _ = stage_lattice(pixels)
    lattice = Lattice(snapped["origin"], snapped["u"], snapped["v"])
    features = cell_features(pixels, lattice)
    paper = paper_colour(features)
    scale = float(pixels.mean(2).std())
    values = np.array([ink(feature, paper, scale) for feature in features])
    return (values >= INK_FILLED_SHARE).astype(bool)


def read_arm_b(model, prepared, pixels, target):
    """The learned reader at the same loop-snapped stage lattice, `0.0` crossing."""
    import torch
    from tetris_vision.losses import targets_for, visible_window  # noqa: F401
    import tetris_vision.model as model_module

    snapped, _ = stage_lattice(pixels)
    width, height = prepared.padded_size
    axes = []
    for key in ("origin", "u", "v"):
        x, y = (float(value) for value in snapped[key][:2])
        axes.append([x * prepared.scale_x / width, y * prepared.scale_y / height])
    original = model_module.decode_lattice
    model_module.decode_lattice = base.force(axes)
    try:
        with torch.no_grad():
            output = model(prepared.pixels[None], prepared.valid[None])
    finally:
        model_module.decode_lattice = original
    raw = visible_window(output["final"]["occupancy"], target, "occupancy")
    return (raw.reshape(-1) >= 0.0).numpy().astype(bool)


def counts(prediction, truth, known):
    tp = int(np.sum(prediction & truth & known))
    fp = int(np.sum(prediction & ~truth & known))
    fn = int(np.sum(~prediction & truth & known))
    tn = int(np.sum(~prediction & ~truth & known))
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
            "true_negative": tn, "known_cells": int(known.sum())}


def accuracy(block):
    known = block["known_cells"]
    return (block["true_positive"] + block["true_negative"]) / known if known else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("read", "timing"), default="read")
    parser.add_argument("--run", default=str(ROOT / "runs" / "exp044-d240-fit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    require_bounded_job()

    from m2_stream_v4 import sample_case_v4

    rows = read.heldout_population(trial=TRIAL)
    cases = [sample_case_v4(row["group_index"], row["view"], row["split"], SEED, space=read.SPACE)
             for row in rows]

    if args.mode == "timing":
        per_board, samples = [], {key: [] for key in ("detect_s", "anchor_s", "snap_s", "total_s")}
        for row, case in zip(rows, cases):
            pixels = raster(case.frame.image)
            stage_lattice(pixels)  # warm-up, discarded
            runs = []
            for _ in range(args.repeats):
                _, marks = stage_lattice(pixels)
                runs.append(marks)
            median = {key: statistics.median(run[key] for run in runs) for key in samples}
            for key in samples:
                samples[key].extend(run[key] for run in runs)
            per_board.append({"case": row["name"], "client": case.record["client"],
                              "median": median,
                              "best": min(run["total_s"] for run in runs),
                              "worst": max(run["total_s"] for run in runs)})
        report = {
            "instrument": "percell95-read-stage-timing",
            "mode": "timing",
            "trial": TRIAL,
            "population": {"boards": len(rows), "held_out": sorted({r["client"] for r in rows})},
            "declared": {"repeats": args.repeats, "warm_up": 1, "device": "cpu", "threads": 1},
            "per_step": {key[0:-2]: {"median_s": statistics.median(value),
                                     "min_s": min(value), "max_s": max(value),
                                     "iqr_s": (statistics.quantiles(value, n=4)[2]
                                               - statistics.quantiles(value, n=4)[0])
                                     if len(value) >= 4 else None}
                         for key, value in samples.items()},
            "per_board": per_board,
            "per_board_total_median_s": statistics.median(entry["median"]["total_s"]
                                                          for entry in per_board),
            "status": "passed",
        }
    else:
        import torch
        from tetris_vision.losses import targets_for
        from tetris_vision.preprocess import prepare_image

        _, model = base.identity(args.run)
        model.eval()
        boards, mismatch = [], 0
        totals = {"a": {"true_positive": 0, "false_positive": 0, "false_negative": 0,
                        "true_negative": 0, "known_cells": 0},
                  "b": {"true_positive": 0, "false_positive": 0, "false_negative": 0,
                        "true_negative": 0, "known_cells": 0}}
        for row, case in zip(rows, cases):
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            truth = target["occupied"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS_PER_BOARD:
                mismatch += 1
            pixels = raster(case.frame.image)
            prediction_a = read_arm_a(pixels)
            prediction_b = read_arm_b(model, prepared, pixels, target)
            block_a, block_b = counts(prediction_a, truth, known), counts(prediction_b, truth, known)
            for name, block in (("a", block_a), ("b", block_b)):
                for key in totals[name]:
                    totals[name][key] += block[key]
            boards.append({"case": row["name"], "client": case.record["client"],
                           "known_cells": int(known.sum()),
                           "occupied_truth": int((truth & known).sum()),
                           "arm_a": block_a, "arm_a_accuracy": round(accuracy(block_a), 6),
                           "arm_a_exact": bool(block_a["false_positive"] == 0
                                               and block_a["false_negative"] == 0),
                           "arm_b": block_b, "arm_b_accuracy": round(accuracy(block_b), 6),
                           "arm_b_exact": bool(block_b["false_positive"] == 0
                                               and block_b["false_negative"] == 0),
                           "arm_a_predicted": int(prediction_a.sum())})

        report = {
            "instrument": "percell95-read",
            "mode": "read",
            "trial": TRIAL,
            "rule": "docs/PERCELL95_RULE.md",
            "rule_commit": "a1d77e3",
            "population": {"boards": len(rows), "cells": totals["a"]["known_cells"],
                           "clients": sorted({r["client"] for r in rows}),
                           "boards_with_wrong_cell_count": mismatch},
            "arms": {
                "a": {"name": "deterministic component read (ink >= 0.35 at the stage lattice)",
                      "counts": totals["a"], "accuracy": round(accuracy(totals["a"]), 6),
                      "exact_boards": sum(1 for b in boards if b["arm_a_exact"])},
                "b": {"name": "learned reader at the same lattice (0.0 crossing)",
                      "checkpoint": args.run, "counts": totals["b"],
                      "accuracy": round(accuracy(totals["b"]), 6),
                      "exact_boards": sum(1 for b in boards if b["arm_b_exact"])},
            },
            "gap_to_0.95": {"a": round(PASS_ACCURACY - accuracy(totals["a"]), 6),
                            "b": round(PASS_ACCURACY - accuracy(totals["b"]), 6)},
            "verdict": ("pass" if accuracy(totals["a"]) >= PASS_ACCURACY else "miss"),
            "threshold": PASS_ACCURACY,
            "ink_filled_share": INK_FILLED_SHARE,
            "boards": boards,
            "status": "scored",
        }
        if totals["a"]["known_cells"] != EXPECTED_CELLS or len(rows) != EXPECTED_BOARDS:
            report["status"] = "void"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report
                      if key not in ("boards", "per_board")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
