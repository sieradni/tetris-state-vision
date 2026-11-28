"""EXP-090: where the frame's error lives - translation, pitch, or neither.

EXP-085 priced the frame at `d_95 = 0.064` cells and left it as the largest term. This pass does not
improve the stage and does not propose a refiner: it decomposes the stage's displacement into the two
factors the read can feel separately, so the next frame card is admitted on a measurement rather than
on the shape of a mean.

The read is EXP-083's `A158N` (the `158`-value statistic through a `158 -> 64 -> 1` GELU net), refit
identically on the `192`-board training split at the granted lattice. Six lattices per board mix the
stage's and the truth's three vectors:

- `stage`     stage origin, stage `u`, stage `v`;
- `origin_x`  truth `origin.x` only;
- `origin_y`  truth `origin.y` only;
- `origin`    truth origin, stage basis;
- `basis`     stage origin, truth `u`, `v`;
- `granted`   truth (the control, `301` of `446`).

Exact boards are the currency; displacement is the mean cell-centre distance from the truth in cell
units, the same statistic EXP-085 reports.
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
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

CENSUS_GROUPS = 200
FIT_GROUPS = 64
CELLS = channel.CELLS
GAP_FLOOR = 0.50
CONTROL_TOLERANCE = 1e-6
ARMS = ("stage", "origin_x", "origin_y", "origin", "basis", "granted")


def centres(lattice):
    rows = (np.arange(CELLS) // 10)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % 10)[:, None].astype(np.float64)
    a, b = columns + 0.5, rows + 0.5
    return lattice.origin[None, :] + a * lattice.u[None, :] + b * lattice.v[None, :]


def displacement(lattice, truth, unit):
    return float(np.linalg.norm(centres(lattice) - centres(truth), axis=1).mean() / unit)


def band_offsets(lattice, truth, unit):
    """Mean offset vector of each band, in cells: a translation is flat, a pitch error ramps."""
    difference = centres(lattice) - centres(truth)
    rows = np.arange(CELLS) // 10
    vertical = [round(float(np.linalg.norm(difference[(rows >= start) & (rows < start + 5)].mean(0))
                             / unit), 6)
                for start in range(0, 20, 5)]
    columns = np.arange(CELLS) % 10
    horizontal = [round(float(np.linalg.norm(difference[columns < 5].mean(0) / unit)), 6),
                  round(float(np.linalg.norm(difference[columns >= 5].mean(0) / unit)), 6)]
    return {"row_bands": vertical, "column_bands": horizontal}


def basis_report(stage, truth):
    """Pitch ratios, the `u`-to-`v` angle difference, and the origin offset in truth cells."""
    stage_u, stage_v = float(np.linalg.norm(stage.u)), float(np.linalg.norm(stage.v))
    truth_u, truth_v = float(np.linalg.norm(truth.u)), float(np.linalg.norm(truth.v))
    stage_angle = np.degrees(np.arccos(np.clip(float(np.dot(stage.u, stage.v))
                                               / (stage_u * stage_v), -1.0, 1.0)))
    truth_angle = np.degrees(np.arccos(np.clip(float(np.dot(truth.u, truth.v))
                                               / (truth_u * truth_v), -1.0, 1.0)))
    try:
        offset = np.linalg.solve(np.stack([truth.u, truth.v], axis=1), truth.origin - stage.origin)
    except np.linalg.LinAlgError:
        offset = np.array([np.nan, np.nan])
    return {"pitch_ratio_u": round(stage_u / truth_u - 1.0, 6),
            "pitch_ratio_v": round(stage_v / truth_v - 1.0, 6),
            "angle_error_deg": round(float(stage_angle - truth_angle), 6),
            "origin_offset_u_cells": round(float(offset[0]), 6),
            "origin_offset_v_cells": round(float(offset[1]), 6)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--reference", default=str(ROOT / "docs" / "exp085-frame-requirement-r1.json"))
    args = parser.parse_args(argv)
    require_bounded_job()

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    started = time.monotonic()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    if reference.get("status") != "scored" or not reference["control"]["reproduced"]:
        raise SystemExit("the EXP-085 reference is not a reproduced scored pass")
    expected = {"granted": int(reference["control"]["expected"]),
                "stage": int(reference["curve"][0]["exact_boards"]),
                "boards": int(reference["control"]["boards"])}
    expected.update({key: float(value) for key, value in reference["stage_displacement"].items()})

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    fit_rich, fit_labels = [], []
    for group in list(read._split_groups("training"))[:FIT_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            fit_rich.append(channel.rich_features(pixels, lattice)[known])
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_rich, fit_labels = np.vstack(fit_rich), np.concatenate(fit_labels)
    model = channel.fit_mlp(fit_rich, fit_labels)
    fit_summary = {"boards": len(fit_rich) // CELLS, "cells": int(len(fit_labels)),
                   "prevalence": round(float(fit_labels.mean()), 6)}

    boards = []
    for group in list(read._split_groups("development"))[:CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "development")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            boards.append((case, target, known))

    rows, blocks = [], {arm: [] for arm in ARMS}
    for case, target, known in boards:
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        stage = channel.stage_lattice_for(pixels)
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        labels = target["occupied"].reshape(-1).numpy().astype(bool)
        lattices = {
            "stage": channel.Lattice(stage.origin, stage.u, stage.v),
            "origin_x": channel.Lattice([truth.origin[0], stage.origin[1]], stage.u, stage.v),
            "origin_y": channel.Lattice([stage.origin[0], truth.origin[1]], stage.u, stage.v),
            "origin": channel.Lattice(truth.origin, stage.u, stage.v),
            "basis": channel.Lattice(stage.origin, truth.u, truth.v),
            "granted": channel.Lattice(truth.origin, truth.u, truth.v),
        }
        row = {"client": case.record.get("client"),
               "case": case.record.get("sample_id") or case.record.get("name"),
               "stage_displacement": round(displacement(lattices["stage"], truth, unit), 6),
               **basis_report(stage, truth), **band_offsets(lattices["stage"], truth, unit),
               "arms": {}}
        for arm in ARMS:
            logits = channel.apply_mlp(model, channel.rich_features(pixels, lattices[arm]))
            block = channel.counts(logits, labels, known)
            blocks[arm].append(block)
            row["arms"][arm] = {
                "exact": bool(np.array_equal((logits > 0.0)[known], labels[known])),
                "displacement": round(displacement(lattices[arm], truth, unit), 6)}
        rows.append(row)

    def summary(arm):
        pooled = channel.pool(blocks[arm])
        groups = {}
        for index, row in enumerate(rows):
            groups.setdefault(row["client"], []).append(index)
        exact = sum(1 for row in rows if row["arms"][arm]["exact"])
        return {"exact_boards": exact, "boards": len(rows),
                "exact_rate": round(exact / len(rows), 6),
                "error": round(channel.error_rate(pooled), 6),
                "mean_displacement": round(float(np.mean([row["arms"][arm]["displacement"]
                                                         for row in rows])), 6),
                "cells": pooled["known_cells"],
                "by_client": {client: {
                    "boards": len(group),
                    "exact_boards": sum(1 for index in group if rows[index]["arms"][arm]["exact"]),
                    "error": round(channel.error_rate(channel.pool(
                        [blocks[arm][index] for index in group])), 6)}
                    for client, group in sorted(groups.items())}}

    arms = {arm: summary(arm) for arm in ARMS}
    stage_stats = {"mean": round(float(np.mean([row["stage_displacement"] for row in rows])), 6),
                   "median": round(float(np.median([row["stage_displacement"] for row in rows])), 6),
                   "p95": round(float(np.percentile([row["stage_displacement"] for row in rows], 95)), 6)}

    reproduced = (arms["granted"]["exact_boards"] == expected["granted"]
                  and arms["stage"]["exact_boards"] == expected["stage"]
                  and len(rows) == expected["boards"]
                  and all(abs(stage_stats[key] - expected[key]) <= CONTROL_TOLERANCE
                          for key in ("mean", "median", "p95")))
    gap = expected["granted"] - expected["stage"]
    share = {arm: round((arms[arm]["exact_boards"] - expected["stage"]) / gap, 6)
             for arm in ("origin_x", "origin_y", "origin", "basis")}
    if not reproduced:
        verdict = "control-diverges"
    elif share["origin"] >= GAP_FLOOR and share["origin"] >= share["basis"]:
        verdict = "translation-carries"
    elif share["basis"] >= GAP_FLOOR and share["basis"] > share["origin"]:
        verdict = "basis-carries"
    else:
        verdict = "coupled"

    report = {
        "instrument": "exp090-frame-decomposition", "card": "EXP-090",
        "card_commit": args.card_commit, "seed": channel.SEED, "space": read.SPACE,
        "declared": {"census_groups": CENSUS_GROUPS, "fit_groups": FIT_GROUPS,
                     "arms": list(ARMS), "gap_floor": GAP_FLOOR,
                     "currency": "exact boards of 446",
                     "displacement": "mean cell-centre distance from truth, in cell units"},
        "fit": fit_summary,
        "control": {"reproduced": bool(reproduced), "expected": expected,
                    "measured": {"granted": arms["granted"]["exact_boards"],
                                 "stage": arms["stage"]["exact_boards"], **stage_stats},
                    "tolerance": CONTROL_TOLERANCE},
        "arms": arms,
        "shares": {**share, "gap_boards": gap, "stage": expected["stage"],
                   "granted": expected["granted"]},
        "decision": {"verdict": verdict, "share_origin": share["origin"],
                     "share_basis": share["basis"], "gap_floor": GAP_FLOOR},
        "boards": rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict,
                      "exact": {arm: arms[arm]["exact_boards"] for arm in ARMS},
                      "error": {arm: arms[arm]["error"] for arm in ARMS},
                      "mean_displacement": {arm: arms[arm]["mean_displacement"] for arm in ARMS},
                      "shares": share, "gap": gap, "control": report["control"],
                      "stage_stats": stage_stats, "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
