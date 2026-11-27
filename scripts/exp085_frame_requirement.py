"""EXP-085: the frame requirement, re-issued - the whole basis is interpolated.

EXP-084 held the lattice basis at the stage's and moved only the origin, then required its endpoint to
reproduce the granted lattice's exact rate. Those are different samplings whenever the basis differs, so
its control could not pass (V-312) and its report is void. This pass moves **origin, `u` and `v`**
together along the straight line from the deterministic stage's estimate to the truth, so the endpoint
*is* the granted lattice by construction and the reproduction control is meaningful.

The read is EXP-083's `A158N`, refit identically from the same features, seed and step count. Displacement
is measured in cell units as the mean distance of the `200` cell centres from their truth centres.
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

STEPS = 9          # t = 0, 1/8, ..., 1
CENSUS_GROUPS = 200
FIT_GROUPS = 64
EXACT_GATE = 0.95
CELLS = channel.CELLS


def centres(lattice):
    rows = (np.arange(CELLS) // 10)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % 10)[:, None].astype(np.float64)
    a, b = columns + 0.5, rows + 0.5
    return np.concatenate([lattice.origin[None, :] + a * lattice.u[None, :] + b * lattice.v[None, :]],
                          axis=0)


def displacement(lattice, truth, unit):
    return float(np.linalg.norm(centres(lattice) - centres(truth), axis=1).mean() / unit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", default=str(ROOT / "runs" / "exp083" / "report-r1.json"))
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
    if reference.get("status") != "scored":
        raise SystemExit("the EXP-083 reference is not a scored pass")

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

    rows = []
    for case, target, known in boards:
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        stage = channel.stage_lattice_for(pixels)
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        labels = target["occupied"].reshape(-1).numpy().astype(bool)
        steps = []
        for index in range(STEPS):
            fraction = index / (STEPS - 1)
            lattice = channel.Lattice(stage.origin + fraction * (truth.origin - stage.origin),
                                      stage.u + fraction * (truth.u - stage.u),
                                      stage.v + fraction * (truth.v - stage.v))
            logits = channel.apply_mlp(model, channel.rich_features(pixels, lattice))
            block = channel.counts(logits, labels, known)
            steps.append({"fraction": round(fraction, 6),
                          "displacement": round(displacement(lattice, truth, unit), 6),
                          "error": round(channel.error_rate(block), 6),
                          "exact": bool(np.array_equal((logits > 0.0)[known], labels[known]))})
        rows.append({"client": case.record.get("client"),
                     "case": case.record.get("sample_id") or case.record.get("name"),
                     "stage_displacement": steps[0]["displacement"], "steps": steps})

    granted_exact = sum(1 for row in rows if row["steps"][-1]["exact"])
    expected = reference["census"]["granted"]["A158N"]["exact_boards"]
    reproduced = granted_exact == expected and len(rows) == reference["census"]["boards"]

    curve = [{"fraction": round(index / (STEPS - 1), 6),
              "mean_displacement": round(float(np.mean([row["steps"][index]["displacement"]
                                                       for row in rows])), 6),
              "exact_boards": exact,
              "boards": len(rows),
              "exact_rate": round(exact / len(rows), 6),
              "mean_error": round(float(np.mean([row["steps"][index]["error"] for row in rows])), 6)}
             for index in range(STEPS)
             for exact in [sum(1 for row in rows if row["steps"][index]["exact"])]]

    crossings = []
    for row in rows:
        if not row["steps"][-1]["exact"]:
            continue
        crossings.append(next(step["displacement"] for step in row["steps"] if step["exact"]))
    d_95 = float(np.percentile(crossings, 95)) if crossings else None
    qualified = [row for row in curve if row["exact_rate"] >= EXACT_GATE]
    best = max(curve, key=lambda row: (row["exact_rate"], -row["mean_displacement"]))
    verdict = ("control-diverges" if not reproduced
               else "unreached" if not qualified
               else "frame-requirement-measured")

    stage = [row["stage_displacement"] for row in rows]
    report = {
        "instrument": "exp085-frame-requirement", "card": "EXP-085", "card_commit": "6c6d182",
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"steps": STEPS, "census_groups": CENSUS_GROUPS, "fit_groups": FIT_GROUPS,
                     "exact_gate": EXACT_GATE,
                     "interpolation": "origin, u and v moved together; t = 1 is the granted lattice",
                     "displacement": "mean cell-centre distance from truth, in cell units"},
        "fit": fit_summary,
        "control": {"granted_exact": granted_exact, "expected": expected, "boards": len(rows),
                    "reproduced": reproduced},
        "curve": curve,
        "stage_displacement": {"mean": round(float(np.mean(stage)), 6),
                               "median": round(float(np.median(stage)), 6),
                               "p95": round(float(np.percentile(stage, 95)), 6),
                               "min": round(float(np.min(stage)), 6),
                               "max": round(float(np.max(stage)), 6)},
        "crossings": {"boards": len(crossings),
                      "d_95": None if d_95 is None else round(d_95, 6),
                      "median": round(float(np.median(crossings)), 6) if crossings else None},
        "decision": {"verdict": verdict, "d_95": None if d_95 is None else round(d_95, 6),
                     "best_rate": best["exact_rate"], "best_displacement": best["mean_displacement"]},
        "by_client": {client: {
            "boards": len(group),
            "stage_displacement_median": round(float(np.median(
                [row["stage_displacement"] for row in group])), 6),
            "exact_at_truth": sum(1 for row in group if row["steps"][-1]["exact"]),
            "exact_at_stage": sum(1 for row in group if row["steps"][0]["exact"])}
            for client in sorted({row["client"] for row in rows})
            for group in [[row for row in rows if row["client"] == client]]},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "d_95": report["crossings"]["d_95"],
                      "granted_exact": f"{granted_exact}/{len(rows)}",
                      "stage_displacement": report["stage_displacement"],
                      "curve": [(row["mean_displacement"], row["exact_rate"]) for row in curve],
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
