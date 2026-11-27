"""EXP-084: how close must the frame be before the pixel read passes the release bar?

EXP-083 measured the pixel channel at the granted frame and at the deterministic stage's frame, and
the difference was the whole story: exact on most boards when the frame is right, almost none when it
is the stage's. This pass prices the distance. For each census board the lattice **origin** is
interpolated along the straight line from the stage's estimate to the truth in eight steps, the basis
held at the stage's, and the same read is re-evaluated at each step. Nothing is refitted per step and
no statistic changes; only the sampling moves.

The read is EXP-083's `A158N`, refit identically from the same features, seed and step count, and the
refit is accepted only if its granted-frame exact rate reproduces EXP-083's census rate on the same
boards. That reproduction is the control: it proves this pass is reading the same instrument and not a
new one.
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


def cell_size(lattice):
    return 0.5 * (float(np.abs(lattice.u).max()) + float(np.abs(lattice.v).max()))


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
            fit_rich.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known])
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_rich, fit_labels = np.vstack(fit_rich), np.concatenate(fit_labels)
    model = channel.fit_mlp(fit_rich, fit_labels)

    boards = []
    for group in list(read._split_groups("development"))[:CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "development")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            boards.append((case, target, known))

    rows, stage_distances = [], []
    for case, target, known in boards:
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        stage = channel.stage_lattice_for(pixels)
        unit = cell_size(truth)
        offset = truth.origin - stage.origin
        distance = float(np.linalg.norm(offset)) / unit
        stage_distances.append(distance)
        labels = target["occupied"].reshape(-1).numpy().astype(bool)
        steps = []
        for index in range(STEPS):
            fraction = index / (STEPS - 1)
            lattice = channel.Lattice(stage.origin + fraction * offset, stage.u, stage.v)
            logits = channel.apply_mlp(model, channel.rich_features(pixels, lattice))
            block = channel.counts(logits, labels, known)
            steps.append({"fraction": round(fraction, 6),
                          "displacement": round((1.0 - fraction) * distance, 6),
                          "error": round(channel.error_rate(block), 6),
                          "exact": bool(np.array_equal((logits > 0.0)[known], labels[known]))})
        rows.append({"client": case.record.get("client"),
                     "case": case.record.get("sample_id") or case.record.get("name"),
                     "stage_displacement": round(distance, 6), "steps": steps})

    granted_exact = sum(1 for row in rows if row["steps"][-1]["exact"])
    stage_exact = sum(1 for row in rows if row["steps"][0]["exact"])
    expected = reference["census"]["granted"]["A158N"]["exact_boards"]
    reproduced = granted_exact == expected and len(rows) == reference["census"]["boards"]

    curve = []
    for index in range(STEPS):
        exact = sum(1 for row in rows if row["steps"][index]["exact"])
        curve.append({"fraction": round(index / (STEPS - 1), 6),
                      "mean_displacement": round(
                          float(np.mean([row["steps"][index]["displacement"] for row in rows])), 6),
                      "exact_boards": exact, "boards": len(rows),
                      "exact_rate": round(exact / len(rows), 6),
                      "mean_error": round(float(np.mean([row["steps"][index]["error"]
                                                         for row in rows])), 6)})

    crossings = []
    for row in rows:
        if not row["steps"][-1]["exact"]:
            continue
        reached = next(step for step in row["steps"] if step["exact"])
        crossings.append(reached["displacement"])
    d_95 = float(np.percentile(crossings, 95)) if crossings else None
    qualified = [rate for rate in curve if rate["exact_rate"] >= EXACT_GATE]
    best = max(curve, key=lambda row: (row["exact_rate"], row["mean_displacement"]))

    if not reproduced:
        verdict = "control-diverges"
    elif not qualified:
        verdict = "unreached"
    else:
        verdict = "frame-requirement-measured"

    report = {
        "instrument": "exp084-frame-requirement", "card": "EXP-084", "card_commit": "034917a",
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"steps": STEPS, "census_groups": CENSUS_GROUPS, "fit_groups": FIT_GROUPS,
                     "exact_gate": EXACT_GATE, "interpolation": "origin only, basis held at the stage's"},
        "control": {"granted_exact": granted_exact, "expected": expected,
                    "boards": len(rows), "reproduced": reproduced},
        "curve": curve,
        "stage_displacement": {"mean": round(float(np.mean(stage_distances)), 6),
                               "median": round(float(np.median(stage_distances)), 6),
                               "p95": round(float(np.percentile(stage_distances, 95)), 6),
                               "min": round(float(np.min(stage_distances)), 6),
                               "max": round(float(np.max(stage_distances)), 6)},
        "exact_at_stage": stage_exact,
        "crossings": {"boards": len(crossings), "d_95": None if d_95 is None else round(d_95, 6),
                      "median": round(float(np.median(crossings)), 6) if crossings else None},
        "decision": {"verdict": verdict, "d_95": None if d_95 is None else round(d_95, 6),
                     "best_rate": best["exact_rate"], "best_displacement": best["mean_displacement"]},
        "by_client": {},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    for client in sorted({row["client"] for row in rows}):
        group = [row for row in rows if row["client"] == client]
        report["by_client"][client] = {
            "boards": len(group),
            "stage_displacement_median": round(float(np.median(
                [row["stage_displacement"] for row in group])), 6),
            "exact_at_truth": sum(1 for row in group if row["steps"][-1]["exact"]),
            "exact_at_stage": sum(1 for row in group if row["steps"][0]["exact"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "d_95": report["crossings"]["d_95"],
                      "granted_exact": f"{granted_exact}/{len(rows)}",
                      "stage_exact": f"{stage_exact}/{len(rows)}",
                      "stage_displacement_median": report["stage_displacement"]["median"],
                      "curve": [(row["mean_displacement"], row["exact_rate"]) for row in curve],
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
