"""EXP-001b: canonical-frame residual refinement of the board quad (mechanism 2).

EXP-001's direct quad regression failed its pre-registered bar on both seeds, so its
card requires a second mechanism before learned canonicalization may be retired.
This is that mechanism: the same pilot ``ImageEncoder`` predicts a coarse quad, then
``tetris_vision.refine`` warps the capture by that quad's own cell frame and a second
encoder reads the canonical raster and corrects the corners, four times, in cell
units of the current frame.

The population, the scale and the bars are EXP-001's, unchanged and re-derived from
EXP-001's own code: 328 enumerated P1 affine cases, 326 with all four corners inside
the capture, the two cropped ``heldout_custom_same`` cases reported as coverage
failures, every error in each case's ``appearance["effective_cell"]``.  Iteration 0
of the iteration curve is this run's own coarse stage, so the refiner's attributable
gain is read from the same forward passes.

Usage (inside run_bounded.py):
    python scripts/exp001b_render_compare.py --seed 20261026 --steps 4096 \
        --output runs/exp001b-refine-s1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_model import require_bounded_job, select_device  # noqa: E402
from run_bounded import MAX_WALL_SECONDS  # noqa: E402
from exp001_corner_probe import (  # noqa: E402
    CAPTURE_SIDE, CORNER_TOLERANCE_CELLS, P1_GROUPS, P1_SCORED, P1_SEED, P1_TOTAL,
    P95_TOLERANCE_CELLS, REFERENCES, TRAIN_CASES, TRAIN_GROUPS, TRAIN_SEED,
    _group_metrics, _load_training, _p1_metadata, _training_metadata, summarize)
from m2_stream_v3 import sample_case_v3  # noqa: E402

MECHANISM = "canonical-frame residual refinement (mechanism 2)"
BAR_MEAN = CORNER_TOLERANCE_CELLS
BAR_P95 = P95_TOLERANCE_CELLS
ATTRIBUTION_MEAN_CELLS = 1.00
ATTRIBUTION_FACTOR = 0.50
ITERATIONS = 5  # coarse estimate plus four refinement steps
BASELINE_RECEIPT = ROOT / "docs/exp001-corner-probe.json"
MECHANISM_1_DECLARED = {
    20261026: {"corner_mean": 2.672281, "corner_p95": 6.573999},
    20261027: {"corner_mean": 3.391933, "corner_p95": 7.573947},
}
BASELINE_TOLERANCE = 1e-6


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mechanism_one_baseline():
    """EXP-001's committed per-seed result, verified against the declared constants."""
    data = json.loads(BASELINE_RECEIPT.read_text(encoding="utf-8"))
    baseline = {}
    for seed in data["seeds"]:
        declared = MECHANISM_1_DECLARED.get(seed["seed"])
        if declared is None:
            raise ValueError(f"unexpected EXP-001 seed {seed['seed']}")
        for key, value in declared.items():
            if not math.isclose(seed["metrics"][key], value, rel_tol=0, abs_tol=BASELINE_TOLERANCE):
                raise ValueError(
                    f"EXP-001 receipt no longer reproduces {key} {value} for seed {seed['seed']}")
        baseline[str(seed["seed"])] = {
            "corner_mean": seed["metrics"]["corner_mean"],
            "corner_p95": seed["metrics"]["corner_p95"],
            "corner_max": seed["metrics"]["corner_max"],
            "scored_cases": data["population"]["scored_cases"],
        }
    if set(baseline) != {str(seed) for seed in MECHANISM_1_DECLARED}:
        raise ValueError("EXP-001 receipt does not carry both declared seeds")
    return baseline


def reading(final, coarse):
    """The pre-registered reading of one seed's result."""
    if final["corner_mean"] <= BAR_MEAN and final["corner_p95"] <= BAR_P95:
        return "refine-passes"
    attributed = (final["corner_mean"] <= ATTRIBUTION_MEAN_CELLS and
                  final["corner_mean"] <= ATTRIBUTION_FACTOR * coarse["corner_mean"] and
                  final["corner_p95"] <= coarse["corner_p95"])
    return "refine-moves-without-clearing" if attributed else "refine-fails"


def verdict(final, coarse):
    label = reading(final, coarse)
    return {
        "mechanism": MECHANISM,
        "reading": label,
        "pass": label == "refine-passes",
        "mean_bar_cells": BAR_MEAN,
        "p95_bar_cells": BAR_P95,
        "attribution_mean_ceiling_cells": ATTRIBUTION_MEAN_CELLS,
        "attribution_factor": ATTRIBUTION_FACTOR,
        "final_mean_cells": final["corner_mean"],
        "final_p95_cells": final["corner_p95"],
        "coarse_mean_cells": coarse["corner_mean"],
        "coarse_p95_cells": coarse["corner_p95"],
        "exp002_unblocked": label == "refine-passes",
        "candidate_b_retired": label == "refine-fails",
        "further_mechanism_required": label == "refine-moves-without-clearing",
        "reason": {
            "refine-passes": "mean <= 0.25 cell and p95 <= 0.40 cell on this seed",
            "refine-moves-without-clearing": (
                "absolute bar missed, but mean <= 1.00 cell, mean <= 0.50 of the coarse "
                "stage and p95 no worse than the coarse stage"),
            "refine-fails": "absolute bar missed and the attribution conditions failed",
        }[label],
    }


def _evaluate(torch, model, population, capture_side, prepare_image, limit=0, device=None):
    cases = []
    model.eval()
    with torch.no_grad():
        for row in population:
            if limit and len(cases) >= limit:
                break
            case = sample_case_v3(row["group_index"], row["view"], row["split"], P1_SEED,
                                  max_side=capture_side)
            if case.record["sample_id"] != row["sample_id"]:
                raise RuntimeError("evaluation replay identity differs")
            prepared = prepare_image(case.frame.image, max_side=capture_side)
            if list(prepared.padded_size) != row["padded_size"]:
                raise RuntimeError("evaluation padded size differs from metadata")
            result = model(prepared.pixels[None].to(device), prepared.valid[None].to(device))
            scale = torch.tensor([row["padded_size"][0], row["padded_size"][1]],
                                 dtype=torch.float32)
            target = torch.tensor(row["target_corners_px"], dtype=torch.float32)
            predicted, errors = [], []
            for corners in result["corners"]:
                pixels = corners[0].cpu() * scale
                values = torch.linalg.vector_norm(pixels - target, dim=-1).tolist()
                predicted.append([[round(float(x), 8) for x in pair]
                                  for pair in pixels.tolist()])
                errors.append([round(float(value) / row["effective_cell_px"], 10)
                               for value in values])
            if len(predicted) != ITERATIONS:
                raise RuntimeError(f"expected {ITERATIONS} iterations, got {len(predicted)}")
            cases.append({
                "sample_id": row["sample_id"],
                "split": row["split"],
                "client": row["client"],
                "group_index": row["group_index"],
                "view": row["view"],
                "effective_cell_px": row["effective_cell_px"],
                "target_corners_px": row["target_corners_px"],
                "predicted_corners_px": predicted,
                "corner_errors_cells": errors,
                "case_mean_error_cells": [round(statistics.fmean(values), 10)
                                          for values in errors],
            })
    return cases


def _run(args):
    ceiling = require_bounded_job()
    import torch
    from tetris_vision.model import ModelConfig
    from tetris_vision.preprocess import prepare_image
    from tetris_vision.refine import (CANONICAL_MARGIN_CELLS, CANONICAL_PIXELS_PER_CELL,
                                      REFINE_LIMIT_CELLS, CanonicalRefiner,
                                      canonical_shape)

    # Declared threads come from the runner; the default of one keeps every published receipt
    # comparable. The accelerator path warns rather than refusing on the non-deterministic
    # grid-sample backward that the canonical warp needs.
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=args.device != "cpu")
    device, accelerator = select_device(args.device, torch)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    started_wall = time.time()
    baseline = mechanism_one_baseline()

    population, scored, failures, skipped_audit = _p1_metadata(
        args.eval_groups, args.capture_side)
    train_rows, train_clients = _training_metadata(args.train_groups, args.capture_side)
    train_items = _load_training(torch, ModelConfig.pilot(), args.capture_side,
                                 train_rows, prepare_image)
    visible_corners = sum(int(item["visible"].sum()) for item in train_items)
    no_visible = [item["sample_id"] for item in train_items
                  if not bool(item["visible"].any())]
    if no_visible:
        raise RuntimeError(f"training cases without a visible corner: {no_visible}")
    corner_sums = torch.zeros(4, 2)
    corner_counts = torch.zeros(4, 1)
    for item in train_items:
        corner_sums += item["target"] * item["visible"][:, None]
        corner_counts += item["visible"][:, None]
    bias = corner_sums / corner_counts.clamp_min(1)
    bias = torch.where(corner_counts > 0, bias, torch.full_like(bias, .5))
    model = CanonicalRefiner(ModelConfig.pilot(), bias).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    encoder_parameters = sum(parameter.numel() for parameter in model.encoder.parameters())
    refiner_parameters = sum(parameter.numel() for parameter in model.refiner.parameters())
    initial_path = args.output / "initial-weights.pt"
    torch.save(model.state_dict(), initial_path)
    initial_sha = _file_sha256(initial_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    order = list(range(len(train_items)))
    rng = random.Random(args.seed)
    status = "complete"
    completed = 0

    def error_in_cells(corners, target, scale, cell):
        values = torch.linalg.vector_norm((corners[0] - target) * scale, dim=-1) / cell
        return values

    with (args.output / "curve.jsonl").open("x", encoding="utf-8") as curve:
        for step in range(1, args.steps + 1):
            if (step - 1) % len(order) == 0:
                rng.shuffle(order)
            item = train_items[order[(step - 1) % len(order)]]
            pixels = item["pixels"].float()[None].to(device)
            valid = item["valid"][None].to(device)
            target = item["target"].to(device)
            visible = item["visible"].to(device)
            result = model(pixels, valid)
            scale = torch.tensor([item["padded"][0], item["padded"][1]], dtype=torch.float32,
                                 device=device)
            losses, per_iteration = [], []
            for corners in result["corners"]:
                errors = error_in_cells(corners, target, scale, item["cell"])
                masked = (errors * visible).sum() / visible.sum().clamp_min(1)
                losses.append(masked)
                per_iteration.append(float(masked.detach()))
            # The coarse estimate and every refinement step are charged equally, so the
            # coarse stage stays trained under the composite objective instead of drifting
            # to whatever makes the refiner's job easiest.
            loss = torch.stack(losses).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"nonfinite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            completed = step
            if step == 1 or step % 64 == 0 or step == args.steps:
                curve.write(json.dumps({
                    "step": step,
                    "sample_id": item["sample_id"],
                    "loss": float(loss.detach()),
                    "coarse_cells": per_iteration[0],
                    "final_cells": per_iteration[-1],
                    "iterations_cells": per_iteration,
                    "residual_cells": [round(float(value.abs().mean()), 6)
                                       for value in result["residuals"]],
                    "gradient_norm": float(norm),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }, allow_nan=False) + "\n")
                curve.flush()
            if time.monotonic() - started >= args.wall_seconds:
                status = "wall_partial"
                break

    cases = []
    if completed == args.steps:
        cases = _evaluate(torch, model, scored, args.capture_side, prepare_image,
                          args.eval_limit, device=device)
    if args.eval_limit or args.steps != 4096 or completed != args.steps:
        status = "diagnostic" if completed == args.steps else "wall_partial"
    if status == "complete" and len(cases) != P1_SCORED:
        raise RuntimeError(f"complete run scored {len(cases)} cases, expected {P1_SCORED}")

    final_path = args.output / "final-weights.pt"
    torch.save(model.state_dict(), final_path)
    final_sha = _file_sha256(final_path)
    by_iteration = {}
    metrics = None
    coarse_metrics = None
    if cases:
        by_iteration = {str(index): summarize([case["corner_errors_cells"][index]
                                               for case in cases])
                        for index in range(ITERATIONS)}
        metrics = by_iteration[str(ITERATIONS - 1)]
        coarse_metrics = by_iteration["0"]
    final_rows = [{"client": case["client"], "split": case["split"],
                   "corner_errors_cells": case["corner_errors_cells"][-1]}
                  for case in cases]
    result = {
        "format": "exp001b-render-compare/1",
        "status": status,
        "experiment": "EXP-001b",
        "mechanism": MECHANISM,
        "seed": args.seed,
        "started_unix": round(started_wall, 3),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "source_sha256": _sha256(Path(__file__).resolve()),
        "refine_source_sha256": _file_sha256(ROOT / "src" / "tetris_vision" / "refine.py"),
        "supervisor_sha256": os.environ.get("TETRIS_VISION_SUPERVISOR_SHA256"),
        "job_ceiling_bytes": ceiling,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "accelerator": accelerator,
        "capture_side": args.capture_side,
        "p1_seed": P1_SEED,
        "model": {
            "architecture": ("ImageEncoder(pilot) coarse quad + canonical-frame "
                             "ImageEncoder(pilot) residual refiner"),
            "config": {
                "widths": [16, 32, 64, 96],
                "dimension": 64,
                "heads": 4,
                "blocks": 2,
                "refinements": 2,
                "visible_rows": 20,
                "spawn_rows": 6,
                "columns": 10,
            },
            "geometry": {
                "canonical_shape": list(canonical_shape()),
                "margin_cells": CANONICAL_MARGIN_CELLS,
                "pixels_per_cell": CANONICAL_PIXELS_PER_CELL,
                "corner_residual_limit_cells": REFINE_LIMIT_CELLS,
                "refinement_steps": ITERATIONS - 1,
                "sampling": "grid_sample(bilinear, align_corners=False), zero padding",
            },
            "encoder_parameters": encoder_parameters,
            "refiner_encoder_parameters": refiner_parameters,
            "parameters": parameters,
            "initial_bias": [round(float(value), 10) for value in bias.reshape(-1).tolist()],
            "initial_weights_sha256": initial_sha,
            "final_weights_sha256": final_sha,
            "weights_path": str(final_path),
        },
        "training": {
            "split": "training",
            "seed": TRAIN_SEED,
            "cases": len(train_items),
            "clients": train_clients,
            "steps_requested": args.steps,
            "steps_completed": completed,
            "visible_corners": visible_corners,
            "cases_with_all_corners_visible": sum(
                int(all(item["visible"].tolist())) for item in train_items),
            "batch_size": 1,
            "optimizer": "AdamW(lr=1e-3, weight_decay=.01)",
            "gradient_clip": 1.0,
            "loss": ("mean over the coarse estimate and the four refinement steps of the "
                     "masked mean Euclidean corner error in effective cells"),
        },
        "population": {
            "name": "P1 audited corner-visible",
            "definition": ("development split plus audit split held-out cases; "
                           "326 with all four corners inside the valid capture"),
            "total_cases": P1_TOTAL,
            "scored_cases": P1_SCORED,
            "training_cases": TRAIN_CASES,
            "groups": P1_GROUPS,
            "development_cases": sum(1 for row in population if row["split"] == "development"),
            "audit_cases": sum(1 for row in population if row["split"] == "audit"),
            "skipped_audit_cases": skipped_audit,
            "clients": sorted({row["client"] for row in population}),
            "coverage_failures": [
                {
                    "sample_id": row["sample_id"],
                    "client": row["client"],
                    "split": row["split"],
                    "group_index": row["group_index"],
                    "view": row["view"],
                    "inside": row["visible"],
                    "inside_count": row["inside_count"],
                    "target_corners_px": row["target_corners_px"],
                    "effective_cell_px": row["effective_cell_px"],
                }
                for row in failures
            ],
        },
        "metrics": metrics,
        "metrics_coarse": coarse_metrics,
        "by_iteration": by_iteration,
        "by_client": _group_metrics(final_rows, "client") if cases else {},
        "by_split": _group_metrics(final_rows, "split") if cases else {},
        "cases": cases,
        "references": {
            "mechanism_1": {
                "metric": "mean and p95 corner error in effective cells",
                "population": "the same 326 cases, seeds 20261026 and 20261027",
                "source": "docs/exp001-corner-probe.json",
                "per_seed": baseline,
                "comparable_to_corner_error": True,
            },
            "occupancy_reads": REFERENCES,
        },
        "verdict": verdict(metrics, coarse_metrics) if metrics and coarse_metrics else None,
        "claim": ("A complete run is a canonical-frame refinement test on 326 P1 cases. "
                  "No occupancy, type, reader or real-image accuracy is claimed."),
    }
    if status != "complete":
        result["verdict"] = None
    args.output.joinpath("result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": args.seed, "status": status, "steps": completed,
        "scored_cases": len(cases), "metrics": metrics, "coarse": coarse_metrics,
        "verdict": result["verdict"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--train-groups", type=int, default=TRAIN_GROUPS)
    parser.add_argument("--eval-groups", type=int, default=P1_GROUPS)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--wall-seconds", type=float, default=3300)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="torch device; cpu is the published default (docs/COMPUTE.md)")
    args = parser.parse_args()
    if not 1 <= args.steps <= 4096:
        parser.error("steps 1..4096 required")
    if not 1 <= args.train_groups <= 96 or not 1 <= args.eval_groups <= 96:
        parser.error("group counts 1..96 required")
    if not 64 <= args.capture_side <= 1536:
        parser.error("capture side 64..1536 required")
    if not 0 <= args.eval_limit <= P1_SCORED:
        parser.error("eval limit 0..326 required")
    # Any budget the engine's policy cap allows; the old 3,500 s bound was an artefact of the
    # one-hour wall cap (docs/COMPUTE.md).
    if not math.isfinite(args.wall_seconds) or not 0 < args.wall_seconds <= MAX_WALL_SECONDS:
        parser.error(f"wall seconds in (0, {MAX_WALL_SECONDS}] required")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    _run(args)


if __name__ == "__main__":
    main()
