"""EXP-001: can the existing stem learn the well's four corners on unseen clients?

The probe is deliberately narrow.  It uses the existing ``ImageEncoder`` stem in its
declared pilot configuration (16/32/64/96 channels, dimension 64) and adds one linear
8-number corner head on the board token.  It trains only on synthetic corner targets
from the 12 training clients.  No occupancy, type, detector, edge, threshold or inset
rule is trained or used.

Evaluation is the fixed P1 population audited in ``docs/CORNER_AUDIT.md``: 288
development cases plus 40 audit-held-out cases, all from the three development
clients.  The 326 cases with all four corners inside the valid capture are scored;
the two cropped ``heldout_custom_same`` cases are reported as coverage failures.

Every corner error is a Euclidean pixel error divided by the case's
``appearance["effective_cell"]``, the same scale the audit used.  The primary summary
is over the four corner errors of every scored case (1,304 values at full P1).

Usage (inside run_bounded.py):
    python scripts/exp001_corner_probe.py --seed 20261026 --steps 4096 \
        --output runs/exp001-corner-probe-s1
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
from tetris_vision.clients import sample_client  # noqa: E402
from m2_stream_v3 import sample_case_v3  # noqa: E402

P1_SEED = 20261026
TRAIN_SEED = 20261026
P1_GROUPS = 96
TRAIN_GROUPS = 96
CAPTURE_SIDE = 512
CORNER_TOLERANCE_CELLS = 0.25
P95_TOLERANCE_CELLS = 0.40
P1_TOTAL = 328
P1_SCORED = 326
TRAIN_CASES = 288

REFERENCES = {
    "fixed_read_true_lattice": {
        "value": 0.974763,
        "metric": "occupancy F1 at the fixed 0.0 boundary",
        "population": "2,986 matched cells over 28 boards",
        "source": "docs/REVIEW_NUMBERS.md",
        "comparable_to_corner_error": False,
    },
    "fixed_read_predicted_lattice": {
        "value": 0.037152,
        "metric": "occupancy F1 at the fixed 0.0 boundary",
        "population": "same 2,986 cells, predicted lattice",
        "source": "docs/REVIEW_NUMBERS.md",
        "comparable_to_corner_error": False,
    },
    "learned_head_own_lattice": {
        "value": 0.439024,
        "metric": "occupancy F1 at the fixed 0.0 boundary",
        "population": "same 2,986 cells, learned head's own lattice",
        "source": "docs/REVIEW_NUMBERS.md",
        "comparable_to_corner_error": False,
    },
    "m55_hand_geometry": {
        "value": 0.329300,
        "metric": "mean consensus-vs-target displacement in cells",
        "population": "28 training boards; 2/28 over 0.25",
        "source": "docs/M55_COLUMN_CONSENSUS.md",
        "comparable_to_corner_error": False,
    },
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _corners(lattice):
    """The four board corners in the lattice's own pixel coordinates."""
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    return [
        (ox, oy),
        (ox + 10.0 * ux, oy + 10.0 * uy),
        (ox + 20.0 * vx, oy + 20.0 * vy),
        (ox + 10.0 * ux + 20.0 * vx, oy + 10.0 * uy + 20.0 * vy),
    ]


def _prepared_geometry(width, height, capture_side):
    """The resize/padding geometry ``prepare_image`` will use, in pure Python."""
    scale = min(1.0, capture_side / max(width, height))
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    padded_width = math.ceil(resized_width / 16) * 16
    padded_height = math.ceil(resized_height / 16) * 16
    return scale, resized_width, resized_height, padded_width, padded_height


def target_metadata(case, capture_side):
    """Target corners in prepared padded pixels, their normalized form, and visibility."""
    state = case.frame.state
    if state.board is None or state.board.lattice is None:
        raise ValueError("EXP-001 requires an affine board lattice")
    width, height = case.frame.image.size
    scale, resized_width, resized_height, padded_width, padded_height = _prepared_geometry(
        width, height, capture_side)
    corners = _corners(state.board.lattice)
    pixels = [(x * resized_width / width, y * resized_height / height) for x, y in corners]
    normalized = [(x / padded_width, y / padded_height) for x, y in pixels]
    visible = [bool(0.0 <= x < resized_width and 0.0 <= y < resized_height)
               for x, y in pixels]
    cell = float(case.record["appearance"]["effective_cell"])
    if not math.isfinite(cell) or cell <= 0:
        raise ValueError("invalid effective cell size")
    return {
        "sample_id": case.record["sample_id"],
        "split": case.record["split"],
        "client": case.record["client"],
        "group_index": case.record["group_index"],
        "view": case.record["view"],
        "effective_cell_px": cell,
        "resized_size": [resized_width, resized_height],
        "padded_size": [padded_width, padded_height],
        "target_corners_px": [[round(x, 8), round(y, 8)] for x, y in pixels],
        "target_corners_normalized": [[round(x, 10), round(y, 10)] for x, y in normalized],
        "visible": visible,
        "inside_count": sum(visible),
        "all_visible": all(visible),
    }


def _p1_metadata(groups=P1_GROUPS, capture_side=CAPTURE_SIDE):
    rows, skipped = [], 0
    for split in ("development", "audit"):
        for group_index in range(groups):
            for view in range(3):
                client = sample_client(group_index, view, split)
                if split == "audit" and not client.held_out:
                    skipped += 1
                    continue
                case = sample_case_v3(group_index, view, split, P1_SEED,
                                      max_side=capture_side)
                rows.append(target_metadata(case, capture_side))
    if len(rows) != P1_TOTAL:
        raise RuntimeError(f"P1 population changed: {len(rows)} != {P1_TOTAL}")
    scored = [row for row in rows if row["all_visible"]]
    failures = [row for row in rows if not row["all_visible"]]
    if len(scored) != P1_SCORED or len(failures) != 2:
        raise RuntimeError(f"P1 coverage changed: {len(scored)} scored, {len(failures)} failures")
    return rows, scored, failures, skipped


def _training_metadata(groups=TRAIN_GROUPS, capture_side=CAPTURE_SIDE):
    rows = []
    for group_index in range(groups):
        for view in range(3):
            case = sample_case_v3(group_index, view, "training", TRAIN_SEED,
                                  max_side=capture_side)
            rows.append(target_metadata(case, capture_side))
    if len(rows) != TRAIN_CASES:
        raise RuntimeError(f"training population changed: {len(rows)} != {TRAIN_CASES}")
    clients = sorted({row["client"] for row in rows})
    if len(clients) != 12:
        raise RuntimeError(f"expected 12 training clients, got {len(clients)}")
    return rows, clients


def percentile(values, q):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    position = (len(values) - 1) * q / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(errors_by_case):
    errors = [float(error) for case_errors in errors_by_case for error in case_errors]
    case_means = [sum(case_errors) / len(case_errors) for case_errors in errors_by_case]
    return {
        "corner_mean": statistics.fmean(errors),
        "corner_p95": percentile(errors, 95),
        "corner_max": max(errors),
        "case_mean": statistics.fmean(case_means),
        "case_p95": percentile(case_means, 95),
        "case_max": max(case_means),
        "corner_count": len(errors),
        "case_count": len(case_means),
    }


def _group_metrics(cases, key):
    groups = {}
    for case in cases:
        groups.setdefault(case[key], []).append(case["corner_errors_cells"])
    return {name: summarize(values) for name, values in sorted(groups.items())}


def _build_model(torch, config, bias):
    from torch import nn
    from tetris_vision.model import ImageEncoder, spatial_encoding

    class CornerProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.encoder = ImageEncoder(config)
            self.board_query = nn.Parameter(torch.randn(1, 1, config.dimension) * .02)
            self.board_reader = nn.MultiheadAttention(
                config.dimension, config.heads, batch_first=True)
            self.corner_head = nn.Linear(config.dimension, 8)
            with torch.no_grad():
                self.corner_head.bias.copy_(bias.reshape(-1))
            self.corner_head.weight.data.normal_(0.0, 0.02)

        def forward(self, pixels, valid):
            _, coarse, context_valid, _ = self.encoder(pixels, valid)
            context = coarse.flatten(2).transpose(1, 2)
            context = context + spatial_encoding(
                coarse.shape[-2], coarse.shape[-1], self.config.dimension,
                pixels.device, pixels.dtype)
            board = self.board_reader(
                self.board_query.expand(pixels.shape[0], -1, -1),
                context, context, key_padding_mask=~context_valid.flatten(1),
                need_weights=False)[0]
            return self.corner_head(board[:, 0]).reshape(pixels.shape[0], 4, 2)

    return CornerProbe()


def _load_training(torch, config, capture_side, rows, prepare_image):
    items = []
    for row in rows:
        case = sample_case_v3(row["group_index"], row["view"], "training", TRAIN_SEED,
                              max_side=capture_side)
        if case.record["sample_id"] != row["sample_id"]:
            raise RuntimeError("training replay identity differs")
        prepared = prepare_image(case.frame.image, max_side=capture_side)
        if list(prepared.padded_size) != row["padded_size"]:
            raise RuntimeError("training padded size differs from metadata")
        target_pixels = torch.tensor(row["target_corners_px"], dtype=torch.float32)
        scale = torch.tensor([row["padded_size"][0], row["padded_size"][1]],
                             dtype=torch.float32)
        expected_pixels = torch.tensor(row["target_corners_normalized"],
                                        dtype=torch.float32) * scale
        # The stored normalized coordinates are rounded to 10 decimals; float32 at
        # 500 px has a ~3e-5-pixel representation step, so this is a consistency
        # check, not a metric-tolerance check.
        if not torch.allclose(target_pixels, expected_pixels, atol=1e-3, rtol=0):
            raise RuntimeError("training corner normalization differs")
        items.append({
            "sample_id": row["sample_id"],
            "pixels": prepared.pixels.half(),
            "valid": prepared.valid,
            "target": torch.tensor(row["target_corners_normalized"], dtype=torch.float32),
            "visible": torch.tensor(row["visible"], dtype=torch.bool),
            "cell": row["effective_cell_px"],
            "padded": row["padded_size"],
            "client": row["client"],
        })
    return items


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
            prediction = model(prepared.pixels[None].to(device),
                               prepared.valid[None].to(device))[0].cpu()
            target = torch.tensor(row["target_corners_px"], dtype=torch.float32)
            prediction_pixels = prediction * torch.tensor(
                [row["padded_size"][0], row["padded_size"][1]], dtype=torch.float32)
            errors = torch.linalg.vector_norm(
                prediction_pixels - target, dim=-1).tolist()
            errors = [float(error) / row["effective_cell_px"] for error in errors]
            cases.append({
                "sample_id": row["sample_id"],
                "split": row["split"],
                "client": row["client"],
                "group_index": row["group_index"],
                "view": row["view"],
                "effective_cell_px": row["effective_cell_px"],
                "target_corners_px": row["target_corners_px"],
                "predicted_corners_px": [[round(float(x), 8), round(float(y), 8)]
                                          for x, y in prediction_pixels.tolist()],
                "corner_errors_cells": [round(error, 10) for error in errors],
                "case_mean_error_cells": round(statistics.fmean(errors), 10),
            })
    return cases


def _verdict(metrics):
    passed = (metrics["corner_mean"] <= CORNER_TOLERANCE_CELLS and
              metrics["corner_p95"] <= P95_TOLERANCE_CELLS)
    return {
        "mechanism": "direct quad regression (mechanism 1)",
        "pass": passed,
        "mean_bar_cells": CORNER_TOLERANCE_CELLS,
        "p95_bar_cells": P95_TOLERANCE_CELLS,
        "exp002_unblocked": passed,
        "second_mechanism_required": not passed,
        "reason": ("mean corner error <= 0.25 cell and p95 <= 0.40 cell"
                   if passed else
                   "mean corner error > 0.25 cell or p95 > 0.40 cell on this seed"),
    }


def _run(args):
    ceiling = require_bounded_job()
    import torch
    from tetris_vision.model import ModelConfig
    from tetris_vision.preprocess import prepare_image

    # The thread count is the runner's declared `--threads`, so a receipt's timing claim and the
    # policy that produced it cannot disagree. The default of one is unchanged.
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    # CPU keeps the strict determinism every published receipt was produced under. The accelerator
    # path warns instead: grid/photometric kernels have no deterministic backward, and strict mode
    # would refuse the run rather than report it.
    torch.use_deterministic_algorithms(True, warn_only=args.device != "cpu")
    device, accelerator = select_device(args.device, torch)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    started_wall = time.time()

    population, scored, failures, skipped_audit = _p1_metadata(
        args.eval_groups, args.capture_side)
    train_rows, train_clients = _training_metadata(
        args.train_groups, args.capture_side)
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
    model = _build_model(torch, ModelConfig.pilot(), bias).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    encoder_parameters = sum(parameter.numel() for parameter in model.encoder.parameters())
    initial_path = args.output / "initial-weights.pt"
    torch.save(model.state_dict(), initial_path)
    initial_sha = _file_sha256(initial_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    order = list(range(len(train_items)))
    rng = random.Random(args.seed)
    status = "complete"
    completed = 0
    with (args.output / "curve.jsonl").open("x", encoding="utf-8") as curve:
        for step in range(1, args.steps + 1):
            if (step - 1) % len(order) == 0:
                rng.shuffle(order)
            item = train_items[order[(step - 1) % len(order)]]
            pixels = item["pixels"].float()[None].to(device)
            valid = item["valid"][None].to(device)
            target = item["target"][None].to(device)
            visible = item["visible"][None].to(device)
            prediction = model(pixels, valid)
            scale = torch.tensor([item["padded"][0], item["padded"][1]],
                                 dtype=torch.float32, device=device)
            errors = torch.linalg.vector_norm(
                (prediction - target) * scale, dim=-1) / item["cell"]
            loss = (errors * visible).sum() / visible.sum().clamp_min(1)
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
    metrics = summarize([case["corner_errors_cells"] for case in cases]) if cases else None
    if args.eval_limit or args.steps != 4096:
        status = "diagnostic" if completed == args.steps else "wall_partial"
    if completed != args.steps:
        status = "wall_partial"
    if status == "complete" and len(cases) != P1_SCORED:
        raise RuntimeError(f"complete run scored {len(cases)} cases, expected {P1_SCORED}")

    final_path = args.output / "final-weights.pt"
    torch.save(model.state_dict(), final_path)
    final_sha = _file_sha256(final_path)
    result = {
        "format": "exp001-corner-probe/1",
        "status": status,
        "experiment": "EXP-001",
        "mechanism": "direct quad regression on the existing pilot ImageEncoder stem",
        "seed": args.seed,
        "started_unix": round(started_wall, 3),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "source_sha256": _sha256(Path(__file__).resolve()),
        "supervisor_sha256": os.environ.get("TETRIS_VISION_SUPERVISOR_SHA256"),
        "job_ceiling_bytes": ceiling,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "accelerator": accelerator,
        "capture_side": args.capture_side,
        "p1_seed": P1_SEED,
        "model": {
            "architecture": "ImageEncoder(pilot) + 8-number linear corner head",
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
            "encoder_parameters": encoder_parameters,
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
            "loss": "masked mean Euclidean corner error in effective cells",
        },
        "population": {
            "name": "P1 audited corner-visible",
            "definition": ("development split plus audit split held-out cases; "
                           "326 with all four corners inside the valid capture"),
            "total_cases": P1_TOTAL,
            "scored_cases": P1_SCORED,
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
        "by_client": _group_metrics(cases, "client") if cases else {},
        "by_split": _group_metrics(cases, "split") if cases else {},
        "cases": cases,
        "references": REFERENCES,
        "verdict": _verdict(metrics) if metrics else None,
        "claim": ("A complete run is a direct quad-regression test on 326 P1 cases; "
                  "no reader, type, occupancy or real-image accuracy is claimed."),
    }
    if status != "complete":
        result["verdict"] = None
    args.output.joinpath("result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": args.seed, "status": status, "steps": completed,
        "scored_cases": len(cases), "metrics": metrics,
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
    # The harness accepts any budget the engine's policy cap allows (docs/COMPUTE.md). The old
    # 3,500 s bound was an artefact of the one-hour wall cap and refused legitimate longer runs.
    if not math.isfinite(args.wall_seconds) or not 0 < args.wall_seconds <= MAX_WALL_SECONDS:
        parser.error(f"wall seconds in (0, {MAX_WALL_SECONDS}] required")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    _run(args)


if __name__ == "__main__":
    main()
