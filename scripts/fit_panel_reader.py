"""Fit the learned panel reader and measure it slot by slot, then save the artifact.

The corpus is the shipped procedural generator: rendered frames of declared seeds and
appearance families, with labels from the scene's own queue, hold and layout. Every
sample's crop geometry comes from the *shipped* model's own predicted lattice, so the
reader is trained at the frame it will read at. The measurement runs on held-out seeds
and every fully visible appearance family, decodes each read through the document's own
component decoder, and records the expected piece and the decoded piece for every queue
position and for the hold, so a pass is a per-slot fact.

Nothing here reads the latent layout at read time: the reader is given the prepared
pixels and the read's own board lattice. Both output paths must be new.

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 \\
        --wall-seconds 2400 --work-items 8192 --threads 4 --receipt runs/<new>.json -- \\
        .venv/Scripts/python.exe -X utf8 scripts/fit_panel_reader.py \\
        --output src/tetris_vision/example-checkpoint/panel-reader --report runs/<new>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from tetris_vision.example import resolve_checkpoint                       # noqa: E402
from tetris_vision.layout import sample_layout                             # noqa: E402
from tetris_vision.panelread import (PanelConfig, PanelReader,             # noqa: E402
                                     PanelReaderNet, panel_loss, panel_targets, read_panels)
from tetris_vision.preprocess import prepare_image                        # noqa: E402
from tetris_vision.render import diverse_families, render, sample_scene    # noqa: E402
from tetris_vision.runtime import (ImageParser, cell_frame, decode_components,  # noqa: E402
                                   run_model)

SEED = 20261212
MAX_SIDE = 960
CAPACITY = 10
TRAIN_SEEDS = tuple(range(20261101, 20261141))
TRAIN_FAMILIES = ("clean", "no_grid", "independent_previews")
HELD_OUT_SEEDS = (20261202, 20261203, 20261204, 20261205, 20261206)
HELD_OUT_FAMILIES = ("clean", "no_grid", "independent_previews")
DENSITIES = ("empty", "sparse", "dense")


def frame_of(seed):
    scene = sample_scene(seed, DENSITIES[seed % len(DENSITIES)], varied=True)
    layout = sample_layout(seed+1000, len(scene.queue))
    return scene, layout, diverse_families(seed, scene, layout)


@torch.no_grad()
def geometry_of(parser, prepared):
    """The shipped model's own lattice, in prepared pixels, for the crop convention."""
    output = run_model(parser.model, prepared)
    return cell_frame(output, prepared)[0]


def corpus(parser):
    samples = []
    for seed in TRAIN_SEEDS:
        scene, layout, styles = frame_of(seed)
        for family in TRAIN_FAMILIES:
            image = render(scene, styles[family], layout).image
            prepared = prepare_image(image, max_side=MAX_SIDE)
            geometry = geometry_of(parser, prepared)
            samples.append({"seed": seed, "family": family, "prepared": prepared, "geometry": geometry,
                            "target": panel_targets(scene, layout, prepared, geometry)})
    return samples


def fit(samples, steps, learning_rate, seed, threads=1):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = PanelReaderNet(PanelConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    order = random.Random(seed)
    losses, done, started = [], 0, time.perf_counter()
    while done < steps:
        for sample in order.sample(samples, len(samples)):
            if done >= steps:
                break
            done += 1
            model.train()
            output = model(sample["prepared"].pixels, sample["geometry"])
            loss = panel_loss(output, sample["target"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if done in (1, steps) or done % 200 == 0:
                losses.append({"step": done, "loss": round(float(loss.detach()), 5)})
                print(losses[-1], flush=True)
    return model, losses, time.perf_counter()-started


def measure(model, parser, families=HELD_OUT_FAMILIES):
    """Per-slot expected versus decoded, on scenes the fit never saw."""
    rows = []
    for seed in HELD_OUT_SEEDS:
        scene, layout, styles = frame_of(seed)
        for family in families:
            rendered = render(scene, styles[family], layout)
            prepared = prepare_image(rendered.image, max_side=MAX_SIDE)
            panel = read_panels(model, prepared, geometry_of(parser, prepared))
            queue, hold = decode_components(panel)
            truth_queue = [piece for piece in scene.queue] if scene.queue_present else []
            truth_hold = scene.hold if (scene.hold_present and scene.hold) else None
            read_queue = [item.piece for item in queue.items]
            rows.append({"seed": seed, "family": family,
                         "truth_queue": truth_queue, "decoded_queue": read_queue,
                         "queue_visibility": queue.visibility,
                         "detections": panel["detections"]["queue"],
                         "truth_hold": truth_hold, "decoded_hold": hold.piece,
                         "hold_status": hold.status,
                         "hold_detections": panel["detections"]["hold"],
                         "queue_slot_match": (read_queue == truth_queue
                                              and all(item.status == "observed" for item in queue.items)),
                         "hold_slot_match": ((hold.status == "observed" and hold.piece == truth_hold)
                                             if truth_hold else hold.status == "empty")})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"--output must be new; an existing artifact is preserved: {args.output}")
    started = time.perf_counter()
    shipped = ImageParser.from_checkpoint(resolve_checkpoint("example"))
    samples = corpus(shipped)
    model, losses, fit_seconds = fit(samples, args.steps, args.learning_rate, args.seed, args.threads)
    rows = measure(model, shipped)
    queue_exact = sum(row["queue_slot_match"] for row in rows)
    hold_exact = sum(row["hold_slot_match"] for row in rows)
    report = {"check": "panel-reader-fit", "seed": args.seed, "steps": args.steps,
              "learning_rate": args.learning_rate, "max_side": MAX_SIDE,
              "train_seeds": list(TRAIN_SEEDS), "train_families": list(TRAIN_FAMILIES),
              "held_out_seeds": list(HELD_OUT_SEEDS), "held_out_families": list(HELD_OUT_FAMILIES),
              "corpus_images": len(samples), "losses": losses,
              "fit_seconds": round(fit_seconds, 3), "threads": args.threads,
              "queue_slot_exact": f"{queue_exact}/{len(rows)}",
              "hold_slot_exact": f"{hold_exact}/{len(rows)}",
              "status": "admitted" if queue_exact == hold_exact == len(rows) else "refused",
              "rows": rows, "seconds": round(time.perf_counter()-started, 3)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("queue_slot_exact", "hold_slot_exact", "status")}))
    for row in rows:
        print(f"{row['seed']} {row['family']}: truth {row['truth_queue']} hold {row['truth_hold']} | "
              f"read {row['decoded_queue']} {row['hold_status']} {row['decoded_hold']}"
              f" | detections {row['detections']}")
    if report["status"] != "admitted":
        return 1
    metadata = {"component_read": "admitted", "provenance": "panel-reader-synthetic-fit",
                "seed": args.seed, "steps": args.steps, "learning_rate": args.learning_rate,
                "max_side": MAX_SIDE, "train_seeds": list(TRAIN_SEEDS),
                "train_families": list(TRAIN_FAMILIES),
                "held_out_seeds": list(HELD_OUT_SEEDS),
                "held_out_families": list(HELD_OUT_FAMILIES),
                "queue_slot_exact": report["queue_slot_exact"],
                "hold_slot_exact": report["hold_slot_exact"],
                "crop_convention": ("queue right of the board, hold left of it, both from the "
                                    "read's own predicted lattice"),
                "note": ("a dense position-free learned classifier over a dedicated panel crop; names "
                         "the queue and the hold on its declared synthetic population and refuses a "
                         "slot below the document's confidence bar; no real-capture claim")}
    record = PanelReader.save(args.output, model, metadata)
    report.update({"artifact": args.output.as_posix(), "parameters": record["parameters"],
                   "weights_sha256": hashlib.sha256((args.output/"weights.pt").read_bytes()).hexdigest()})
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "fit_seconds", "weights_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
