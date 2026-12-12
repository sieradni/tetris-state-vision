"""Fit the panel reader and measure it slot by slot, then save the artifact.

One classifier names a single icon. The fit teaches it the seven pieces, an empty slot and
a crop of the panel's own background; the read then measures where the strip is by asking
that classifier over the generator's declared layouts (flow, icon size, origin) and reading
one crop per slot. So the geometry is measured by the same card that names the pieces, and
there is no second head and no merge rule.

The measurement runs on held-out seeds and every fully visible appearance family, decodes
each read through the document's own component decoder, and records the expected piece and
the decoded piece for every queue position and for the hold, so a pass is a per-slot fact.

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \\
        --wall-seconds 3000 --work-items 24576 --threads 4 --receipt runs/<new>.json -- \\
        .venv/Scripts/python.exe -X utf8 scripts/fit_panel_reader.py \\
        --output src/tetris_vision/example-checkpoint/panel-reader --report runs/<new>.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
from tetris_vision.panelread import (_Sampler, PanelConfig, PanelReader,   # noqa: E402
                                     PanelReaderNet, panel_loss, panel_targets,
                                     read_panels, slot_examples)
from tetris_vision.preprocess import prepare_image                        # noqa: E402
from tetris_vision.render import diverse_families, render, sample_scene    # noqa: E402
from tetris_vision.runtime import (ImageParser, cell_frame, decode_components,  # noqa: E402
                                   run_model)

SEED = 20261212
MAX_SIDE = 960
JITTER = 2.5
TRAIN_SEEDS = tuple(range(20261101, 20261141))
TRAIN_FAMILIES = ("clean", "no_grid", "independent_previews")
HELD_OUT_SEEDS = (20261202, 20261203, 20261204, 20261205, 20261206)
HELD_OUT_FAMILIES = ("clean", "no_grid", "independent_previews")
DENSITIES = ("empty", "sparse", "dense")


def proof_fixture():
    """The verifier's own constructed scene, so the fit is admitted on the same proof."""
    path = ROOT/"scripts"/"verify_panels.py"
    spec = importlib.util.spec_from_file_location("verify_panels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame_of(seed):
    scene = sample_scene(seed, DENSITIES[seed % len(DENSITIES)], varied=True)
    layout = sample_layout(seed+1000, len(scene.queue))
    return scene, layout, diverse_families(seed, scene, layout)


@torch.no_grad()
def geometry_of(parser, prepared):
    """The shipped model's own lattice, in prepared pixels, for the crop convention."""
    return cell_frame(run_model(parser.model, prepared), prepared)[0]


def samples_of(scene, layout, prepared, generator, config):
    """The crops one scene contributes, cut from its own declared slot boxes."""
    crops, labels, elsewhere, hold_label = slot_examples(scene, layout, prepared, generator,
                                                         config, jitter=JITTER)
    sampler = _Sampler(prepared.pixels, config.slot_width, config.slot_height)
    return (sampler(crops), labels, sampler(elsewhere) if elsewhere else None, hold_label)


def corpus(parser):
    config = PanelConfig()
    samples = []
    for seed in TRAIN_SEEDS:
        scene, layout, styles = frame_of(seed)
        for family in TRAIN_FAMILIES:
            prepared = prepare_image(render(scene, styles[family], layout).image, max_side=MAX_SIDE)
            crops, labels, hold_crop, hold_label = samples_of(
                scene, layout, prepared, random.Random(seed*31+len(family)), config)
            samples.append({"seed": seed, "family": family, "prepared": prepared,
                            "geometry": geometry_of(parser, prepared),
                            "target": panel_targets(scene), "crops": crops, "labels": labels,
                            "hold_crop": hold_crop, "hold_label": hold_label})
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
            loss = panel_loss(output, sample["target"],
                              slot_logits=model.slot(sample["crops"]),
                              slot_targets=sample["labels"],
                              hold_logits=model.slot(sample["hold_crop"]),
                              hold_target=sample["hold_label"])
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
                         "layout": {"flow": layout.queue_flow, "icon": layout.icon_size,
                                    "length": len(scene.queue), "origin": list(layout.queue_origin)},
                         "truth_queue": truth_queue, "decoded_queue": read_queue,
                         "queue_slots": [(item.status, item.piece) for item in queue.items],
                         "queue_visibility": queue.visibility,
                         "align": panel["align"], "hold_read": panel["hold"],
                         "truth_hold": truth_hold, "decoded_hold": hold.piece,
                         "hold_status": hold.status,
                         "queue_slot_match": (read_queue == truth_queue
                                              and all(item.status == "observed"
                                                      for item in queue.items)),
                         "hold_slot_match": ((hold.status == "observed" and hold.piece == truth_hold)
                                             if truth_hold else hold.status == "empty")})
    return rows


def constructed_rows(model, parser):
    """The constructed scene read through the product path, family by family."""
    fixture = proof_fixture()
    scene, layout, styles = fixture.constructed()
    rows = []
    for family in fixture.FAMILIES:
        prepared = prepare_image(render(scene, styles[family], layout).image, max_side=MAX_SIDE)
        panel = read_panels(model, prepared, geometry_of(parser, prepared))
        queue, hold = decode_components(panel)
        decoded = [(item.status, item.piece) for item in queue.items]
        expected = [("observed", piece) for piece in fixture.QUEUE]
        rows.append({"family": family, "expected": list(fixture.QUEUE),
                     "hold": fixture.HOLD, "decoded": decoded,
                     "hold_status": hold.status, "decoded_hold": hold.piece,
                     "align": panel["align"], "read_hold": panel["hold"],
                     "queue_slot_match": decoded == expected,
                     "hold_slot_match": hold.status == "observed" and hold.piece == fixture.HOLD,
                     "slots": [{"index": index, "expected": piece, "status": status,
                                "decoded": piece_read, "match": (status, piece_read) == ("observed", piece)}
                               for index, (piece, (status, piece_read))
                               in enumerate(zip(fixture.QUEUE, decoded))]})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, default=None,
                        help="a new directory that always receives the fitted weights")
    parser.add_argument("--steps", type=int, default=3000)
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
    if args.diagnostics is not None:
        torch.save(model.state_dict(), args.diagnostics/"weights.pt")
    rows = measure(model, shipped)
    proof = constructed_rows(model, shipped)
    queue_exact = sum(row["queue_slot_match"] for row in rows)
    hold_exact = sum(row["hold_slot_match"] for row in rows)
    proof_queue = sum(row["queue_slot_match"] for row in proof)
    proof_hold = sum(row["hold_slot_match"] for row in proof)
    admitted = proof_queue == proof_hold == len(proof)
    report = {"check": "panel-reader-fit", "seed": args.seed, "steps": args.steps,
              "learning_rate": args.learning_rate, "max_side": MAX_SIDE,
              "train_seeds": list(TRAIN_SEEDS), "train_families": list(TRAIN_FAMILIES),
              "held_out_seeds": list(HELD_OUT_SEEDS), "held_out_families": list(HELD_OUT_FAMILIES),
              "corpus_images": len(samples), "losses": losses,
              "fit_seconds": round(fit_seconds, 3), "threads": args.threads,
              "queue_slot_exact": f"{queue_exact}/{len(rows)}",
              "hold_slot_exact": f"{hold_exact}/{len(rows)}",
              "constructed_queue_exact": f"{proof_queue}/{len(proof)}",
              "constructed_hold_exact": f"{proof_hold}/{len(proof)}",
              # Admission is the constructed proof, because that is the contract the
              # artifact claims. The held-out rows are reported beside it, not hidden.
              "status": "admitted" if admitted else "refused",
              "rows": rows, "constructed": proof,
              "seconds": round(time.perf_counter()-started, 3)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("queue_slot_exact", "hold_slot_exact",
                                                   "constructed_queue_exact",
                                                   "constructed_hold_exact", "status")}))
    for row in rows:
        print(f"{row['seed']} {row['family']} {row['layout']}: truth {row['truth_queue']} "
              f"hold {row['truth_hold']} | read {row['queue_slots']} {row['hold_status']} "
              f"{row['decoded_hold']} | align {row['align']}")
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
                "constructed_queue_exact": report["constructed_queue_exact"],
                "constructed_hold_exact": report["constructed_hold_exact"],
                "crop_convention": ("queue right of the board, hold left of it, both from the "
                                    "read's own predicted lattice"),
                "geometry": ("the layout is measured by the same classifier that names a piece: "
                             "a candidate is accepted only when every slot answers a piece and "
                             "every box between two neighbours answers none, so one icon per "
                             "slot with a gap between is what is chosen, ranked by the weakest "
                             "slot's margin over the gaps"),
                "note": ("a learned slot classifier and a measured layout on the declared "
                         "synthetic population; a slot whose crop holds no piece is refused, "
                         "never called empty; no real-capture claim")}
    record = PanelReader.save(args.output, model, metadata)
    report.update({"artifact": args.output.as_posix(), "parameters": record["parameters"],
                   "weights_sha256": hashlib.sha256((args.output/"weights.pt").read_bytes()).hexdigest()})
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "fit_seconds", "weights_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
