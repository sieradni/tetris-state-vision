"""Build the wheel's example checkpoint: a deterministic fit on the shipped synthetic generator.

The wheel has to be usable with no external file, so it carries one small example
checkpoint. This instrument fits the committed model code on the project's own
synthetic generator at a declared seed, corpus, input size and step count, with no
capture and no real image; every read from the artifact is still a review request
and the report states no accuracy number. The output directory must be new; an
existing example checkpoint is preserved. On the same host, with the same torch,
one CPU thread and a clean tree, the same command reproduces the weights byte for
byte.

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 1536 \\
        --wall-seconds 2400 --work-items 21600 --threads 1 --receipt runs/<new>.json -- \\
        .venv\\Scripts\\python.exe -X utf8 scripts/build_example_checkpoint.py \\
        --output <new directory> --report <new report>

The card is EXP-128. Admission: the documented dense demo read is admitted only
with a board lattice, a settled cell, a typed cell and every slot still
`needs_review` or `unsupported`. Kill: a demo read with no lattice or no settled
cell refuses the artifact. No accuracy number is measured, tuned or claimed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import tempfile
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision import __version__                       # noqa: E402
from tetris_vision.checkpoint import save_checkpoint        # noqa: E402
from tetris_vision.dataset import generate, source_digest    # noqa: E402
from tetris_vision.layout import sample_layout               # noqa: E402
from tetris_vision.losses import joint_loss, targets_for     # noqa: E402
from tetris_vision.model import ModelConfig, TetrisStateNet  # noqa: E402
from tetris_vision.preprocess import prepare_image           # noqa: E402
from tetris_vision.render import diverse_families, render, sample_scene  # noqa: E402
from tetris_vision.tool import open_image, read_image        # noqa: E402

SEED = 20261202
MAX_SIDE = 960
STEPS = 600
LEARNING_RATE = .003
WEIGHT_DECAY = .01
CORPUS_SEEDS = (20261101, 20261102, 20261103, 20261104, 20261105, 20261106,
                20261107, 20261108, 20261109, 20261110, 20261111, 20261112)
DENSITIES = ("empty", "sparse", "dense")
FAMILIES = ("clean", "no_grid", "independent_previews")
DEMO_COUNT = 3
DEMO_SEED = SEED
DEMO_IMAGE = "state-20261204-dense-diverse-clean/image.png"
DEMO_LIMIT = 4 * 1024**2
PROVENANCE = "synthetic-example-checkpoint"
NOTE = ("fitted only on the shipped synthetic generator at seed 20261202 with 600 CPU steps "
        "and 36 declared synthetic renders: no capture, no real image and no accuracy claim; "
        "the artifact exists so a wheel-only installation can read without an external file, "
        "and every read from it is a review request")


def corpus():
    """The declared training corpus: procedural scenes, rendered and prepared deterministically."""
    samples = []
    for index, seed in enumerate(CORPUS_SEEDS):
        density = DENSITIES[index % len(DENSITIES)]
        scene = sample_scene(seed, density, varied=True)
        layout = sample_layout(seed + 1000, len(scene.queue))
        styles = diverse_families(seed, scene, layout)
        for family in FAMILIES:
            frame = render(scene, styles[family], layout)
            prepared = prepare_image(frame.image, max_side=MAX_SIDE)
            target = targets_for(frame.state, prepared)
            known = int(target["known"].sum())
            if known != 200:
                raise ValueError(f"corpus admission requires all 200 canonical cells readable: "
                                 f"{seed} {density} {family} has {known}")
            samples.append({"seed": seed, "density": density, "family": family,
                            "prepared": prepared, "target": target})
    return samples


def fit(samples):
    """One deterministic CPU fit at the declared seed, corpus, steps and thread count."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    model = TetrisStateNet(ModelConfig.pilot())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order = random.Random(SEED)
    losses, steps = [], 0
    started = time.perf_counter()
    while steps < STEPS:
        for sample in order.sample(samples, len(samples)):
            if steps >= STEPS:
                break
            steps += 1
            model.train()
            output = model(sample["prepared"].pixels[None], sample["prepared"].valid[None])
            loss, _ = joint_loss(output, sample["target"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if steps in (1, STEPS) or steps % 100 == 0:
                losses.append({"step": steps, "loss": round(float(loss.detach()), 6)})
    return model, losses, time.perf_counter()-started


def demo(document):
    """The facts the documented dense demo read carries; never an accuracy number."""
    state = document["state"]
    rows = [] if state["board"] is None else state["board"]["rows"]
    cells = [cell for row in rows for cell in row]
    if any(cell["occupied"] is None and cell["semantic"] is not None for cell in cells):
        raise ValueError("the read fabricated a type for an unknown cell")
    return {"image": DEMO_IMAGE, "decision": document["decision"],
            "reason": document["reason"], "schema_version": document["schema_version"],
            "board": state["board"] is not None,
            "lattice": state["board"] is not None and state["board"]["lattice"] is not None,
            "settled_cells": sum(cell["occupied"] is not None for cell in cells),
            "typed_cells": sum(cell["semantic"] is not None for cell in cells),
            "unknown_cells": sum(cell["occupied"] is None for cell in cells),
            "hidden_cells": sum(cell["visibility"] != "visible" for cell in cells),
            "active": state["active"]["status"], "ghost": state["ghost"]["status"],
            "queue_visibility": state["queue"]["visibility"],
            "hold": state["hold"]["status"],
            "review_rows": [row["abstention"] for row in document["review"]["unresolved"]]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--report", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"--output must be new; an existing artifact is preserved: {args.output}")
    started = time.perf_counter()
    samples = corpus()
    model, losses, fit_seconds = fit(samples)
    record = save_checkpoint(args.output, model, {
        "arguments": {"max_side": MAX_SIDE},
        "provenance": PROVENANCE,
        "trained": True,
        "seed": SEED,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "corpus": {"seeds": list(CORPUS_SEEDS), "densities": list(DENSITIES),
                   "families": list(FAMILIES), "images": len(samples)},
        "training_losses": losses,
        "package_version": __version__,
        "source_digest": source_digest(),
        "note": NOTE,
    })
    weights = args.output/"weights.pt"
    if weights.stat().st_size > DEMO_LIMIT:
        raise ValueError(f"the example artifact must stay inside {DEMO_LIMIT} bytes: "
                         f"{weights.stat().st_size}")
    with tempfile.TemporaryDirectory() as scratch:
        generated = pathlib.Path(scratch)/"demo"
        generate(generated, count=DEMO_COUNT, seed=DEMO_SEED, profile="diverse")
        from tetris_vision.runtime import ImageParser
        parser_instance = ImageParser.from_checkpoint(args.output)
        document = read_image(parser_instance, open_image(generated/DEMO_IMAGE))
    facts = demo(document)
    admitted = (facts["decision"] == "needs_review" and facts["board"] and facts["lattice"]
                and facts["settled_cells"] > 0 and facts["typed_cells"] > 0)
    if not admitted:
        raise ValueError(f"the documented dense demo read is not substantive: {facts}")
    report = {
        "check": "example-checkpoint",
        "path": args.output.as_posix(),
        "provenance": PROVENANCE,
        "trained": True,
        "seed": SEED,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_side": MAX_SIDE,
        "corpus": {"seeds": list(CORPUS_SEEDS), "densities": list(DENSITIES),
                   "families": list(FAMILIES), "images": len(samples)},
        "training_losses": losses,
        "demo_read": facts,
        "acceptance": ("the documented dense demo render is admitted only with a board lattice, "
                       "a settled cell, a typed cell and every slot still needs_review or "
                       "unsupported; no accuracy number is measured, tuned or claimed"),
        "kind": record["kind"],
        "architecture": record["architecture"],
        "parameters": record["parameters"],
        "bytes": weights.stat().st_size,
        "weights_sha256": record["weights_sha256"],
        "package_version": __version__,
        "torch_version": record["torch_version"],
        "source_digest": source_digest(),
        "fit_seconds": round(fit_seconds, 3),
        "seconds": round(time.perf_counter()-started, 3),
        "note": NOTE,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
