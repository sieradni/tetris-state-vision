"""Build the wheel's example checkpoint: a deterministic random-initialized artifact, not a fit.

The wheel has to be usable with no external file, so it carries one small example
checkpoint. This instrument builds it from the committed model code at a declared
seed: no training, no fit and no capture, so the artifact is synthetic by
construction and every read from it is a review request rather than a score. The
output directory must be new; an existing example checkpoint is preserved.

    .venv/Scripts/python.exe -X utf8 scripts/build_example_checkpoint.py \
        --output src/tetris_vision/example-checkpoint --report docs/example-checkpoint-r1.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision import __version__                      # noqa: E402
from tetris_vision.checkpoint import save_checkpoint       # noqa: E402
from tetris_vision.dataset import source_digest             # noqa: E402
from tetris_vision.model import ModelConfig, TetrisStateNet  # noqa: E402

SEED = 20261202
PROVENANCE = "synthetic-example-checkpoint"
NOTE = ("random-initialized from the committed model code: no training, no fit, no capture and "
        "no accuracy claim; it exists so the wheel can be read from without an external artifact")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--report", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    torch.manual_seed(SEED)
    record = save_checkpoint(args.output, TetrisStateNet(ModelConfig.pilot()), {
        "arguments": {"max_side": 96},
        "provenance": PROVENANCE,
        "trained": False,
        "seed": SEED,
        "package_version": __version__,
        "source_digest": source_digest(),
        "note": NOTE,
    })
    weights = args.output/"weights.pt"
    report = {
        "check": "example-checkpoint",
        "path": args.output.as_posix(),
        "provenance": PROVENANCE,
        "trained": False,
        "seed": SEED,
        "kind": record["kind"],
        "architecture": record["architecture"],
        "parameters": record["parameters"],
        "bytes": weights.stat().st_size,
        "weights_sha256": record["weights_sha256"],
        "package_version": __version__,
        "torch_version": record["torch_version"],
        "source_digest": source_digest(),
        "note": NOTE,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
