"""Versioned, hash-checked, tensor-only M2/M3 checkpoint artifacts."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from .model import ModelConfig, TetrisStateNet, architecture_name
from .reasons import CheckpointInvalid, CheckpointMissing


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_checkpoint(directory, model, metadata):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    temporary = directory/"weights.tmp"
    weights = directory/"weights.pt"
    torch.save(model.state_dict(), temporary)
    temporary.replace(weights)
    record = {"format_version": 1, "architecture": architecture_name(model.config),
              "kind": "uncalibrated-synthetic-prototype", "config": asdict(model.config),
              "weights_sha256": file_digest(weights), "torch_version": str(torch.__version__),
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "metadata": metadata}
    (directory/"manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return record


def load_checkpoint(directory):
    directory = Path(directory)
    # An interrupted save leaves one part behind; a caller must hear which part is
    # missing rather than a traceback from a file open.
    parts = (("manifest.json", directory/"manifest.json"), ("weights.pt", directory/"weights.pt"))
    missing = [name for name, path in parts if not path.is_file()]
    if missing:
        raise CheckpointMissing(f"checkpoint artifact is incomplete: missing {', '.join(missing)}")
    try:
        record = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if (record.get("format_version") != 1 or not isinstance(record.get("architecture"), str) or
                not record["architecture"].startswith(("TetrisStateNet-M2", "TetrisStateNet-M3"))):
            raise CheckpointInvalid("unsupported checkpoint format/architecture")
        config = dict(record["config"])
        config["widths"] = tuple(config["widths"])
        config = ModelConfig(**config)
        if record["architecture"] != architecture_name(config):
            raise CheckpointInvalid("component capacity/architecture identity differs")
        if file_digest(directory/"weights.pt") != record["weights_sha256"]:
            raise CheckpointInvalid("checkpoint checksum mismatch")
        model = TetrisStateNet(config)
        model.load_state_dict(torch.load(directory/"weights.pt", map_location="cpu",
                                         weights_only=True), strict=True)
    except CheckpointInvalid:
        raise
    except Exception as error:  # a corrupt part must name itself, never escape as a traceback
        raise CheckpointInvalid(f"checkpoint part is not readable: {error}") from error
    return model, record
