"""Generate the JSON Schema for one `tetris-vision read` document from the code.

The schema is derived from the package itself: the document constants in
`tetris_vision.contract`, the reason table, the state dataclasses in
`tetris_vision.state`, and the review targets and abstention keys in
`tetris_vision.tool`. Nothing is hand-copied from a sample document.

    python scripts/document_schema.py
    python scripts/document_schema.py --check

`--check` compares the generated schema with the committed file and exits 1 when
they differ, so a contract change cannot leave the schema stale.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
from typing import get_type_hints

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision import contract, reasons, state, tool  # noqa: E402

DEFAULT_OUTPUT = ROOT / "examples" / "integration" / "read-document.schema.json"

# Vocabulary constraints asserted in the state dataclasses. They are kept here
# beside the dataclass field schemas so the generated document schema states
# the same closed sets the code validates.
CELL_VISIBILITY = ("visible", "cropped", "hidden")
PIECE_STATUS = ("observed", "absent", "unknown", "cropped")
ICON_STATUS = ("observed", "untyped", "empty", "absent", "unknown", "cropped")
QUEUE_VISIBILITY = ("visible", "absent", "cropped", "unknown")
STATE_DECISIONS = ("accepted", "needs_review", "no_board", "unsupported")
REVIEW_STATUS = ("required", "unavailable")
SOLVER_STATUS = ("not_requested", "refused", "ready")
RUNTIME_DEVICE = "cpu"
MIN_THREADS, MAX_THREADS = 1, 32


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def state_defs() -> dict:
    """Schemas for the state dataclasses, in the order the document nests them."""
    piece_enum = [None] + sorted(state.PIECES)
    cell_type_enum = [None] + sorted(state.CELL_TYPES)
    return {
        "Cell": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.Cell)],
            "properties": {
                "occupied": {"type": ["boolean", "null"]},
                "semantic": {"type": ["string", "null"], "enum": cell_type_enum},
                "visibility": {"type": "string", "enum": list(CELL_VISIBILITY)},
            },
        },
        "Lattice": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.Lattice)],
            "properties": {
                name: {"type": "array", "items": {"type": "number"},
                       "minItems": 2, "maxItems": 2}
                for name in ("origin", "u", "v")
            },
        },
        "Board": {
            "type": "object",
            "additionalProperties": False,
            "required": ["rows", "lattice"],
            "properties": {
                "rows": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 40,
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 16,
                        "items": {"$ref": "#/$defs/Cell"},
                    },
                },
                "lattice": _nullable({"$ref": "#/$defs/Lattice"}),
            },
        },
        "FallingPiece": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.FallingPiece)],
            "properties": {
                "status": {"type": "string", "enum": list(PIECE_STATUS)},
                "piece": {"type": ["string", "null"], "enum": piece_enum},
                "cells": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
            },
        },
        "Icon": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.Icon)],
            "properties": {
                "status": {"type": "string", "enum": list(ICON_STATUS)},
                "piece": {"type": ["string", "null"], "enum": piece_enum},
            },
        },
        "Queue": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.Queue)],
            "properties": {
                "items": {
                    "type": "array",
                    "maxItems": 64,
                    "items": {"$ref": "#/$defs/Icon"},
                },
                "visibility": {"type": "string", "enum": list(QUEUE_VISIBILITY)},
                "end_observed": {"type": "boolean"},
                "start_observed": {"type": "boolean"},
            },
        },
        "VisionState": {
            "type": "object",
            "additionalProperties": False,
            "required": [field.name for field in fields(state.VisionState)],
            "properties": {
                "board": _nullable({"$ref": "#/$defs/Board"}),
                "active": {"$ref": "#/$defs/FallingPiece"},
                "ghost": {"$ref": "#/$defs/FallingPiece"},
                "queue": {"$ref": "#/$defs/Queue"},
                "hold": {"$ref": "#/$defs/Icon"},
                "decision": {"type": "string", "enum": list(STATE_DECISIONS)},
                "schema_version": {"const": state.SCHEMA_VERSION},
                "producer": {"type": "string"},
                "model_id": _nullable({"type": "string"}),
                "player": {"type": "integer", "minimum": 0},
            },
        },
    }


def abstention_schema(defs: dict) -> dict:
    """The abstention block: keys and types come from `tool.abstention_counts`."""
    probe = state.VisionState(
        state.Board(((state.Cell(False),) * 10,), None),
        state.FallingPiece("unknown"),
        state.FallingPiece("unknown"),
        state.Queue((), "unknown", False, False),
        state.Icon("unknown"),
        "needs_review",
    )
    counts = tool.abstention_counts(probe)
    properties = {}
    for key in counts:
        if key == "queue_visibility":
            properties[key] = dict(defs["Queue"]["properties"]["visibility"])
        elif key == "hold_status":
            properties[key] = dict(defs["Icon"]["properties"]["status"])
        elif type(counts[key]) is bool:
            properties[key] = {"type": "boolean"}
        elif type(counts[key]) is int:
            properties[key] = {"type": "integer", "minimum": 0}
        else:
            properties[key] = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(counts),
        "properties": properties,
    }


def review_schema() -> dict:
    writes = sorted({spec["write"] for spec in tool.REVIEW_TARGETS.values()})
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "unresolved", "rule"],
        "properties": {
            "status": {"type": "string", "enum": list(REVIEW_STATUS)},
            "unresolved": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["abstention", "value", "write", "slot", "rule"],
                    "properties": {
                        "abstention": {"type": "string",
                                       "enum": sorted(tool.REVIEW_TARGETS)},
                        "value": {"type": ["boolean", "integer", "string"]},
                        "write": {"type": "string", "enum": writes},
                        "slot": {"type": "string"},
                        "rule": {"type": "string"},
                    },
                },
            },
            "rule": {"type": "string"},
        },
    }


def solver_schema() -> dict:
    return {
        "oneOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status"],
                "properties": {"status": {"const": "not_requested"}},
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "reasons"],
                "properties": {
                    "status": {"const": "refused"},
                    "reasons": {"type": "array", "items": {"type": "string"}},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "hold_available"],
                "properties": {
                    "status": {"const": "ready"},
                    "hold_available": {"type": "boolean"},
                },
            },
        ]
    }


def runtime_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["device", "threads", "latency_ms", "peak_rss_bytes", "image_size"],
        "properties": {
            "device": {"const": RUNTIME_DEVICE},
            "threads": {"type": "integer", "minimum": MIN_THREADS,
                        "maximum": MAX_THREADS},
            "latency_ms": {"type": "number", "minimum": 0},
            "peak_rss_bytes": _nullable({"type": "integer", "minimum": 0}),
            "image_size": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "minItems": 2,
                "maxItems": 2,
            },
        },
    }


def document_schema() -> dict:
    defs = state_defs()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"urn:tetris-state-vision:read-document:{contract.DOCUMENT_SCHEMA}",
        "title": "tetris-vision read document",
        "description": "One single-image read document from tetris-vision read; every "
                       "read is a review request, never an accepted state.",
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "tool_version", "schema_version", "model_id", "decision",
                     "reason", "detail", "abstentions", "solver", "runtime", "state",
                     "review"],
        "properties": {
            "tool": {"const": contract.TOOL},
            "tool_version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
            "schema_version": {"const": contract.DOCUMENT_SCHEMA},
            "model_id": {"type": "string"},
            "decision": {"type": "string", "enum": sorted(tool.DECISIONS)},
            "reason": {"type": "string", "enum": sorted(reasons.READ_REASONS)},
            "detail": _nullable({"type": "string"}),
            "abstentions": abstention_schema(defs),
            "solver": solver_schema(),
            "runtime": runtime_schema(),
            "state": {"$ref": "#/$defs/VisionState"},
            "review": review_schema(),
        },
        "$defs": defs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="compare with the existing file; write nothing")
    args = parser.parse_args(argv)
    text = json.dumps(document_schema(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.is_file() else None
        if current != text:
            print(f"document schema is stale: run scripts/document_schema.py to update "
                  f"{args.out.as_posix()}", file=sys.stderr)
            return 1
        print(json.dumps({"status": "current", "out": args.out.as_posix()}))
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(json.dumps({"status": "written", "out": args.out.as_posix()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
