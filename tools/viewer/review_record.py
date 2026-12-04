"""A review record is the label channel: the separate file a person writes after an uncalibrated read.

`tetris-vision read` fills no slot: every slot it refuses is named in the document's
`review` block, and the values a person records for those slots live here, in one file
beside the read - never inside the read document, which stays exactly as the tool
wrote it.

The record binds itself to one read: the read document's sha256, its `model_id` and
the image sha256s. `training_admissible` is a boolean: `True` when the person's
corrections are supervision (the console writes `True`), `False` when the person
opted the record out. A `True` record supervises only the slot it names, through
`scripts/review_labels.py`; it is never a corpus label, never a benchmark answer,
not an accuracy score, and no field here becomes one.

This module is stdlib only, so the schema, the validator and the command line work
wherever Python does. The registry (`REVIEW_TARGETS` / `REVIEW_DENOMINATORS`) and the
state vocabulary are passed in by the caller; on the command line they come from the
installed package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "1.0"
KIND = "review-record"
TOOL = "tetris-state-vision"
STATUS = "needs-review"
TRAINING_ADMISSIBLE = True
RULE = ("a review record is one person's recording of the slots this uncalibrated read "
        "refused. When it says training_admissible it is supervision for those slots only: "
        "never a corpus label, never a benchmark answer and never an accuracy score, and no "
        "entry here is ever written into the read document")
HEX = re.compile(r"^[0-9a-f]{64}$")
VISIBILITIES = ("visible", "cropped", "hidden")
QUEUE_VISIBILITIES = ("visible", "cropped")
SLOT_STATUSES = ("observed", "empty")
HOLD_STATUSES = ("observed", "empty", "absent")
BOARD_ABSTENTIONS = ("unknown_board_cells", "hidden_board_cells", "untyped_occupied_cells")
LAYER_ABSTENTIONS = ("active_unknown", "ghost_unknown")
RECORD_KEYS = frozenset({"schema", "kind", "tool", "tool_version", "document_schema_version",
                         "model_id", "image_sha256", "document_sha256", "read_decision",
                         "training_admissible", "status", "rule", "images", "entries"})
ENTRY_KEYS = frozenset({"abstention", "write", "slot", "coordinates", "value", "source",
                        "input"})
RECORD_DOCUMENTS = ("needs_review", "unsupported")


class ReviewRecordInvalid(ValueError):
    """A review record this schema refuses, with one message per defect."""

    def __init__(self, errors):
        self.errors = [str(error) for error in errors]
        super().__init__("; ".join(self.errors))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path) -> str:
    return digest(Path(path).read_bytes())


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _int(value) -> bool:
    return type(value) is int


def _hash(value) -> bool:
    return isinstance(value, str) and HEX.match(value) is not None


def skeleton(*, tool_version, document_schema_version, model_id, document_sha256,
             read_decision, images) -> dict:
    """The empty record the console shows before a person records anything."""
    return {"schema": SCHEMA, "kind": KIND, "tool": TOOL, "tool_version": tool_version,
            "document_schema_version": document_schema_version, "model_id": model_id,
            "image_sha256": images[0]["sha256"] if len(images) == 1 else None,
            "document_sha256": document_sha256, "read_decision": read_decision,
            "training_admissible": TRAINING_ADMISSIBLE, "status": STATUS, "rule": RULE,
            "images": list(images), "entries": []}


def _board(document):
    state = document.get("state") or {}
    board = state.get("board") if isinstance(state, dict) else None
    rows = board.get("rows") if isinstance(board, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
        return [], 0, 0
    return rows, len(rows), len(rows[0])


def _entry_value_errors(entry, *, pieces, is_piece_shape, rows, height, width):
    """Every defect in one entry's value, for the abstention it answers."""
    name, value, errors = entry["abstention"], entry["value"], []
    where = f"entries[{entry['_index']}].value"
    if name == "unknown_board_cells":
        if type(value) is not bool:
            errors.append(f"{where} must be true or false for an occupancy")
    elif name == "hidden_board_cells":
        if value not in VISIBILITIES:
            errors.append(f"{where} must be one of {', '.join(VISIBILITIES)}")
    elif name == "untyped_occupied_cells":
        if value not in pieces:
            errors.append(f"{where} must name a piece ({', '.join(pieces)})")
    elif name in LAYER_ABSTENTIONS:
        if not isinstance(value, dict) or set(value) != {"piece", "cells"}:
            errors.append(f"{where} must be {{piece, cells}} for a falling piece")
        else:
            if value["piece"] not in pieces:
                errors.append(f"{where}.piece must name a piece ({', '.join(pieces)})")
            cells = value["cells"]
            if (not isinstance(cells, list) or len(cells) != 4
                    or any(not isinstance(cell, list) or len(cell) != 2
                           or not _int(cell[0]) or not _int(cell[1]) for cell in cells)):
                errors.append(f"{where}.cells must be four [row, column] pairs")
            elif len({tuple(cell) for cell in cells}) != 4:
                errors.append(f"{where}.cells must be four distinct cells")
            elif not all(0 <= cell[0] < width and 0 <= cell[1] < height for cell in cells):
                errors.append(f"{where}.cells must lie inside the {width}x{height} board, "
                              "as [column, row] pairs")
            elif value["piece"] in pieces and not is_piece_shape(value["piece"],
                                                                  [tuple(cell) for cell in cells]):
                errors.append(f"{where}.cells do not form a {value['piece']} footprint")
    elif name == "queue_visibility":
        if value not in QUEUE_VISIBILITIES:
            errors.append(f"{where} must be one of {', '.join(QUEUE_VISIBILITIES)}")
    elif name == "queue_unknown_slots":
        if not isinstance(value, dict) or set(value) != {"status", "piece"}:
            errors.append(f"{where} must be {{status, piece}} for one queue slot")
        else:
            if value["status"] not in SLOT_STATUSES:
                errors.append(f"{where}.status must be observed or empty")
            if value["status"] == "observed":
                if value["piece"] not in pieces:
                    errors.append(f"{where}.piece must name a piece when the slot is observed")
            elif value["piece"] is not None:
                errors.append(f"{where}.piece must be null when the slot is not observed")
    elif name == "hold_status":
        if not isinstance(value, dict) or set(value) != {"status", "piece"}:
            errors.append(f"{where} must be {{status, piece}} for the hold")
        else:
            if value["status"] not in HOLD_STATUSES:
                errors.append(f"{where}.status must be observed, empty or absent")
            if value["status"] == "observed":
                if value["piece"] not in pieces:
                    errors.append(f"{where}.piece must name a piece when the hold is observed")
            elif value["piece"] is not None:
                errors.append(f"{where}.piece must be null when the hold is not observed")
    return errors


def _entry_place_errors(entry, *, rows, height, width, document, targets, denominators):
    """Every defect in one entry's place: the slot must be one the read refused."""
    name, coordinates, errors = entry["abstention"], entry["coordinates"], []
    where = f"entries[{entry['_index']}]"
    state = document.get("state") or {}
    if name in BOARD_ABSTENTIONS:
        if not isinstance(coordinates, dict) or set(coordinates) != {"row", "column"}:
            return [f"{where}.coordinates must be {{row, column}}"]
        row, column = coordinates["row"], coordinates["column"]
        if not (_int(row) and _int(column)):
            return [f"{where}.coordinates must be integers"]
        if not (0 <= row < height and 0 <= column < width):
            return [f"{where}.coordinates must lie inside the {width}x{height} board"]
        cell = rows[row][column]
        if name == "unknown_board_cells" and cell.get("occupied") is not None:
            errors.append(f"{where} records a cell the read already settled "
                          f"(row {row}, column {column})")
        if name == "hidden_board_cells" and cell.get("visibility") == "visible":
            errors.append(f"{where} records a cell the read already read as visible "
                          f"(row {row}, column {column})")
        if name == "untyped_occupied_cells" and not (cell.get("occupied") is True
                                                    and cell.get("semantic") is None):
            errors.append(f"{where} records a cell that is not an untyped occupied cell "
                          f"(row {row}, column {column})")
    elif name == "queue_unknown_slots":
        items = (state.get("queue") or {}).get("items") or []
        if not isinstance(coordinates, dict) or set(coordinates) != {"index"}:
            return [f"{where}.coordinates must be {{index}}"]
        index = coordinates["index"]
        if not _int(index) or not 0 <= index < len(items):
            return [f"{where}.coordinates.index must be a reported slot (0..{len(items)-1})"]
        if items[index].get("status") == "observed":
            errors.append(f"{where} records a queue slot the read already settled (index {index})")
    elif name == "queue_visibility":
        if coordinates is not None:
            errors.append(f"{where}.coordinates must be null for queue visibility")
        if (state.get("queue") or {}).get("visibility") not in {"unknown", "cropped"}:
            errors.append(f"{where} records a queue visibility the read already settled")
    elif name == "hold_status":
        if coordinates is not None:
            errors.append(f"{where}.coordinates must be null for the hold")
        if (state.get("hold") or {}).get("status") not in {"unknown", "cropped"}:
            errors.append(f"{where} records a hold the read already settled")
    elif name in LAYER_ABSTENTIONS:
        if coordinates is not None:
            errors.append(f"{where}.coordinates must be null for a falling piece")
        layer = name.split("_")[0]
        if (state.get(layer) or {}).get("status") not in {"unknown", "cropped"}:
            errors.append(f"{where} records {layer} the read already settled")
    return errors


def validate(record, *, views, document_sha256, model_id, tool_version,
             document_schema_version, read_decision, targets, denominators, pieces,
             is_piece_shape, slot_refused, expected_images=None) -> list[str]:
    """Every defect in one review record, as messages; an empty list accepts it.

    `views` is one entry per read document: `{input, document}`. A batch review
    record names its document by `entries[*].input`, and a single-image record
    names one image. Nothing here repairs a record: a defect is returned, never
    rewritten.
    """
    errors = []
    if not isinstance(record, dict):
        return ["the record must be a JSON object"]
    if not isinstance(denominators, (tuple, list)):
        raise TypeError("denominators must be a sequence")
    unknown = set(record) - RECORD_KEYS
    if unknown:
        errors.append(f"unknown fields: {', '.join(sorted(unknown))}")
    missing = RECORD_KEYS - set(record)
    if missing:
        errors.append(f"missing fields: {', '.join(sorted(missing))}")
        return errors
    if record["schema"] != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if record["kind"] != KIND:
        errors.append(f"kind must be {KIND!r}")
    if record["tool"] != TOOL:
        errors.append(f"tool must be {TOOL!r}")
    if record["tool_version"] != tool_version:
        errors.append(f"tool_version must be {tool_version!r} (this installation's)")
    if record["document_schema_version"] != document_schema_version:
        errors.append(f"document_schema_version must be {document_schema_version!r}")
    if record["model_id"] != model_id:
        errors.append("model_id does not name the read document's artifact")
    if not _hash(record["document_sha256"]):
        errors.append("document_sha256 must be a sha256 hex digest")
    elif record["document_sha256"] != document_sha256:
        errors.append("document_sha256 does not match the stored read document "
                      "(a tampered or stale record)")
    if not isinstance(record["training_admissible"], bool):
        errors.append("training_admissible must be a boolean: true for supervision, false "
                      "for a record that is not used in training")
    if record["status"] != STATUS:
        errors.append(f"status must be {STATUS!r}: a review record is never accepted")
    if not isinstance(record["rule"], str) or not record["rule"].strip():
        errors.append("rule must state what the record is")
    if record["read_decision"] not in (*RECORD_DOCUMENTS, "batch"):
        errors.append("read_decision must be needs_review, unsupported or batch")
    elif read_decision not in (*RECORD_DOCUMENTS, "batch"):
        errors.append("read_decision must name this read's own decision")
    elif record["read_decision"] != read_decision:
        errors.append(f"read_decision must be {read_decision!r} for this read")

    images = record["images"]
    if not isinstance(images, list) or not images:
        errors.append("images must list every image the read was given")
        images = []
    seen_inputs, seen_hashes = set(), set()
    for index, image in enumerate(images):
        where = f"images[{index}]"
        if not isinstance(image, dict) or set(image) != {"input", "sha256"}:
            errors.append(f"{where} must be {{input, sha256}}")
            continue
        if not isinstance(image["input"], str) or not image["input"].strip():
            errors.append(f"{where}.input must be a path")
        if not _hash(image["sha256"]):
            errors.append(f"{where}.sha256 must be a sha256 hex digest")
        if image["input"] in seen_inputs:
            errors.append(f"{where}.input appears twice")
        if image["sha256"] in seen_hashes:
            errors.append(f"{where}.sha256 appears twice")
        seen_inputs.add(image["input"])
        seen_hashes.add(image["sha256"])
    if expected_images is not None:
        expected = {(image["input"], image["sha256"]) for image in expected_images}
        given = {(image["input"], image["sha256"]) for image in images
                 if isinstance(image, dict) and "input" in image and "sha256" in image}
        if expected != given:
            errors.append("images do not name the images this session read "
                          "(a tampered or stale record)")
    if len(images) == 1:
        if record["image_sha256"] != images[0].get("sha256"):
            errors.append("image_sha256 must be the single image's sha256")
    elif record["image_sha256"] is not None:
        errors.append("image_sha256 must be null when the read is a batch")

    entries = record["entries"]
    if not isinstance(entries, list):
        return errors + ["entries must be a list"]

    by_input = {}
    for view in views:
        if view.get("input") is None:
            continue
        by_input[view["input"]] = view.get("document")
    single_input = views[0].get("input") if len(views) == 1 else None
    counts = {}
    seen = set()
    per_abstention = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entries[{index}] must be an object")
            continue
        entry = dict(entry)
        entry["_index"] = index
        extra = set(entry) - ENTRY_KEYS - {"_index"}
        if extra:
            errors.append(f"entries[{index}] has unknown fields: {', '.join(sorted(extra))}")
            continue
        missing = ENTRY_KEYS - {"input"} - set(entry)
        if missing:
            errors.append(f"entries[{index}] is missing: {', '.join(sorted(missing))}")
            continue
        name = entry["abstention"]
        if name in denominators:
            errors.append(f"entries[{index}].abstention {name!r} counts slots; "
                          "it is never a review target")
            continue
        if name not in targets:
            errors.append(f"entries[{index}].abstention {name!r} is not in REVIEW_TARGETS")
            continue
        if entry["source"] != "reviewer":
            errors.append(f"entries[{index}].source must be \"reviewer\"")
        if entry["write"] != targets[name]["write"]:
            errors.append(f"entries[{index}].write must be {targets[name]['write']!r} "
                          f"for {name}")
        if entry["slot"] != targets[name]["slot"]:
            errors.append(f"entries[{index}].slot must be {targets[name]['slot']!r} "
                          f"for {name}")
        if len(views) == 1:
            expected_input = single_input or (images[0].get("input") if len(images) == 1 else None)
            if entry.get("input") is not None and entry["input"] != expected_input:
                errors.append(f"entries[{index}].input must name this read's image")
            view_document = views[0]["document"]
        else:
            if "input" not in entry:
                errors.append(f"entries[{index}].input must name the record it corrects")
                continue
            if entry["input"] not in by_input:
                errors.append(f"entries[{index}].input does not name an image of this read")
                continue
            view_document = by_input[entry["input"]]
        if view_document is None or view_document.get("decision") != "needs_review":
            errors.append(f"entries[{index}].input names a record with no board to review")
            continue
        place = (name, canonical(entry["coordinates"]))
        if place in seen:
            errors.append(f"entries[{index}] repeats {name} at the same place")
        seen.add(place)
        per_abstention[name] = per_abstention.get(name, 0) + 1
        rows, height, width = _board(view_document)
        if not rows:
            errors.append(f"entries[{index}] names a record with no board")
            continue
        counts[name] = counts.get(name, 0) + 1
        errors.extend(_entry_place_errors(entry, rows=rows, height=height, width=width,
                                          document=view_document, targets=targets,
                                          denominators=denominators))
        errors.extend(_entry_value_errors(entry, pieces=pieces,
                                          is_piece_shape=is_piece_shape, rows=rows,
                                          height=height, width=width))
    for name, recorded in per_abstention.items():
        refused = 0
        for view in views:
            document = view.get("document")
            if not isinstance(document, dict):
                continue
            value = (document.get("abstentions") or {}).get(name)
            if slot_refused(value):
                refused += value if _int(value) else 1
        if recorded > refused:
            errors.append(f"{recorded} entries for {name} exceed the {refused} slots the "
                          "read refused")
    return errors


def check(record, **expected):
    """Raise `ReviewRecordInvalid` unless the record is valid for this read."""
    errors = validate(record, **expected)
    if errors:
        raise ReviewRecordInvalid(errors)
    return record


def write(path: Path, record: dict, **expected) -> str:
    """Validate one record, then replace the file in one step; return its sha256."""
    check(record, **expected)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    data = text.encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    # Bytes, not text: a text write translates the newline on Windows and the
    # returned digest would then name a file that is not on disk.
    temporary.write_bytes(data)
    temporary.replace(path)
    return hashlib.sha256(data).hexdigest()


def load(path: Path) -> dict:
    """Read one stored record; a malformed file is refused, never repaired."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReviewRecordInvalid([f"review record is not readable JSON: {error}"]) from error
    if not isinstance(record, dict):
        raise ReviewRecordInvalid(["review record must be a JSON object"])
    return record


def _package_registry():
    """The installed registry, state vocabulary and shape checker for the command line."""
    import tetris_vision.reasons as reasons
    import tetris_vision.shapes as shapes
    import tetris_vision.state as state
    import tetris_vision.tool as tool
    return {"targets": tool.REVIEW_TARGETS, "denominators": tuple(tool.REVIEW_DENOMINATORS),
            "slot_refused": tool.slot_refused, "pieces": tuple(sorted(state.PIECES)),
            "is_piece_shape": shapes.is_piece_shape, "reasons": reasons.READ_REASONS,
            "tool_version": tool.__version__, "schema_version": tool.DOCUMENT_SCHEMA}


def views_for(document: dict) -> list[dict]:
    """One `{input, document}` view per read document the console holds."""
    if document.get("mode") == "batch":
        return [{"input": record.get("input"),
                 "document": record if "abstentions" in record else None}
                for record in document.get("records") or []]
    return [{"input": None, "document": document}]


def expectations(read_bytes: bytes, document: dict, registry, *, expected_images=None):
    """The arguments `validate` needs for one read document and its bytes."""
    views = views_for(document)
    read_decision = "batch" if document.get("mode") == "batch" else document.get("decision")
    model_id = (document.get("model_id") if document.get("mode") != "batch"
                else (document.get("checkpoint") or {}).get("model_id"))
    return {"views": views, "document_sha256": digest(read_bytes),
            "model_id": model_id, "tool_version": document.get("tool_version"),
            "document_schema_version": document.get("schema_version"),
            "read_decision": read_decision, "targets": registry["targets"],
            "denominators": registry["denominators"],
            "pieces": registry["pieces"], "is_piece_shape": registry["is_piece_shape"],
            "slot_refused": registry["slot_refused"],
            "expected_images": expected_images}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate an exported read document and its review record.")
    parser.add_argument("--read", type=Path, required=True,
                        help="the stored read document, exactly as the tool wrote it")
    parser.add_argument("--review", type=Path, required=True,
                        help="the review record beside it")
    args = parser.parse_args(argv)
    try:
        read_bytes = args.read.read_bytes()
        document = json.loads(read_bytes)
        if not isinstance(document, dict):
            raise ValueError("the read document must be a JSON object")
        registry = _package_registry()
    except Exception as error:  # importing the package needs the [train] extra
        print(f"review record: unavailable: {error}", file=sys.stderr)
        return 2
    try:
        record = load(args.review)
        errors = validate(record, **expectations(read_bytes, document, registry))
    except ReviewRecordInvalid as error:
        errors = error.errors
    if errors:
        for error in errors:
            print(f"review record: invalid: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"valid": True, "schema": record["schema"],
                      "kind": record["kind"], "entries": len(record["entries"]),
                      "training_admissible": record["training_admissible"],
                      "document_sha256": record["document_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
