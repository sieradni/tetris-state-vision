"""Bind the owner's grouping and label boxes into the real-capture manifest.

The amendment of 2026-12-05 makes a board box *lattice* supervision: the box fixes the
playfield rectangle, so it fixes the lattice (``pitch = w/10, h/20``, square cells) and
nothing else.  This binder writes exactly that, and refuses to write anything that could be
mistaken for occupancy:

* one ``VisionState`` 1.1 document per sample, carrying the box's lattice, every one of the
  ``200`` cells ``null``, ``active``/``ghost``/``hold``/``queue`` unknown and
  ``decision = needs_review`` with ``model_id = None`` and ``producer = human-annotation``;
* the row's ``annotation`` path and ``annotation_sha256``;
* ``groups.client_family`` from the owner's classified export, never inferred;
* ``permission.training``/``evaluation`` true with an evidence line that states the scope.

The corpus header has an exact key set, so the box convention cannot live there: it is stated
once in ``docs/REAL_BOX_CONVENTION.md``, repeated in each row's ``permission.evidence``, and
implied exactly by the lattice the document carries.

Idempotent: re-running rewrites the same bytes for the same inputs and reports the digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState
import corpus_tools

COLUMNS, ROWS = 10, 20
CONVENTION = "box = 10x20 playfield, pitch = w/10, h/20, cells square"
EVIDENCE = (
    "Owner approval 2026-12-05: the 166 captures may be used for training and evaluation, "
    "and the owner declared their client group (runs/classify/groups.json, sha256 "
    "{groups_sha256}). This annotation is lattice supervision only: " + CONVENTION +
    ". All 200 cells are null, the active, ghost, hold and queue are unknown, and the "
    "document is never occupancy, an active, a benchmark answer or a score."
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box_lattice(box, size):
    """The box's playfield rectangle as a bottom-first lattice in source pixels."""
    centre_x, centre_y, width, height = box
    source_width, source_height = size
    left = (centre_x - width / 2) * source_width
    right = (centre_x + width / 2) * source_width
    bottom = (centre_y + height / 2) * source_height
    top = (centre_y - height / 2) * source_height
    return Lattice((left, bottom), ((right - left) / COLUMNS, 0.0), (0.0, -(bottom - top) / ROWS))


def window(path: Path):
    """PNG pixel size without decoding the image."""
    header = path.read_bytes()[:26]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path.name}")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def document(sample_id: str, lattice: Lattice) -> VisionState:
    rows = tuple(tuple(Cell(occupied=None) for _ in range(COLUMNS)) for _ in range(ROWS))
    return VisionState(
        board=Board(rows=rows, lattice=lattice),
        active=FallingPiece("unknown"),
        ghost=FallingPiece("unknown"),
        queue=Queue(items=(), visibility="unknown", end_observed=False, start_observed=False),
        hold=Icon("unknown"),
        decision="needs_review",
        producer="human-annotation",
        model_id=None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/real-pilot-drafts/manifest.jsonl")
    parser.add_argument("--groups", type=Path, default=ROOT / "runs/classify/groups.json")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=None,
                        help="defaults to the manifest header's annotation_root")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="report without writing")
    arguments = parser.parse_args(argv)

    header, rows = corpus_tools.load_manifest(arguments.manifest, corpus_tools.Limits())
    image_root = Path(header["image_root"])
    annotation_root = arguments.annotations or Path(header["annotation_root"])
    groups_document = json.loads(arguments.groups.read_text(encoding="utf-8"))
    group_of = {entry["sample_id"]: entry["group"] for entry in groups_document["entries"]
                if entry.get("group")}
    boxes = corpus_tools_labels(arguments.labels)

    missing_group = sorted(row["sample_id"] for row in rows if row["sample_id"] not in group_of)
    if missing_group:
        raise SystemExit(f"{len(missing_group)} captures have no declared group: {missing_group[:3]}")
    missing_box = sorted(row["sample_id"] for row in rows if row["image"] not in boxes)
    if missing_box:
        raise SystemExit(f"{len(missing_box)} captures have no label file: {missing_box[:3]}")

    evidence = EVIDENCE.format(groups_sha256=groups_document["sha256"])
    if len(evidence) > 2048:
        raise SystemExit("evidence line exceeds the corpus field budget")

    written, per_group = 0, {}
    manifest_rows = []
    for row in rows:
        sample_id = row["sample_id"]
        size = window(image_root / row["image"])
        lattice = box_lattice(boxes[row["image"]]["board"], size)
        document_path = annotation_root / f"{sample_id}.json"
        # LF on every host: the digest this row records must be the bytes a reader hashes.
        text = document(sample_id, lattice).to_json()
        if not arguments.check:
            annotation_root.mkdir(parents=True, exist_ok=True)
            document_path.write_text(text, encoding="utf-8", newline="\n")
            written += 1
            if digest(document_path) != hashlib.sha256(text.encode()).hexdigest():
                raise SystemExit(f"annotation bytes moved on write: {document_path}")
        row = dict(row)
        row["annotation"] = document_path.name
        row["annotation_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        row["groups"] = dict(row["groups"], client_family=group_of[sample_id])
        row["permission"] = dict(row["permission"], training=True, evaluation=True, evidence=evidence)
        row["review"] = dict(row["review"], status="draft")
        manifest_rows.append(row)
        per_group[group_of[sample_id]] = per_group.get(group_of[sample_id], 0) + 1

    if not arguments.check:
        header_line = json.dumps(header, sort_keys=True) + "\n"
        body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows)
        arguments.manifest.write_text(header_line + body, encoding="utf-8", newline="\n")

    report = {
        "status": "checked" if arguments.check else "written",
        "manifest": str(arguments.manifest.relative_to(ROOT)),
        "manifest_sha256": digest(arguments.manifest) if not arguments.check
                           else hashlib.sha256(arguments.manifest.read_bytes()).hexdigest(),
        "groups_source": str(arguments.groups.relative_to(ROOT)),
        "groups_sha256": groups_document["sha256"],
        "annotations": str(annotation_root),
        "documents_written": written,
        "records": len(manifest_rows),
        "convention": CONVENTION,
        "permission": {"training": True, "evaluation": True, "review_status": "draft"},
        "per_group": dict(sorted(per_group.items(), key=lambda pair: -pair[1])),
        "scope": "Lattice supervision only: 200 null cells, unknown layers, needs_review, no model.",
    }
    # The corpus validator is the authority on the record shape; run it on what was written.
    if not arguments.check:
        audit = corpus_tools.audit(arguments.manifest)
        report["corpus_audit"] = {key: audit.report()[key] for key in ("status", "records", "drafts", "errors")}
        if audit.report()["status"] != "passed":
            raise SystemExit(f"corpus audit refused the written manifest: {audit.report()['errors'][:2]}")
    text = json.dumps(report, indent=1, sort_keys=True)
    print(text)
    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(text + "\n", encoding="utf-8")
    return 0


EXPORT_NAME = re.compile(r"^(?:[0-9a-fA-F]{8}-)?Screenshot_(\d{4}-\d{2}-\d{2})_(\d{6})$")


def corpus_tools_labels(export: Path):
    """`{image name: {class: [cx, cy, w, h]}}` from a YOLO export root.

    The export stores classes at its root and one label file per image in `labels/`, named
    `<8 hex>-Screenshot_YYYY-MM-DD_HHMMSS.txt` for the screenshot `Screenshot YYYY-MM-DD HHMMSS.png`.
    """
    classes_path = export / "classes.txt"
    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if "board" not in classes:
        raise SystemExit(f"no board class in {classes_path}")
    found = {}
    for path in sorted((export / "labels").glob("*.txt")):
        match = EXPORT_NAME.match(path.stem)
        if match is None:
            continue
        boxes = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            boxes[classes[int(parts[0])]] = [float(value) for value in parts[1:]]
        if "board" in boxes:
            found[f"Screenshot {match.group(1)} {match.group(2)}.png"] = boxes
    return found


if __name__ == "__main__":
    raise SystemExit(main())
