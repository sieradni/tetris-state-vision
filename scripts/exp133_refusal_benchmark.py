"""EXP-133: does the read refuse where the owner said the image is ambiguous?

The owner's `26` notes say what a person saw on those boards - `invis mod` pieces at low opacity,
attack text drawn over the board, an active piece resting flush with the stack.  They are the only
accuracy-shaped supervision the captures carry, and they are used here as a **refusal** benchmark:
on a board a person called ambiguous, does the read leave the slot unknown, or does it settle cells
it cannot see?

Refusal is read from the document itself, never from a note:

    refused_cells  = cells whose occupied is null            (0..200)
    layer_refused  = active or ghost status is "unknown"/"cropped"
    review         = decision is needs_review

A note never becomes a cell label, a corpus label or a score.

Kill, stated before the run: below `0.10` more refused cells on the noted boards than on the
unnoted ones, the notes cannot serve as refusal supervision, and a rate that is lower on the noted
boards than on the unnoted ones refuses it outright.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import open_image, read_image
import corpus_tools

MARGIN = 0.10


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/real-pilot-drafts/manifest.jsonl")
    parser.add_argument("--groups", type=Path, default=ROOT / "runs/classify/groups.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp133-refusal-benchmark.json")
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args(argv)

    header, rows = corpus_tools.load_manifest(arguments.manifest, corpus_tools.Limits())
    image_root = Path(header["image_root"])
    groups = json.loads(arguments.groups.read_text(encoding="utf-8"))
    note_of = {entry["sample_id"]: (entry.get("note") or "") for entry in groups["entries"]}
    group_of = {entry["sample_id"]: entry.get("group") for entry in groups["entries"]}
    model = ImageParser.from_checkpoint(arguments.checkpoint)

    started = time.perf_counter()
    boards = []
    for index, row in enumerate(rows, 1):
        document = read_image(model, open_image(image_root / row["image"]), threads=arguments.threads)
        state = document["state"]
        cells = [cell for line in state["board"]["rows"] for cell in line] if state.get("board") else []
        note = note_of.get(row["sample_id"], "")
        boards.append({
            "sample_id": row["sample_id"], "group": group_of.get(row["sample_id"]),
            "noted": bool(note), "note": note or None,
            "decision": state["decision"],
            "refused_cells": sum(1 for cell in cells if cell["occupied"] is None),
            "cells": len(cells),
            "active_status": state["active"]["status"],
            "ghost_status": state["ghost"]["status"],
            "layer_refused": (state["active"]["status"] in {"unknown", "cropped"}
                              or state["ghost"]["status"] in {"unknown", "cropped"}),
        })
        if index % 40 == 0:
            print(f"  {index}/{len(rows)} boards read", flush=True)
    seconds = time.perf_counter() - started

    noted = [board for board in boards if board["noted"]]
    plain = [board for board in boards if not board["noted"]]

    def rate(entries, key):
        return sum(entry[key] for entry in entries) / len(entries) if entries else 0.0

    def cell_rate(entries):
        total = sum(entry["cells"] for entry in entries)
        return sum(entry["refused_cells"] for entry in entries) / total if total else 0.0

    summary = {
        "noted": {"boards": len(noted), "mean_refused_cells": rate(noted, "refused_cells"),
                  "refused_cell_rate": cell_rate(noted),
                  "layer_refused": rate(noted, "layer_refused"),
                  "review_rate": sum(1 for entry in noted if entry["decision"] == "needs_review") / len(noted)},
        "unnoted": {"boards": len(plain), "mean_refused_cells": rate(plain, "refused_cells"),
                    "refused_cell_rate": cell_rate(plain),
                    "layer_refused": rate(plain, "layer_refused"),
                    "review_rate": sum(1 for entry in plain if entry["decision"] == "needs_review") / len(plain)},
    }
    difference = summary["noted"]["refused_cell_rate"] - summary["unnoted"]["refused_cell_rate"]
    verdict = ("notes-serve-as-refusal-supervision"
               if difference >= MARGIN else
               "notes-cannot-serve: the read settles every cell whether or not a person called the board ambiguous")
    report = {
        "experiment": "EXP-133",
        "question": "does the read refuse where the owner said the image is ambiguous?",
        "git": git_state(),
        "notes_source": {"path": str(arguments.groups.relative_to(ROOT)),
                         "sha256": groups["sha256"]},
        "population": {"boards": len(boards), "noted": len(noted), "unnoted": len(plain)},
        "summary": summary,
        "refused_cell_rate_difference": difference,
        "kill": {"rule": f"the noted boards must carry at least {MARGIN} more refused-cell share than the unnoted",
                 "verdict": verdict},
        "notes_echoed": sorted({entry["note"] for entry in noted if entry["note"]}),
        "seconds": round(seconds, 3),
        "boards": boards,
        "scope": ("A refusal benchmark. A note is a person's description of an image, never a cell "
                  "label; nothing here is trained on and no occupancy is claimed."),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in ("population", "summary",
                                                   "refused_cell_rate_difference", "kill", "seconds")},
                     indent=1))
    print(f"report: {arguments.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
