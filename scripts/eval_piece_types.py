"""Score clean-read board piece types against the frozen agent-read piece-types fixture.

The fixture `data/real-clean-benchmark/piece-types-r1-expected.json` records, for 30 real
screenshots with dev/test splits, the locked board occupancy and the piece type of every
locked cell read by vision agents from enlarged board crops and panel colours before any
parser run.  This script runs the shipped read path (`tetris_vision.tool.read_image`) and
reports per-cell type accuracy, garbage accuracy, refusal/unknown rate, the confusion
matrix, occupancy preservation and per-frame exactness.  No threshold, weight or frame
override is set here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from tetris_vision.runtime import ImageParser
from tetris_vision.tool import read_image

DEFAULT_FIXTURE = ROOT / "data" / "real-clean-benchmark" / "piece-types-r1-expected.json"
DEFAULT_CHECKPOINT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
PIECES = "IOTSZJL"


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predicted_rows(state):
    rows = state["board"]["rows"]
    return ["".join(
        "?" if rows[r][c]["occupied"] is None else
        ("." if not rows[r][c]["occupied"] else (rows[r][c]["semantic"] or "U"))
        for c in range(10)) for r in range(20)]


def score_frame(frame, document):
    typed_truth = frame["typed_rows_bottom_first"]
    occupancy_truth = frame["board_rows_bottom_first"]
    rows = document["state"]["board"]["rows"]
    counts = {"typed_truth": 0, "typed_correct": 0, "typed_wrong": 0, "typed_unknown": 0,
              "garbage_truth": 0, "garbage_correct": 0, "garbage_wrong": 0,
              "garbage_unknown": 0, "unlabelled_truth": 0, "false_assertions": 0}
    confusion = {}
    occupancy_errors = []
    predictions = []
    for r in range(20):
        line = []
        for c in range(10):
            truth = typed_truth[r][c]
            expected_occupied = occupancy_truth[r][c] in "#G"
            cell = rows[r][c]
            occupied = cell["occupied"]
            semantic = cell["semantic"]
            if bool(occupied) != expected_occupied or occupied is None:
                occupancy_errors.append([c, r, occupied, expected_occupied])
            if not expected_occupied:
                line.append(".")
                continue
            predicted = semantic if isinstance(semantic, str) else None
            line.append(predicted or "U")
            if truth in PIECES:
                counts["typed_truth"] += 1
                if predicted == truth:
                    counts["typed_correct"] += 1
                elif predicted is None:
                    counts["typed_unknown"] += 1
                else:
                    counts["typed_wrong"] += 1
                key = f"{truth}->{predicted or 'U'}"
                confusion[key] = confusion.get(key, 0) + 1
            elif truth == "G":
                counts["garbage_truth"] += 1
                if predicted == "G":
                    counts["garbage_correct"] += 1
                elif predicted is None:
                    counts["garbage_unknown"] += 1
                else:
                    counts["garbage_wrong"] += 1
                key = f"G->{predicted or 'U'}"
                confusion[key] = confusion.get(key, 0) + 1
            else:  # '?' unlabelled: a type assertion is a false assertion
                counts["unlabelled_truth"] += 1
                if predicted is not None:
                    counts["false_assertions"] += 1
        predictions.append("".join(line))
    record = {
        "sample_id": frame["sample_id"],
        "source_fixture": frame["source_fixture"],
        "split": frame["split"],
        "client_family": frame.get("client_family"),
        "counts": counts,
        "confusion": confusion,
        "occupancy_errors": occupancy_errors,
        "occupancy_exact": not occupancy_errors,
        "typed_exact": counts["typed_truth"] > 0 and counts["typed_correct"] == counts["typed_truth"],
        "garbage_exact": counts["garbage_truth"] == counts["garbage_correct"],
        "predicted_rows_bottom_first": predictions,
        "confidence": document.get("confidence"),
    }
    record["exact"] = (record["occupancy_exact"] and record["typed_exact"]
                       and record["garbage_exact"] and counts["false_assertions"] == 0)
    return record


def aggregate(records):
    keys = ["typed_truth", "typed_correct", "typed_wrong", "typed_unknown",
            "garbage_truth", "garbage_correct", "garbage_wrong", "garbage_unknown",
            "unlabelled_truth", "false_assertions"]
    total = {key: sum(r["counts"][key] for r in records) for key in keys}
    confusion = {}
    for record in records:
        for key, value in record["confusion"].items():
            confusion[key] = confusion.get(key, 0) + value
    typed = total["typed_truth"]
    garbage = total["garbage_truth"]
    typed_accuracy = total["typed_correct"] / typed if typed else 0.0
    typed_coverage = (total["typed_correct"] + total["typed_wrong"]) / typed if typed else 0.0
    garbage_accuracy = total["garbage_correct"] / garbage if garbage else 0.0
    return {
        "frames": len(records),
        "exact_frames": sum(1 for r in records if r["exact"]),
        "occupancy_exact_frames": sum(1 for r in records if r["occupancy_exact"]),
        "typed_exact_frames": sum(1 for r in records if r["typed_exact"]),
        "garbage_exact_frames": sum(1 for r in records if r["garbage_exact"]),
        **total,
        "typed_accuracy": typed_accuracy,
        "typed_coverage": typed_coverage,
        "garbage_accuracy": garbage_accuracy,
        "confusion": dict(sorted(confusion.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    fixture = json.loads(arguments.fixture.read_text(encoding="utf-8"))
    read = ImageParser.from_checkpoint(arguments.checkpoint)
    frames = [f for f in fixture["frames"]
              if arguments.split == "all" or f["split"] == arguments.split]
    started = time.perf_counter()
    records = []
    for frame in frames:
        image = Image.open(ROOT / frame["image"]).convert("RGB")
        document = read_image(read, image, threads=1)
        record = score_frame(frame, document)
        records.append(record)
        if not arguments.quiet:
            c = record["counts"]
            print(f"{frame['split']:4s} {frame['sample_id']:22s} typed {c['typed_correct']}/"
                  f"{c['typed_truth']} garbage {c['garbage_correct']}/{c['garbage_truth']} "
                  f"wrong {c['typed_wrong']} unknown {c['typed_unknown']} "
                  f"occ_exact {record['occupancy_exact']}")
    summary = aggregate(records)
    by_split = {split: aggregate([r for r in records if r["split"] == split])
                for split in sorted({r["split"] for r in records})}
    report = {
        "format": "real-clean-piece-types-report-1",
        "git": git_state(),
        "fixture": str(arguments.fixture.relative_to(ROOT))
        if arguments.fixture.is_relative_to(ROOT) else str(arguments.fixture),
        "fixture_sha256": sha256(arguments.fixture),
        "checkpoint": str(arguments.checkpoint.relative_to(ROOT))
        if arguments.checkpoint.is_relative_to(ROOT) else str(arguments.checkpoint),
        "current_parser": {
            "clean_py_sha256": sha256(ROOT / "src" / "tetris_vision" / "clean.py"),
            "model_id": read.record.get("weights_sha256"),
        },
        "seconds": round(time.perf_counter() - started, 3),
        "summary": summary,
        "by_split": by_split,
        "frames": records,
    }
    print(json.dumps({"summary": summary, "by_split": by_split}, indent=1))
    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=1) + "\n",
                                    encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
