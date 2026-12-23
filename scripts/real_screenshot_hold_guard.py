"""Score the four repo-local guard fixtures with the clean read and compare per frame.

This is the tracked instrument for the hold-band guard evidence.  It runs the shipped
clean read through `scripts/eval_independent_clean.py` on the four repo-local guard
fixtures, writes one per-frame report per fixture, and compares every frame against a
baseline directory of earlier per-frame reports (by default the committed 0.5.9 evidence
in `docs/evidence/event-r2-r1/`).  The comparison records exact and hold-exact regressions
and gains per fixture, plus any changed frame record, so the "no previously exact frame
becomes inexact" bar is measured rather than asserted.

No threshold, weight or per-frame override is set here.  The script exits 1 when an
evaluator fails, a baseline fixture hash differs from the current fixture hash (stale
baseline), a fixture report is dirty or from a different head, or any frame records a
parser error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import eval_independent_clean as evaluator  # noqa: E402

FIXTURES = (
    ("calibration-r2", "calibration-r2-expected.json"),
    ("holdout-r1", "holdout-r1-expected.json"),
    ("holdout-r2", "holdout-r2-expected.json"),
    ("robustness-r1", "robustness-r1-expected.json"),
)
BASE = ROOT / "data" / "real-clean-benchmark"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def frame_view(record):
    return {
        "exact": bool(record.get("exact")),
        "board_exact": bool(record.get("board", {}).get("exact")),
        "queue_exact": bool(record.get("queue", {}).get("exact")),
        "hold_exact": bool(record.get("hold", {}).get("exact")),
        "hold_predicted": record.get("hold", {}).get("predicted"),
        "active_exact": bool(record.get("active", {}).get("exact")),
        "ghost_exact": bool(record.get("ghost", {}).get("exact")),
    }


def compare(before, after):
    changed = []
    exact_regressions = []
    exact_gains = []
    hold_regressions = []
    hold_gains = []
    for sample_id in before:
        was, now = before[sample_id], after[sample_id]
        fields = {key: {"before": was[key], "after": now[key]}
                  for key in was if was[key] != now[key]}
        if fields:
            changed.append({"sample_id": sample_id, "fields": fields})
        if was["exact"] and not now["exact"]:
            exact_regressions.append(sample_id)
        if not was["exact"] and now["exact"]:
            exact_gains.append(sample_id)
        if was["hold_exact"] and not now["hold_exact"]:
            hold_regressions.append(sample_id)
        if not was["hold_exact"] and now["hold_exact"]:
            hold_gains.append(sample_id)
    return {
        "changed_frames": changed,
        "exact_regressions": exact_regressions,
        "exact_gains": exact_gains,
        "hold_regressions": hold_regressions,
        "hold_gains": hold_gains,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "docs" / "evidence" / "event-r2-r1")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs" / "exp233-hold-guard-r2")
    parser.add_argument("--summary", type=Path, default=ROOT / "runs" / "exp233-hold-guard-r2.json")
    parser.add_argument("--as-labelled", action="store_true",
                        help="score the fixtures as first labelled, without label-corrections-r1")
    arguments = parser.parse_args(argv)

    summary = {
        "format": "real-screenshot-hold-guard-1",
        "baseline_dir": repo_path(arguments.baseline_dir),
        "label_corrections": not arguments.as_labelled,
        "fixtures": {},
        "provenance_errors": [],
        "totals": {"frames": 0, "exact": 0, "hold_exact": 0, "exact_regressions": 0,
                   "exact_gains": 0, "hold_regressions": 0, "hold_gains": 0,
                   "parser_errors": 0},
    }
    heads = set()
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in FIXTURES:
        report_path = arguments.work_dir / f"{name}.json"
        code = evaluator.main(["--fixture", str(BASE / filename),
                               "--report", str(report_path), "--quiet",
                               *([] if arguments.as_labelled else ["--label-corrections"])])
        if code != 0:
            raise SystemExit(f"{name}: evaluator returned {code}")
        data = json.loads(report_path.read_text(encoding="utf-8"))
        git = data.get("git") or {}
        heads.add((git.get("head"), bool(git.get("dirty"))))
        if git.get("dirty"):
            summary["provenance_errors"].append(f"{name}: fixture report is dirty")
        parser_errors = [row["sample_id"] for row in data["frames"] if "parser_error" in row]
        baseline_path = arguments.baseline_dir / f"{name}.json"
        entry = {
            "frames": len(data["frames"]),
            "exact": sum(1 for row in data["frames"] if row["exact"]),
            "hold_exact": sum(1 for row in data["frames"] if row["hold"]["exact"]),
            "parser_errors": len(parser_errors),
            "fixture_sha256": data["fixture_sha256"],
            "clean_py_sha256": data["current_parser"]["clean_py_sha256"],
            "git": git,
            "report": repo_path(report_path),
        }
        current = {row["sample_id"]: frame_view(row) for row in data["frames"]}
        if not baseline_path.is_file():
            summary["provenance_errors"].append(f"{name}: baseline report missing: {repo_path(baseline_path)}")
        else:
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            entry["baseline_report"] = repo_path(baseline_path)
            entry["baseline_fixture_sha256"] = baseline.get("fixture_sha256")
            entry["baseline_exact"] = sum(1 for row in baseline["frames"] if row["exact"])
            entry["baseline_hold_exact"] = sum(1 for row in baseline["frames"] if row["hold"]["exact"])
            if baseline.get("fixture_sha256") != data["fixture_sha256"]:
                summary["provenance_errors"].append(
                    f"{name}: baseline fixture hash differs from current fixture hash")
            before = {row["sample_id"]: frame_view(row) for row in baseline["frames"]}
            if set(before) != set(current):
                summary["provenance_errors"].append(f"{name}: baseline and current sample ids differ")
            else:
                entry.update(compare(before, current))
        summary["fixtures"][name] = entry
        totals = summary["totals"]
        totals["frames"] += entry["frames"]
        totals["exact"] += entry["exact"]
        totals["hold_exact"] += entry["hold_exact"]
        totals["parser_errors"] += entry["parser_errors"]
        for key in ("exact_regressions", "exact_gains", "hold_regressions", "hold_gains"):
            totals[key] += len(entry.get(key, []))
    if len(heads) > 1:
        summary["provenance_errors"].append(f"fixture reports come from {len(heads)} different git states")
    summary["git"] = {"head": next(iter(heads))[0], "dirty": any(dirty for _, dirty in heads)}
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    if summary["provenance_errors"] or summary["totals"]["parser_errors"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
