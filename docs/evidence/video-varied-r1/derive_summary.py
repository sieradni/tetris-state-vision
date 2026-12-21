"""Derive the tier/video/frame summary from the frozen baseline report and fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "data/real-clean-benchmark/video-varied-r1-expected.json"
REPORT = ROOT / "docs/evidence/video-varied-r1/baseline.json"
OUT = ROOT / "docs/evidence/video-varied-r1/summary.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    n = len(rows)
    tp = sum(r["board"]["tp"] for r in rows)
    fp = sum(r["board"]["fp"] for r in rows)
    fn = sum(r["board"]["fn"] for r in rows)
    tn = sum(r["board"]["tn"] for r in rows)
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    slots = [x for r in rows for x in r["queue"]["slots"]]
    taxonomy = {}
    for r in rows:
        for name in r["failures"]:
            taxonomy[name] = taxonomy.get(name, 0) + 1
    visible_cells = sum(r["board"].get("visible_cells", 200) for r in rows)
    return {
        "frames": n,
        "exact": sum(r["exact"] for r in rows),
        "exact_rate": round(sum(r["exact"] for r in rows) / n, 4),
        "board": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": round(f1, 4),
            "accuracy": round((tp + tn) / (200 * n), 4),
            "exact_boards": sum(r["board"]["exact"] for r in rows),
            "visible_accuracy": round(sum(r["board"].get("visible_correct", 0) for r in rows)
                                      / max(1, visible_cells), 4),
            "visible_exact_boards": sum(r["board"].get("visible_exact", False) for r in rows),
        },
        "queue": {"slot_accuracy": round(sum(slots) / len(slots), 4) if slots else 0.0,
                  "exact_boards": sum(r["queue"]["exact"] for r in rows)},
        "hold": {"exact_boards": sum(r["hold"]["exact"] for r in rows)},
        "active": {"exact_boards": sum(r["active"]["exact"] for r in rows),
                   "identity": sum(r["active"]["identity"] for r in rows),
                   "cells": sum(r["active"]["cells"] for r in rows)},
        "ghost": {"exact_boards": sum(r["ghost"]["exact"] for r in rows),
                  "identity": sum(r["ghost"]["identity"] for r in rows),
                  "cells": sum(r["ghost"]["cells"] for r in rows)},
        "mean_corner_error_cells": round(sum(r["frame_error_cells"] or 0 for r in rows) / n, 4),
        "failure_taxonomy": dict(sorted(taxonomy.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    fixture_path, report_path, out_path = args.fixture, args.report, args.out
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tier_by = {f["sample_id"]: f["tier"] for f in fixture["frames"]}
    family_by = {f["sample_id"]: f["client_family"] for f in fixture["frames"]}
    group_by = {f["sample_id"]: f["group_id"] for f in fixture["frames"]}
    records = report["frames"]
    tiers = {t: aggregate([r for r in records if tier_by[r["sample_id"]] == t])
             for t in ("clear-video", "wild-video")}
    videos = {}
    for group in sorted(set(group_by.values())):
        rows = [r for r in records if group_by[r["sample_id"]] == group]
        videos[group] = {
            "frames": len(rows), "tier": tier_by[rows[0]["sample_id"]],
            "client_family": family_by[rows[0]["sample_id"]],
            "exact": sum(r["exact"] for r in rows),
            "board_exact": sum(r["board"]["exact"] for r in rows),
            "queue_exact": sum(r["queue"]["exact"] for r in rows),
            "hold_exact": sum(r["hold"]["exact"] for r in rows),
            "active_exact": sum(r["active"]["exact"] for r in rows),
            "ghost_exact": sum(r["ghost"]["exact"] for r in rows),
            "sample_ids": [r["sample_id"] for r in rows],
        }
    per_frame = []
    for r in records:
        sid = r["sample_id"]
        per_frame.append({
            "sample_id": sid, "tier": tier_by[sid], "client_family": family_by[sid],
            "group_id": group_by[sid], "exact": r["exact"], "failures": r["failures"],
            "frame_error_cells": r["frame_error_cells"], "board_exact": r["board"]["exact"],
            "board_fp": r["board"]["fp"], "board_fn": r["board"]["fn"],
            "board_refused": r["board"]["refused_cells"],
            "queue_exact": r["queue"]["exact"], "hold_exact": r["hold"]["exact"],
            "active_exact": r["active"]["exact"], "ghost_exact": r["ghost"]["exact"],
            "occluded_errors": len(r["board"].get("occluded_errors", [])),
        })
    try:
        source_report = str(report_path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        source_report = str(report_path)
    summary = {
        "source_report": source_report,
        "source_report_sha256": sha(report_path),
        "fixture_sha256": sha(fixture_path),
        "overall": aggregate(records),
        "tiers": tiers,
        "videos": videos,
        "per_frame": per_frame,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {out_path} sha256={sha(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
