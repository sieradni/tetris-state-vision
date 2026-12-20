"""Read-only analysis of why the clean confidence envelope refuses clean real screenshots.

The script reads only committed reports and fixtures: the stored confidence features of
the video-match r1/r2 clean readings, the calibration-r2 feature table and the stored
r5 reports for the other fixtures and holdouts.  It computes the counterfactual verdicts
for removing one gate at a time with the unchanged `clean-confidence-r5` model, and it
runs the read-only pixel probe on three representative video frames to localize the
off-grid edge runs.  It changes no rule, feature or parser output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tetris_vision.clean_confidence as confidence
from probe_confidence_gates import probe


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def failure_probability(features):
    logit = confidence.BIAS
    for name in confidence.FEATURES:
        logit += confidence.COEFFICIENTS[name] * (float(features[name]) - confidence.MEAN[name]) / confidence.SCALE[name]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


def load_video(report_path: Path, fixture_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    truth = {frame["sample_id"]: frame for frame in fixture["frames"]}
    rows = []
    for frame in report["frames"]:
        features = frame["confidence"]["features"]
        expected = truth[frame["sample_id"]]
        rows.append({
            "sample_id": frame["sample_id"],
            "exact": bool(frame["exact"]),
            "features": features,
            "gates": confidence.gate_reasons(features),
            "failure_probability": failure_probability(features),
            "truth_active_present": expected["active"].get("piece") is not None,
            "truth_ghost_present": expected["ghost"].get("piece") is not None,
            "read_active_present": features["active_present"] >= 0.5,
            "read_ghost_present": features["ghost_present"] >= 0.5,
        })
    return rows


def load_report(report_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = []
    for frame in report["frames"]:
        confidence_block = frame.get("confidence") or {}
        features = confidence_block.get("features")
        if not features:
            continue
        rows.append({
            "sample_id": frame["sample_id"],
            "exact": bool(frame["exact"]),
            "features": features,
            "gates": confidence.gate_reasons(features),
            "failure_probability": failure_probability(features),
        })
    return rows


def load_calibration(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in raw["rows"]:
        if not row.get("has_clean_state"):
            continue
        features = row["features"]
        rows.append({
            "sample_id": row["sample_id"],
            "exact": bool(row["exact"]),
            "features": features,
            "gates": confidence.gate_reasons(features),
            "failure_probability": failure_probability(features),
            "transform_kind": row["transform"]["kind"],
        })
    return rows


def summarize_video(rows):
    gate_counts = {}
    for row in rows:
        for reason in row["gates"]:
            gate_counts[reason] = gate_counts.get(reason, 0) + 1
    probabilities = sorted(row["failure_probability"] for row in rows)
    absent = [row for row in rows if not row["read_active_present"] and not row["read_ghost_present"]]
    present = [row for row in rows if row["read_active_present"]]
    offgrid_run = [row["features"]["offgrid_run_max_cells"] for row in rows]
    offgrid_runs = [row["features"]["offgrid_long_runs"] for row in rows]
    return {
        "frames": len(rows),
        "exact": sum(1 for row in rows if row["exact"]),
        "gate_reason_counts": dict(sorted(gate_counts.items())),
        "absence": {
            "read_absent_active_and_ghost": len(absent),
            "truth_absent_active_and_ghost": sum(
                1 for row in absent if not row["truth_active_present"] and not row["truth_ghost_present"]),
            "sample_ids": [row["sample_id"] for row in absent],
            "failure_probability_min": round(min(row["failure_probability"] for row in absent), 6) if absent else None,
            "failure_probability_max": round(max(row["failure_probability"] for row in absent), 6) if absent else None,
        },
        "active_present_frames": {
            "frames": len(present),
            "below_threshold": sum(1 for row in present if row["failure_probability"] < confidence.THRESHOLD),
            "failure_probability_min": round(min(row["failure_probability"] for row in present), 6) if present else None,
            "failure_probability_median": round(probabilities_median([row["failure_probability"] for row in present]), 6) if present else None,
            "failure_probability_max": round(max(row["failure_probability"] for row in present), 6) if present else None,
        },
        "failure_probability": {
            "min": round(probabilities[0], 6),
            "median": round(probabilities_median(probabilities), 6),
            "max": round(probabilities[-1], 6),
            "below_threshold": sum(1 for value in probabilities if value < confidence.THRESHOLD),
            "threshold": confidence.THRESHOLD,
        },
        "offgrid": {
            "run_max_cells_min": round(min(offgrid_run), 6),
            "run_max_cells_max": round(max(offgrid_run), 6),
            "long_runs_min": int(min(offgrid_runs)),
            "long_runs_max": int(max(offgrid_runs)),
        },
    }


def probabilities_median(values):
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


def counterfactual(rows, dropped):
    accepted = []
    for row in rows:
        remaining = [gate for gate in row["gates"] if gate not in dropped]
        if remaining:
            continue
        if row["failure_probability"] < confidence.THRESHOLD:
            accepted.append(row)
    false_confident = [row["sample_id"] for row in accepted if not row["exact"]]
    return {
        "accepted": len(accepted),
        "accepted_exact": len(accepted) - len(false_confident),
        "false_confident": len(false_confident),
        "false_confident_ids": false_confident,
    }


def calibration_absence(rows):
    buckets = {}
    for row in rows:
        key = (int(row["features"]["active_present"] >= 0.5),
               int(row["features"]["ghost_present"] >= 0.5))
        entry = buckets.setdefault("%d-%d" % key, {
            "rows": 0, "exact": 0, "inexact": 0, "transform_kinds": {},
            "gated": 0, "sample_ids_exact": [],
        })
        entry["rows"] += 1
        if row["exact"]:
            entry["exact"] += 1
            entry["sample_ids_exact"].append(row["sample_id"])
        else:
            entry["inexact"] += 1
        if row["gates"]:
            entry["gated"] += 1
        kind = row["transform_kind"]
        entry["transform_kinds"][kind] = entry["transform_kinds"].get(kind, 0) + 1
    for entry in buckets.values():
        entry["transform_kinds"] = dict(sorted(entry["transform_kinds"].items()))
    return {"buckets_active_present_ghost_present": dict(sorted(buckets.items()))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)

    sources = {
        "video_r1_report": ROOT / "docs/evidence/video-match-r1/after.json",
        "video_r1_fixture": ROOT / "data/real-clean-benchmark/video-match-r1-expected.json",
        "video_r2_report": ROOT / "docs/evidence/video-match-r2/after-refined.json",
        "video_r2_fixture": ROOT / "data/real-clean-benchmark/video-match-r2-expected.json",
        "calibration_features": ROOT / "docs/evidence/clean-confidence-r5/calibration-features.json",
        "holdout_r1_report": ROOT / "docs/evidence/real-clean-holdout-r2/holdout-r1-r5.json",
        "robustness_r1_report": ROOT / "docs/evidence/real-clean-holdout-r2/robustness-r1-r5.json",
        "independent_r2_report": ROOT / "docs/evidence/real-clean-holdout-r2/independent-r2-r5.json",
        "independent_r3_report": ROOT / "docs/evidence/real-clean-holdout-r2/independent-r3-r5.json",
        "holdout_r2_report": ROOT / "docs/evidence/real-clean-holdout-r2/post-r5.json",
    }
    video_r1 = load_video(sources["video_r1_report"], sources["video_r1_fixture"])
    video_r2 = load_video(sources["video_r2_report"], sources["video_r2_fixture"])
    datasets = {
        "calibration-r2": load_calibration(sources["calibration_features"]),
        "video-r1": video_r1,
        "video-r2": video_r2,
        "holdout-r1": load_report(sources["holdout_r1_report"]),
        "robustness-r1": load_report(sources["robustness_r1_report"]),
        "independent-r2": load_report(sources["independent_r2_report"]),
        "independent-r3": load_report(sources["independent_r3_report"]),
        "holdout-r2": load_report(sources["holdout_r2_report"]),
    }
    variants = {
        "current": set(),
        "drop_active_missing": {"envelope-gate:active-missing"},
        "drop_ghost_missing": {"envelope-gate:ghost-missing"},
        "drop_active_and_ghost_missing": {
            "envelope-gate:active-missing", "envelope-gate:ghost-missing"},
        "drop_occlusion_boundary": {"envelope-gate:occlusion-boundary"},
        "drop_occlusion_and_active_ghost_missing": {
            "envelope-gate:occlusion-boundary", "envelope-gate:active-missing",
            "envelope-gate:ghost-missing"},
    }
    gate_counterfactual = {}
    for name, rows in datasets.items():
        gate_counterfactual[name] = {
            "frames_with_features": len(rows),
            "exact": sum(1 for row in rows if row["exact"]),
            "gated": sum(1 for row in rows if row["gates"]),
            "variants": {label: counterfactual(rows, dropped) for label, dropped in variants.items()},
            "gate_reason_counts": summarize_gate_counts(rows),
        }

    localized = []
    for image in ("t015_L.png", "t015_R.png", "t215_L.png"):
        path = ROOT / "data/real-clean-benchmark/video-match-r2" / image
        record = probe(path, max_runs=6)
        localized.append({
            "image": image,
            "image_sha256": sha256(path),
            "gates": record["gates"],
            "lattice": record["lattice"],
            "board_box": record["board_box"],
            "offgrid_features": record["offgrid_features"],
            "overlay_cell_mask_calls": record["overlay_cell_mask_calls"],
            "overlay_cells": record["overlay_cells"],
            "run_count": record["run_count"],
            "top_runs": record["runs"],
            "actual": record["actual"],
        })

    report = {
        "format": "clean-confidence-real-screenshots-analysis-1",
        "git": git_state(),
        "confidence_model": confidence.MODEL_VERSION,
        "confidence_threshold": confidence.THRESHOLD,
        "sources": {name: {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                           "sha256": sha256(path)} for name, path in sources.items()},
        "video": {
            "r1": summarize_video(video_r1),
            "r2": summarize_video(video_r2),
            "combined": summarize_video(video_r1 + video_r2),
        },
        "calibration_absence": calibration_absence(datasets["calibration-r2"]),
        "gate_counterfactual": gate_counterfactual,
        "localization": localized,
    }
    text = json.dumps(report, indent=1) + "\n"
    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({
        "git": report["git"],
        "video_combined": report["video"]["combined"],
        "counterfactual_false_confident": {
            name: {label: value["false_confident"]
                   for label, value in data["variants"].items()}
            for name, data in gate_counterfactual.items()},
        "localization_frames": [
            {"image": entry["image"], "gates": entry["gates"],
             "overlay_cells": len(entry["overlay_cells"]),
             "top_run": entry["top_runs"][0] if entry["top_runs"] else None,
             "top_runs": entry["top_runs"][:3]}
            for entry in localized],
    }, indent=1))
    return 0


def summarize_gate_counts(rows):
    counts = {}
    for row in rows:
        for reason in row["gates"]:
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    raise SystemExit(main())
