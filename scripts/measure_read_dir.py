"""Measure the release directory read: selection, exclusions and three interleaved arms.

The same 25 renders are read three ways in every round: through the tool's batch
entry in this process, through it in a fresh process, and through the `read`
command. The command and the fresh process do the same work as a user's first run;
the in-process arm has whatever state this process already holds. The report either
closes the gap or names which arm differs, with the rule stated in the script and
quoted in docs/READ_TOOL.md. No budget is judged here.
"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_read_batch import matrix  # the hostile-input matrix, re-run under this rule
from tetris_vision.dataset import generate
from tetris_vision.tool import batch_document, batch_exit, collect_inputs, peak_rss_bytes

ROUNDS = 3
AGREEMENT = 0.10


def summarize(arm, document, wall):
    return {"arm": arm, "wall_seconds": round(wall, 3),
            "median_image_ms": document["runtime"]["median_latency_ms"],
            "peak_rss_bytes": document["runtime"]["peak_rss_bytes"],
            "images": document["summary"]["images"],
            "excluded": document["summary"]["excluded"],
            "exit": batch_exit(document)}


def arm_in_process(directory, checkpoint, threads):
    started = time.perf_counter()
    document = batch_document([directory], checkpoint=checkpoint, threads=threads)
    return summarize("in-process", document, time.perf_counter()-started)


def arm_process(arm, command, report, traceback_check=True):
    report.unlink(missing_ok=True)
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    wall = time.perf_counter()-started
    if not report.is_file():
        raise SystemExit(f"{arm} wrote no document: {result.stderr[-400:]}")
    document = json.loads(report.read_text(encoding="utf-8"))
    row = summarize(arm, document, wall)
    row["process_exit"] = result.returncode
    if traceback_check:
        row["traceback"] = "Traceback" in result.stderr
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(prog="measure-read-dir")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=5, help="5 groups of 5 renders = 25 images")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    scratch = Path(tempfile.mkdtemp(prefix="read-dir-"))
    output = scratch/"output"
    summary = generate(output, count=args.groups, seed=args.seed, profile="diverse")
    helper = Path(__file__).resolve().parent/"read_dir_api.py"
    rounds = []
    for index in range(ROUNDS):
        arms = {}
        order = ("in-process", "fresh-process", "cli")
        if index % 2:
            order = tuple(reversed(order))
        for arm in order:
            if arm == "in-process":
                arms[arm] = arm_in_process(output, args.checkpoint, args.threads)
            elif arm == "fresh-process":
                report = scratch/f"round-{index+1}-fresh.json"
                arms[arm] = arm_process(arm, [sys.executable, "-X", "utf8", str(helper),
                                              "--directory", str(output),
                                              "--checkpoint", str(args.checkpoint),
                                              "--report", str(report),
                                              "--threads", str(args.threads)], report)
            else:
                report = scratch/f"round-{index+1}-cli.json"
                arms[arm] = arm_process(arm, [sys.executable, "-X", "utf8", "-m",
                                              "tetris_vision", "read", str(output),
                                              "--checkpoint", str(args.checkpoint),
                                              "--out", str(report),
                                              "--threads", str(args.threads)], report)
        rounds.append({"round": index+1, "order": list(order), "arms": arms})
    renders = sorted(path.resolve() for path in output.rglob("image.png"))
    spawns = []
    for index, image in enumerate(renders):
        report = scratch/f"spawn-{index}.json"
        report.unlink(missing_ok=True)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-X", "utf8", "-m", "tetris_vision", "read",
                                 str(image), "--checkpoint", str(args.checkpoint),
                                 "--out", str(report), "--threads", str(args.threads)],
                                capture_output=True, text=True)
        wall = time.perf_counter()-started
        document = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
        spawns.append({"image": image.name, "wall_seconds": round(wall, 3),
                       "exit": result.returncode,
                       "traceback": "Traceback" in result.stderr,
                       "peak_rss_bytes": (document["runtime"]["peak_rss_bytes"]
                                          if document else None)})
    spawn_walls = [row["wall_seconds"] for row in spawns]
    spawn_peaks = [row["peak_rss_bytes"] for row in spawns if row["peak_rss_bytes"]]
    spawn_arm = {"images": len(spawns),
                 "total_wall_seconds": round(sum(spawn_walls), 3),
                 "mean_wall_seconds": round(statistics.mean(spawn_walls), 3),
                 "median_wall_seconds": round(statistics.median(spawn_walls), 3),
                 "per_image_ms": round(1000*sum(spawn_walls)/len(spawn_walls), 3),
                 "max_child_peak_rss_bytes": max(spawn_peaks) if spawn_peaks else None,
                 "median_child_peak_rss_bytes": (round(statistics.median(spawn_peaks), 1)
                                                 if spawn_peaks else None),
                 "exit_codes": sorted({row["exit"] for row in spawns}),
                 "tracebacks": sum(1 for row in spawns if row["traceback"])}
    corrupt = scratch/"corrupt-auxiliary"
    shutil.copytree(output, corrupt)
    next(corrupt.rglob("mask-*.png")).write_bytes(b"not a mask")
    corrupt_report = scratch/"corrupt-auxiliary.json"
    corrupt_document = {}
    started = time.perf_counter()
    corrupt_result = subprocess.run([sys.executable, "-X", "utf8", "-m", "tetris_vision", "read",
                                    str(corrupt), "--checkpoint", str(args.checkpoint),
                                    "--out", str(corrupt_report), "--threads", str(args.threads)],
                                   capture_output=True, text=True)
    corrupt_wall = time.perf_counter()-started
    if corrupt_report.is_file():
        corrupt_document = json.loads(corrupt_report.read_text(encoding="utf-8"))
    corrupt_case = {"case": "corrupt-auxiliary-page-in-a-generated-directory",
                    "records": len(corrupt_document.get("records", [])),
                    "excluded": corrupt_document.get("summary", {}).get("excluded"),
                    "by_exit": corrupt_document.get("summary", {}).get("by_exit"),
                    "wall_seconds": round(corrupt_wall, 3),
                    "cli_exit": corrupt_result.returncode,
                    "traceback": "Traceback" in corrupt_result.stderr,
                    "document": corrupt_report.is_file()}
    inputs, excluded, rejected = collect_inputs([output])
    medians = {name: statistics.median([row["arms"][name]["median_image_ms"]
                                       for row in rounds])
               for name in ("in-process", "fresh-process", "cli")}
    gaps = [row["arms"]["cli"]["median_image_ms"]
            - row["arms"]["in-process"]["median_image_ms"] for row in rounds]
    fresh_gap = abs(medians["fresh-process"] - medians["cli"])
    same_sign = all(gap > 0 for gap in gaps) or all(gap < 0 for gap in gaps)
    if fresh_gap <= AGREEMENT*medians["cli"]:
        verdict = "closed"
        attribution = ("the command and a fresh process agree within the quoted "
                       f"{AGREEMENT:.0%} rule, so a difference from this process is the "
                       "state this process already holds, not the command's per-image work")
    else:
        verdict = "open"
        attribution = ("the command differs from a fresh process by more than the quoted "
                       f"{AGREEMENT:.0%} rule: the command's per-image path needs inspecting")
    report = {"status": "measured", "tool": "tetris-state-vision", "threads": args.threads,
              "device": "cpu", "rule": {"rounds": ROUNDS,
                                        "agreement": AGREEMENT,
                                        "order": "the three arms alternate order each round"},
              "images": {"directory": str(output), "groups": args.groups,
                         "generator_seed": args.seed, "generated": summary["images"],
                         "renders": len(inputs),
                         "excluded": len(excluded),
                         "excluded_reasons": ({reason: sum(1 for entry in excluded
                                                           if entry["reason"] == reason)
                                               for reason in {entry["reason"]
                                                              for entry in excluded}}),
                         "rejected": len(rejected)},
              "rounds": rounds,
              "malformed_matrix": matrix(scratch, args.checkpoint, str(renders[0]), args.threads),
              "corrupt_auxiliary": corrupt_case,
              "per_image_processes": spawn_arm,
              "medians": medians,
              "comparison": {"cli_median_ms": medians["cli"],
                             "in_process_median_ms": medians["in-process"],
                             "fresh_process_median_ms": medians["fresh-process"],
                             "gap_cli_minus_in_process_ms": round(medians["cli"]
                                                                 - medians["in-process"], 3),
                             "gap_cli_minus_fresh_ms": round(medians["cli"]
                                                             - medians["fresh-process"], 3),
                             "per_round_gaps_ms": [round(gap, 3) for gap in gaps],
                             "gaps_same_sign": same_sign,
                             "verdict": verdict, "attribution": attribution,
                             "batch_per_image_ms": round(
                                 1000*statistics.median([row["arms"]["cli"]["wall_seconds"]
                                                         for row in rounds])/25, 3),
                             "spawn_per_image_ms": spawn_arm["per_image_ms"],
                             "spawn_over_batch": round(spawn_arm["per_image_ms"]
                                                       /(1000*statistics.median([
                                                           row["arms"]["cli"]["wall_seconds"]
                                                           for row in rounds])/25), 3)},
              "peak_rss_bytes": peak_rss_bytes()}
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
