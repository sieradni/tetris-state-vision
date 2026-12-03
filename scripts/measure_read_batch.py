"""Measure the batch read against one process per image, with the hostile-input matrix.

Every figure is a measurement on the machine that ran it, with its thread count
beside it. The spawn arm runs the documented single-image command in its own
process for every image, so it pays the import and the checkpoint load each time;
the batch arm loads once. No budget is judged here: product latency and memory
budgets are not agreed.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from PIL import Image

from tetris_vision.dataset import generate
from tetris_vision.checkpoint import save_checkpoint
from tetris_vision.model import ModelConfig, TetrisStateNet
from tetris_vision.runtime import ImageParser
from tetris_vision.reasons import REASON_EXITS, ReadError
from tetris_vision.tool import (batch_document, batch_exit, open_image, peak_rss_bytes,
                                record_for)


def png_bytes(size=(64, 64), color=(10, 20, 30)):
    import io
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def oversized_png(width=4000, height=4000):
    import struct
    import zlib
    data = bytearray(png_bytes((1, 1)))
    chunk = data.index(b"IHDR")
    struct.pack_into(">II", data, chunk + 4, width, height)
    struct.pack_into(">I", data, chunk + 17, zlib.crc32(bytes(data[chunk:chunk + 17])) & 0xFFFFFFFF)
    return bytes(data)


def cli(input_path, checkpoint, out, threads):
    started = time.perf_counter()
    result = subprocess.run([sys.executable, "-X", "utf8", "-m", "tetris_vision", "read",
                             str(input_path), "--checkpoint", str(checkpoint),
                             "--out", str(out), "--threads", str(threads)],
                            capture_output=True, text=True)
    return result, time.perf_counter() - started


def batch_arm(paths, checkpoint, threads):
    started = time.perf_counter()
    document = batch_document(paths, checkpoint=checkpoint, threads=threads)
    measured = time.perf_counter() - started
    latencies = [record["runtime"]["latency_ms"] for record in document["records"]
                 if "runtime" in record]
    return {"images": len(document["records"]),
            "measured_wall_seconds": round(measured, 3),
            "reported_wall_seconds": document["runtime"]["wall_seconds"],
            "total_image_ms": round(sum(latencies), 3),
            "median_image_ms": round(statistics.median(latencies), 3) if latencies else None,
            "peak_rss_bytes": document["runtime"]["peak_rss_bytes"],
            "summary": document["summary"], "exit": batch_exit(document)}


def render_paths(directory):
    """The generated renders, from the manifest, never the masks or the montage."""
    directory = Path(directory)
    records = [json.loads(line) for line in
               (directory/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(directory/record["image"] for record in records)


def spawn_arm(images, checkpoint, threads, scratch):
    walls, peaks, codes = [], [], []
    for index, image in enumerate(images):
        result, wall = cli(image, checkpoint, scratch/f"spawn-{index}.json", threads)
        walls.append(wall)
        codes.append(result.returncode)
        document = scratch/f"spawn-{index}.json"
        if document.is_file():
            peaks.append(json.loads(document.read_text(encoding="utf-8"))["runtime"]["peak_rss_bytes"])
    return {"images": len(images),
            "total_wall_seconds": round(sum(walls), 3),
            "mean_wall_seconds": round(statistics.mean(walls), 3) if walls else None,
            "median_wall_seconds": round(statistics.median(walls), 3) if walls else None,
            "max_child_peak_rss_bytes": max(peaks) if peaks else None,
            "median_child_peak_rss_bytes": round(statistics.median(peaks), 1) if peaks else None,
            "exit_codes": sorted(set(codes))}


def build_cases(scratch, good_image):
    """One file per hostile row, plus two broken artifacts and a directory case."""
    cases = scratch/"cases"
    cases.mkdir(parents=True, exist_ok=True)
    (cases/"truncated.png").write_bytes(png_bytes()[:40])
    (cases/"zero-byte.png").write_bytes(b"")
    (cases/"text.png").write_text("not an image", encoding="utf-8")
    (cases/"oversized.png").write_bytes(oversized_png())
    Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(cases/"unlocatable.png")
    blocked = cases/"blocked.png"
    Image.new("RGB", (64, 80), (1, 1, 1)).save(blocked)
    missing = scratch/"artifact-missing"
    save_checkpoint(missing, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
    (missing/"weights.pt").unlink()
    wrong = scratch/"artifact-wrong"
    save_checkpoint(wrong, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
    (wrong/"weights.pt").write_bytes(b"not the weights")
    return {"truncated-png": cases/"truncated.png",
            "zero-byte": cases/"zero-byte.png",
            "text-with-png-extension": cases/"text.png",
            "oversized-dimensions": cases/"oversized.png",
            "unlocatable-board": cases/"unlocatable.png",
            "unreadable-path": blocked/"child.png",
            "directory-not-image": cases,
            "checkpoint-missing-part": missing,
            "checkpoint-wrong-part": wrong}


def matrix(scratch, checkpoint, good_image, threads):
    parser = ImageParser.from_checkpoint(checkpoint)
    rows = []
    for name, target in build_cases(scratch, good_image).items():
        if name == "directory-not-image":
            try:
                open_image(target)
                row = {"case": name, "api_exit": 0, "api_reason": None, "detail": None}
            except ReadError as error:
                row = {"case": name, "api_exit": REASON_EXITS[error.reason],
                       "api_reason": error.reason, "detail": error.detail}
            empty = scratch/"empty-directory"
            empty.mkdir(exist_ok=True)
            out = scratch/"matrix"/"empty-directory.json"
            result, _ = cli(empty, checkpoint, out, threads)
            row.update({"cli_exit": result.returncode,
                        "cli_traceback": "Traceback" in result.stderr,
                        "cli_document": out.is_file(),
                        "cli_note": "a directory is a batch root; an empty one is a refused batch"})
            rows.append(row)
            continue
        if name.startswith("checkpoint-"):
            document = batch_document([good_image], checkpoint=target, threads=threads)
            record = document["records"][0]
            out = scratch/"matrix"/f"{name}.json"
            result, _ = cli(good_image, target, out, threads)
            rows.append({"case": name, "api_exit": record["exit"], "api_reason": record["reason"],
                         "detail": document["checkpoint"]["reasons"][0],
                         "cli_exit": result.returncode,
                         "cli_traceback": "Traceback" in result.stderr,
                         "cli_document": out.is_file()})
            continue
        record = record_for(parser, target, threads=threads)
        out = scratch/"matrix"/f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        result, _ = cli(target, checkpoint, out, threads)
        rows.append({"case": name, "api_exit": record["exit"], "api_reason": record["reason"],
                     "detail": record["detail"], "cli_exit": result.returncode,
                     "cli_traceback": "Traceback" in result.stderr,
                     "cli_document": out.is_file()})
    mixed = scratch/"mixed"
    mixed.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 80), (10, 20, 30)).save(mixed/"good.png")
    for name in ("truncated.png", "zero-byte.png", "text.png", "oversized.png"):
        (mixed/name).write_bytes((scratch/"cases"/name).read_bytes())
    Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(mixed/"unlocatable.png")
    document = batch_document([mixed], checkpoint=checkpoint, threads=threads)
    out = scratch/"mixed.json"
    result, _ = cli(mixed, checkpoint, out, threads)
    return {"rows": rows,
            "mixed_batch": {"images": document["summary"]["images"],
                            "by_exit": document["summary"]["by_exit"],
                            "by_reason": document["summary"]["by_reason"],
                            "good_records": sum(1 for record in document["records"]
                                                if record["input"].endswith("good.png")
                                                and record["exit"] in (0, 3)),
                            "cli_exit": result.returncode,
                            "cli_traceback": "Traceback" in result.stderr,
                            "document": out.is_file()}}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="measure-read-batch")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=5, help="5 groups of 5 renders = 25 images")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    scratch = Path(tempfile.mkdtemp(prefix="read-batch-"))
    images = scratch/"images"
    summary = generate(images, count=args.groups, seed=args.seed, profile="diverse")
    renders = render_paths(images)
    batch = batch_arm(renders, args.checkpoint, args.threads)
    spawns = spawn_arm(renders, args.checkpoint, args.threads, scratch)
    good = renders[0]
    matrix_report = matrix(scratch, args.checkpoint, good, args.threads)
    report = {"status": "measured", "tool": "tetris-state-vision", "threads": args.threads,
              "device": "cpu",
              "checkpoint": {"path": str(args.checkpoint),
                             "model_id": ImageParser.from_checkpoint(args.checkpoint).record["weights_sha256"]},
              "images": {"directory": str(images), "generator_seed": args.seed,
                         "groups": args.groups, "generated": summary["images"],
                         "renders": len(renders)},
              "batch": batch, "per_image_processes": spawns,
              "speedup": {"wall_ratio": (round(spawns["total_wall_seconds"]/batch["measured_wall_seconds"], 3)
                                         if batch["measured_wall_seconds"] else None),
                          "per_image_batch_ms": (round(1000*batch["measured_wall_seconds"]/batch["images"], 3)
                                                 if batch["images"] else None),
                          "per_image_spawn_ms": (round(1000*spawns["total_wall_seconds"]/spawns["images"], 3)
                                                 if spawns["images"] else None)},
              "malformed_matrix": matrix_report,
              "peak_rss_bytes": peak_rss_bytes()}
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
