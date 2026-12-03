"""Does the declared thread count change what a read costs?

One checkpoint, one set of renders, and the same read repeated under the three
declared thread counts, interleaved so no arm owns a warm-up or a thermal drift.
Every arm reads the same pixels in the same order; only `--threads` changes.

The number this reports is a latency, not an accuracy claim: a decision on what the
release tool's default thread count should be documented as, on this host.

Run it through the bounded launcher:

    python scripts/run_bounded.py --memory-mib 2048 --wall-seconds 900 --work-items 40 \
        --threads 1 --unpriced "<written reason>" --receipt runs/<new-name>.json -- \
        .venv/Scripts/python.exe -X utf8 scripts/measure_read_threads.py \
        --checkpoint <artifact> --input <render directory> --rounds 2 --out runs/<new-report>.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from tetris_vision.runtime import ImageParser
from tetris_vision.tool import open_image, peak_rss_bytes, read_image

ARMS = (1, 2, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="a generated directory; its manifest names the renders")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from tetris_vision.tool import collect_inputs
    inputs, excluded, rejected = collect_inputs([args.input])
    if not inputs:
        raise SystemExit("no renders to read")
    images = [open_image(path) for path in inputs]
    started = time.perf_counter()
    image_parser = ImageParser.from_checkpoint(args.checkpoint)
    load_seconds = time.perf_counter()-started

    rows = []
    for round_index in range(args.rounds):
        order = ARMS[round_index % len(ARMS):]+ARMS[:round_index % len(ARMS)]
        for threads in order:
            latencies = []
            for image in images:
                document = read_image(image_parser, image, threads=threads)
                if document["decision"] not in ("needs_review", "unsupported"):
                    raise SystemExit(f"unexpected decision {document['decision']}")
                latencies.append(document["runtime"]["latency_ms"])
            rows.append({"round": round_index+1, "threads": threads,
                         "count": len(latencies),
                         "median_ms": round(statistics.median(latencies), 3),
                         "min_ms": round(min(latencies), 3),
                         "max_ms": round(max(latencies), 3),
                         "latencies_ms": [round(value, 3) for value in latencies]})

    medians = {arm: [row["median_ms"] for row in rows if row["threads"] == arm] for arm in ARMS}
    summary = {f"{arm}": {"median_ms": round(statistics.median(medians[arm]), 3),
                          "rounds": medians[arm]} for arm in ARMS}
    for arm in ARMS[1:]:
        summary[f"{arm}"]["speedup_vs_1"] = round(summary["1"]["median_ms"]/summary[f"{arm}"]["median_ms"], 3)

    report = {"checkpoint": args.checkpoint.as_posix(),
              "model_id": image_parser.record["weights_sha256"],
              "inputs": {"root": args.input.as_posix(), "images": len(inputs),
                         "excluded": len(excluded), "rejected": len(rejected)},
              "device": "cpu", "declared_threads": list(ARMS), "rounds": args.rounds,
              "load_seconds": round(load_seconds, 3),
              "wall_seconds": round(time.perf_counter()-started, 3),
              "peak_rss_bytes": peak_rss_bytes(),
              "rows": rows, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"wall_seconds": report["wall_seconds"],
                      "peak_rss_bytes": report["peak_rss_bytes"],
                      "summary": summary}))


if __name__ == "__main__":
    main()
