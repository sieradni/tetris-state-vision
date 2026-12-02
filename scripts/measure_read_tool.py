"""Measure the one-image read tool: latency, peak memory and the declared thread count.

Every figure this prints is a measurement on the machine that ran it, with its
thread count beside it, so a document may quote it only with the receipt that
recorded this run. No budget is judged here: product latency and memory budgets
are not yet agreed.
"""
import argparse
import json
import statistics
from pathlib import Path

from tetris_vision import __version__
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import exit_code, open_image, read_image


def main(argv=None):
    parser = argparse.ArgumentParser(prog="measure-read-tool")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= 32:
        parser.error("repeats must be 1..32")
    image_parser = ImageParser.from_checkpoint(args.checkpoint)
    image = open_image(args.image)
    documents = [read_image(image_parser, image, threads=args.threads) for _ in range(args.repeats)]
    latencies = [document["runtime"]["latency_ms"] for document in documents]
    print(json.dumps({"status": "measured", "tool_version": __version__,
                      "model_id": documents[0]["model_id"],
                      "decision": documents[0]["decision"],
                      "device": documents[0]["runtime"]["device"],
                      "threads": documents[0]["runtime"]["threads"],
                      "image_size": documents[0]["runtime"]["image_size"],
                      "repeats": len(latencies), "latency_ms": latencies,
                      "median_ms": round(statistics.median(latencies), 3),
                      "peak_rss_bytes": documents[-1]["runtime"]["peak_rss_bytes"],
                      "exit_code": exit_code(documents[0])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
