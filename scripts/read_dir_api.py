"""One fresh process reading a directory through the tool's own batch entry."""
import argparse
import json
from pathlib import Path

from tetris_vision.tool import batch_document


def main(argv=None):
    parser = argparse.ArgumentParser(prog="read-dir-api")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    document = batch_document([args.directory], checkpoint=args.checkpoint, threads=args.threads)
    args.report.write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
