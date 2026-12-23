"""Generalization instrument: does a clean read survive a label-preserving change of the image?

Each frozen real screenshot already carries an agent-read expected state.  Resizing it, placing it
as a window on a larger desktop, trimming its outer margin, re-encoding it, changing its tone or
permuting its colour channels changes the pixels and leaves that state unchanged.  A parser that
reads the source but not the variant depends on something the state does not contain.

Frames are split once, by the SHA-256 of the sample id, into `dev` and `held`.  Rules may be
developed by looking at `dev`; `held` is only ever scored.  No label is created or changed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from PIL import Image

import real_screenshot_scorecard as scorecard

FIXTURES = ("corpus", "independent", "independent-r2", "independent-r3", "event-r2")
CHECKPOINT = ROOT / "src" / "tetris_vision" / "example-checkpoint"


def _scale(factor):
    return lambda image: image.resize((max(1, round(image.width * factor)),
                                       max(1, round(image.height * factor))), Image.LANCZOS)


def _window(color, x_share, y_share, grow=(1.7, 1.45)):
    """Paste the screenshot as a window on a larger flat desktop."""
    def apply(image):
        width, height = round(image.width * grow[0]), round(image.height * grow[1])
        canvas = Image.new("RGB", (width, height), color)
        canvas.paste(image, (round((width - image.width) * x_share),
                             round((height - image.height) * y_share)))
        return canvas
    return apply


def _wallpaper(image):
    """Paste the screenshot on a textured desktop with icons: no flat margin to strip."""
    width, height = round(image.width * 1.6), round(image.height * 1.35)
    yy, xx = np.mgrid[0:height, 0:width]
    waves = np.sin(xx / 97.0 + yy / 61.0) + np.sin(xx / 41.0 - yy / 133.0)
    canvas = np.stack([70 + 28 * waves, 96 + 24 * waves, 140 + 34 * waves], axis=2)
    noise = np.random.default_rng(0).normal(0, 5, canvas.shape)
    canvas = Image.fromarray(np.clip(canvas + noise, 0, 255).astype(np.uint8))
    for index in range(7):
        top = round(height * (0.03 + 0.12 * index))
        canvas.paste((225, 190 - 20 * index, 60 + 25 * index), (12, top, 52, top + 40))
    canvas.paste((24, 26, 30), (0, height - 44, width, height))
    canvas.paste(image, (round((width - image.width) * 0.7),
                         round((height - 44 - image.height) * 0.5)))
    return canvas


def _trim(share):
    def apply(image):
        dx, dy = round(image.width * share), round(image.height * share)
        return image.crop((dx, dy, image.width - dx, image.height - dy))
    return apply


def _jpeg(quality):
    def apply(image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return apply


def _gamma(value):
    table = [round(255 * (i / 255) ** value) for i in range(256)] * 3
    return lambda image: image.point(table)


def _channels(order):
    return lambda image: Image.fromarray(np.asarray(image)[..., order].copy())


TRANSFORMS = {
    "identity": lambda image: image,
    "scale-0.40": _scale(0.40),
    "scale-0.60": _scale(0.60),
    "scale-0.80": _scale(0.80),
    "scale-1.30": _scale(1.30),
    "window-dark-left": _window((32, 32, 36), 0.10, 0.35),
    "window-light-right": _window((236, 238, 242), 0.92, 0.60),
    "trim-1pct": _trim(0.01),
    "jpeg-85": _jpeg(85),
    "gamma-0.80": _gamma(0.80),
    "gamma-1.25": _gamma(1.25),
    "channels-gbr": _channels([1, 2, 0]),
}
# Added after registration as diagnostics; never part of the deciding `all-variants` count.
DIAGNOSTICS = {"window-wallpaper": _wallpaper}
TRANSFORMS.update(DIAGNOSTICS)
_PARSER = None


def split_of(sample_id):
    return "dev" if hashlib.sha256(sample_id.encode()).digest()[0] % 2 == 0 else "held"


def load_frames(fixtures):
    frames, seen = [], set()
    for fixture in fixtures:
        document = json.loads((ROOT / "data" / "real-clean-benchmark"
                               / f"{fixture}-expected.json").read_text(encoding="utf-8"))
        root = Path(document["image_root"])
        root = root if root.is_absolute() else ROOT / root
        for frame in document["frames"]:
            path = root / frame["image"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            # The board rectangle is in source pixels; variants score state fields only.
            frame = {key: value for key, value in frame.items() if key != "board_rect"}
            frames.append({"fixture": fixture, "path": str(path), "sha256": digest,
                           "split": split_of(frame["sample_id"]), "frame": frame})
    return frames


def _start():
    global _PARSER
    import torch
    torch.set_num_threads(1)
    from tetris_vision.runtime import ImageParser
    _PARSER = ImageParser.from_checkpoint(CHECKPOINT)


def run_case(case):
    from tetris_vision.tool import read_image
    entry, name = case
    image = TRANSFORMS[name](Image.open(entry["path"]).convert("RGB"))
    started = time.perf_counter()
    record = {"sample_id": entry["frame"]["sample_id"], "fixture": entry["fixture"],
              "split": entry["split"], "client_family": entry["frame"]["client_family"],
              "transform": name, "size": list(image.size)}
    try:
        document = read_image(_PARSER, image)
    except Exception as error:  # recorded, never hidden: a crash is a failed read
        return {**record, "exact": False, "error": f"{type(error).__name__}: {error}",
                "seconds": time.perf_counter() - started}
    scored = scorecard.score_frame(entry["frame"], document)
    board = scored["board"]
    return {**record, "seconds": time.perf_counter() - started, "exact": scored["exact"],
            "board_exact": board["exact"], "fp": board["fp"], "fn": board["fn"],
            "queue_exact": scored["queue"]["exact"], "hold_exact": scored["hold"]["exact"],
            "active_exact": scored["active"]["exact"], "ghost_exact": scored["ghost"]["exact"],
            "producer": document["state"].get("producer"),
            "in_envelope": (scored["confidence"] or {}).get("in_envelope"),
            "queue": scored["queue"]["predicted"], "queue_expected": scored["queue"]["expected"],
            "hold": scored["hold"]["predicted"], "hold_expected": scored["hold"]["expected"]}


FIELDS = ("exact", "board_exact", "queue_exact", "hold_exact", "active_exact", "ghost_exact")


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[(record["split"], record["transform"])].append(record)
        if record["transform"] != "identity" and record["transform"] not in DIAGNOSTICS:
            groups[(record["split"], "all-variants")].append(record)
    summary = {}
    for (split, name), items in sorted(groups.items()):
        row = {"cases": len(items), "errors": sum("error" in item for item in items)}
        row.update({field: sum(bool(item.get(field)) for item in items) for field in FIELDS})
        row["admitted"] = sum(bool(item.get("in_envelope")) for item in items)
        row["admitted_inexact"] = sum(bool(item.get("in_envelope")) and not item["exact"]
                                      for item in items)
        summary.setdefault(split, {})[name] = row
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fixtures", default=",".join(FIXTURES))
    parser.add_argument("--transforms", default=",".join(TRANSFORMS))
    parser.add_argument("--split", choices=("dev", "held", "both"), default="both")
    parser.add_argument("--limit", type=int, default=0, help="first N frames of each split")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    names = args.transforms.split(",")
    unknown = [name for name in names if name not in TRANSFORMS]
    if unknown:
        parser.error(f"unknown transforms: {unknown}")
    frames = load_frames(args.fixtures.split(","))
    chosen = []
    for split in ("dev", "held"):
        if args.split in (split, "both"):
            part = sorted((f for f in frames if f["split"] == split), key=lambda f: f["sha256"])
            chosen += part[:args.limit] if args.limit else part
    cases = [(entry, name) for entry in chosen for name in names]
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_start) as pool:
        records = list(pool.map(run_case, cases, chunksize=4))
    summary = summarize(records)
    clean = ROOT / "src" / "tetris_vision" / "clean.py"
    report = {"format": "metamorphic-real-1", "git": scorecard.git_state(),
              "clean_py_sha256": hashlib.sha256(clean.read_bytes()).hexdigest(),
              "frames": len(chosen), "cases": len(cases), "workers": args.workers,
              "seconds": time.perf_counter() - started, "summary": summary, "records": records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for split, rows in summary.items():
        for name, row in rows.items():
            print(split, name, " ".join(f"{key}={value}" for key, value in row.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
