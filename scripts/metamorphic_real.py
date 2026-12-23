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
import gzip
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
from PIL import Image, ImageDraw, ImageFont

import audit_ghost_labels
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


def _desk(image, name, wide=(1.25, 1.9), tall=(1.15, 1.5)):
    """A random source and a desktop size fixed by the picture and the desktop's name."""
    seed = hashlib.sha256(name.encode() + image.resize((8, 8)).tobytes()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    return rng, round(image.width * rng.uniform(*wide)), round(image.height * rng.uniform(*tall))


def _place(canvas, image, rng):
    canvas.paste(image, (int(rng.uniform(0.04, 0.96) * (canvas.width - image.width)),
                         int(rng.uniform(0.05, 0.90) * (canvas.height - image.height))))
    return canvas


def _desk_gradient(image):
    rng, width, height = _desk(image, "gradient")
    first, second, third = rng.integers(20, 236, (3, 3)).astype(float)
    yy, xx = np.mgrid[0:height, 0:width]
    across, down = (xx / width)[..., None], (yy / height)[..., None]
    canvas = first * (1 - across) + second * across + (third - first) * down * 0.6
    return _place(Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)), image, rng)


def _desk_landscape(image):
    """Cloud-like colour noise at six sizes, sky above and ground below: a photograph's look."""
    rng, width, height = _desk(image, "landscape")
    canvas = np.zeros((height, width, 3))
    for size in (4, 8, 16, 32, 64, 128):
        shape = (size, size * width // height + 1)
        noise = rng.normal(0, 0.6, (*shape, 3)) + rng.normal(0, 1, (*shape, 1))
        for channel in range(3):
            layer = Image.fromarray(noise[..., channel].astype(np.float32))
            canvas[..., channel] += (np.asarray(layer.resize((width, height), Image.BICUBIC))
                                     * 38 / np.sqrt(size / 4))
    down = np.linspace(0, 1, height)[:, None, None]
    canvas += np.array([150, 170, 200]) * (1 - down) + np.array([60, 80, 45]) * down
    return _place(Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)), image, rng)


def _desk_windows(image):
    """Other windows with lines of text behind the game's window."""
    rng, width, height = _desk(image, "windows")
    canvas = Image.new("RGB", (width, height), tuple(int(v) for v in rng.integers(20, 200, 3)))
    draw = ImageDraw.Draw(canvas)
    for _ in range(5):
        x, y = int(rng.uniform(-0.1, 0.7) * width), int(rng.uniform(-0.1, 0.7) * height)
        wide, tall = int(rng.uniform(0.3, 0.7) * width), int(rng.uniform(0.3, 0.7) * height)
        light = rng.random() < 0.6
        draw.rectangle((x, y, x + wide, y + tall), outline=(120, 120, 125),
                       fill=(248, 248, 250) if light else (30, 31, 36))
        draw.rectangle((x, y, x + wide, y + 28), fill=(220, 222, 228) if light else (50, 52, 60))
        for line in range(y + 44, y + tall - 12, 18):
            end = x + 16 + int(rng.uniform(0.2, 0.9) * (wide - 32))
            draw.rectangle((x + 16, line, end, line + 7),
                           fill=(90, 92, 98) if light else (170, 172, 178))
    return _place(canvas, image, rng)


def _desk_soft(image):
    """The landscape desktop resized as a whole, so the window's own edges are blurred."""
    canvas = _desk_landscape(image)
    return canvas.resize((round(canvas.width * 0.83), round(canvas.height * 0.83)), Image.LANCZOS)


def _desk_stripes(image):
    """Slanted colour bands with thin lines.  Never looked at during development (EXP-246)."""
    rng, width, height = _desk(image, "stripes")
    colours = rng.integers(20, 236, (5, 3))
    yy, xx = np.mgrid[0:height, 0:width]
    slant = xx * rng.uniform(0.4, 1.2) + yy * rng.uniform(-1.0, 1.0)
    canvas = colours[(slant // rng.uniform(30, 90)).astype(int) % 5].astype(np.uint8)
    canvas[(slant % rng.uniform(17, 41)) < 2] = colours[0] // 2
    return _place(Image.fromarray(canvas), image, rng)


def _desk_mosaic(image):
    """A wall of unlike flat tiles.  Written for EXP-247 after its rules were fixed; never viewed."""
    rng, width, height = _desk(image, "mosaic")
    canvas = Image.new("RGB", (width, height), tuple(int(v) for v in rng.integers(0, 256, 3)))
    draw = ImageDraw.Draw(canvas)
    step = int(rng.uniform(24, 80))
    for top in range(0, height, step):
        for left in range(-int(rng.uniform(0, step)), width, step):
            draw.rectangle((left, top, left + step - 3, top + step - 3),
                           fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
    return _place(canvas, image, rng)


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
# The game's window on six unlike desktops, seeded by the picture (EXP-246, EXP-247).  Reported apart from
# the registered changes, so older counts keep their population.
DESKTOPS = {"desk-gradient": _desk_gradient, "desk-landscape": _desk_landscape,
            "desk-windows": _desk_windows, "desk-soft": _desk_soft, "desk-stripes": _desk_stripes,
            "desk-mosaic": _desk_mosaic}
_PARSER = None
# Where the board lies in each unchanged screenshot, from the committed EXP-247 reads.
BOARD_PLACES = ROOT / "docs" / "evidence" / "exp247" / "snapshot.json.gz"


def _cover_rng(image, name):
    seed = hashlib.sha256(name.encode() + image.resize((8, 8)).tobytes()).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, "little"))


def _write_over(image, place, rng, text, size, ink, outline, tilt):
    """Write `text`, `size` cells tall, over a random place in the lower half of the board."""
    (left, floor), wide, tall = place["origin"], place["u"][0], abs(place["v"][1])
    font = ImageFont.load_default(max(8.0, size * tall / 0.72))
    edge = max(1, round(0.07 * tall))
    x0, y0, x1, y1 = font.getbbox(text, stroke_width=edge)
    sign = Image.new("RGBA", (int(x1 - x0) + 4, int(y1 - y0) + 4), (0, 0, 0, 0))
    ImageDraw.Draw(sign).text((2 - x0, 2 - y0), text, font=font, fill=ink, stroke_width=edge,
                              stroke_fill=outline)
    sign = sign.rotate(tilt, expand=True, resample=Image.BICUBIC)
    result = image.copy()
    result.paste(sign, (round(left + rng.uniform(0, max(0.0, 10 * wide - sign.width))),
                        round(floor - rng.uniform(0, 7) * tall - sign.height)), sign)
    return result


def _number(name, ink, outline):
    """An attack or combo counter: a one or two digit number floating over the stack."""
    def apply(image, place):
        rng = _cover_rng(image, name)
        return _write_over(image, place, rng, str(int(rng.integers(1, 30))), rng.uniform(1.2, 2.6),
                           ink, outline, rng.uniform(-14, 14))
    return apply


def _cover_word(image, place):
    """A coloured word with a dark outline over the stack (developed on in EXP-249)."""
    rng = _cover_rng(image, "word")
    ink = tuple(int(v) for v in rng.integers(90, 256, 3))
    return _write_over(image, place, rng, ("TETRIS", "DOUBLE", "NICE", "T-SPIN")[int(rng.integers(4))],
                       rng.uniform(0.8, 1.3), ink, "black", rng.uniform(-6, 6))


def _cover_word_plain(image, place):
    """A coloured word without an outline.  Written for EXP-249 after its rule was fixed."""
    rng = _cover_rng(image, "word-plain")
    ink = tuple(int(v) for v in rng.integers(90, 256, 3))
    return _write_over(image, place, rng, ("COMBO", "TRIPLE", "GREAT", "QUAD")[int(rng.integers(4))],
                       rng.uniform(0.8, 1.3), ink, ink, rng.uniform(-6, 6))


def _cover_sparks(image, place):
    """Small bright particles over the board, as after a line clear."""
    rng = _cover_rng(image, "sparks")
    (left, floor), wide, tall = place["origin"], place["u"][0], abs(place["v"][1])
    result = image.copy()
    draw = ImageDraw.Draw(result)
    tint = tuple(int(v) for v in rng.integers(150, 256, 3))
    for _ in range(40):
        x, y = left + rng.uniform(0, 10) * wide, floor - rng.uniform(0, 12) * tall
        size = rng.uniform(0.03, 0.11) * tall
        draw.ellipse((x - size, y - size, x + size, y + size), fill=tint)
    return result


# Things drawn over the board of the unchanged screenshot.  The state under them stays the same, and
# strokes and particles leave part of each cell in sight.  Reported apart from the registered changes.
COVERS = {"number-dark": _number("number-dark", "black", "white"),
          "number-light": _number("number-light", "white", "black"),
          "sparks": _cover_sparks, "word": _cover_word, "word-plain": _cover_word_plain}


def board_places():
    """The lattice of every unchanged screenshot that EXP-247 read exactly, by fixture and id."""
    with gzip.open(BOARD_PLACES, "rt", encoding="utf-8") as stream:
        records = json.load(stream)["records"]
    return {row["key"].rsplit("/", 1)[0]: row["read"]["lattice"] for row in records
            if row["transform"] == "identity" and row["exact"]}


def split_of(sample_id):
    return "dev" if hashlib.sha256(sample_id.encode()).digest()[0] % 2 == 0 else "held"


def load_frames(fixtures, as_labelled=False):
    """Frames of the named fixtures.  Known label faults are corrected unless `as_labelled`."""
    corrections = {} if as_labelled else audit_ghost_labels.load_corrections()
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
            frame = audit_ghost_labels.corrected(fixture, frame, corrections)
            frame = {key: value for key, value in frame.items() if key != "board_rect"}
            frames.append({"fixture": fixture, "path": str(path), "sha256": digest,
                           # A fixture split by game says so itself; its frames follow their game.
                           "split": {"development": "dev", "held": "held"}.get(
                               frame.get("split"), split_of(frame["sample_id"])), "frame": frame})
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
