"""Corpus v3 contact sheets: look at the generated pixels before trusting a number.

This is a **review instrument**. It renders real corpus-v3 captures through the committed
sampler, writes the native frames and board crops, and tiles them into one page per client plus
one page per split. It computes no accuracy, makes no claim and enters no inference path; its only
job is to let a human answer "is this the kind of data we actually want".

Usage (inside run_bounded.py):
    python scripts/preview_corpus.py --output runs/corpus-preview-r1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from PIL import Image, ImageDraw, ImageOps  # noqa: E402

from probe_model import require_bounded_job  # noqa: E402
from tetris_vision.clients import DEV_CLIENTS, TRAIN_CLIENTS, identifiability, sample_client  # noqa: E402
from tetris_vision.render_compare import board_corners  # noqa: E402
from m2_stream_v3 import sample_case_v3  # noqa: E402

P1_SEED = 20261026
CAPTURE_SIDE = 512
GROUPS = 96
TILE_WIDTH = 360
TILE_HEIGHT = 300
COLUMNS = 3
HEADER = 58
INK = (235, 238, 242)
DIM = (165, 175, 190)
PAPER = (22, 25, 30)


def candidates(split, per_client):
    """The first ``per_client`` (group, view) pairs that draw each client of ``split``."""
    found = {}
    for group in range(GROUPS):
        for view in (0, 1, 2):
            name = sample_client(group, view, split).name
            entries = found.setdefault(name, [])
            if len(entries) < per_client:
                entries.append((group, view))
    return found


def _occupied(record):
    world = record.get("world") or {}
    locked = world.get("locked") or []
    return sum(1 for line in locked for value in line if value)


def _board_box(lattice, size):
    corners = board_corners(lattice)
    xs = [float(point[0]) for point in corners]
    ys = [float(point[1]) for point in corners]
    pad = 10
    return (max(0, math.floor(min(xs)) - pad), max(0, math.floor(min(ys)) - pad),
            min(size[0], math.ceil(max(xs)) + pad), min(size[1], math.ceil(max(ys)) + pad))


def _page(title, subtitle, tiles, path):
    """One contact page: a header, and one captioned thumbnail per tile."""
    rows = (len(tiles) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * TILE_WIDTH, HEADER + rows * TILE_HEIGHT), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), title, fill=INK)
    draw.text((12, 26), subtitle, fill=DIM)
    for index, tile in enumerate(tiles):
        left = (index % COLUMNS) * TILE_WIDTH
        top = HEADER + (index // COLUMNS) * TILE_HEIGHT
        with Image.open(tile["path"]) as image:
            view = ImageOps.contain(image.convert("RGB"),
                                    (TILE_WIDTH - 14, TILE_HEIGHT - 58),
                                    Image.Resampling.LANCZOS)
        sheet.paste(view, (left + (TILE_WIDTH - view.width) // 2, top + 4))
        draw.text((left + 8, top + TILE_HEIGHT - 50), tile["caption"], fill=INK)
        draw.text((left + 8, top + TILE_HEIGHT - 36), tile["detail"], fill=DIM)
        draw.text((left + 8, top + TILE_HEIGHT - 22), tile["facts"], fill=DIM)
    sheet.save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-client", type=int, default=3)
    parser.add_argument("--split", action="append", default=None,
                        choices=("training", "development"))
    args = parser.parse_args()
    require_bounded_job()
    splits = args.split or ["training", "development"]
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    image_root = args.output / "images"
    crop_root = args.output / "boards"
    image_root.mkdir()
    crop_root.mkdir()

    pages, rows = [], []
    for split in splits:
        pool = TRAIN_CLIENTS if split == "training" else DEV_CLIENTS
        draws = candidates(split, args.per_client)
        overview_tiles = []
        for client in pool:
            chosen = draws.get(client.name, [])
            if not chosen:
                continue
            tiles = []
            for group, view in chosen:
                case = sample_case_v3(group, view, split, P1_SEED, max_side=CAPTURE_SIDE)
                record = case.record
                sample_id = record["sample_id"]
                frame_path = image_root / f"{sample_id}.png"
                case.frame.image.save(frame_path)
                lattice = case.frame.state.board.lattice if case.frame.state.board else None
                crop_path = None
                if lattice is not None:
                    crop_path = crop_root / f"{sample_id}.png"
                    case.frame.image.crop(_board_box(lattice, case.frame.image.size)).save(crop_path)
                appearance = record.get("appearance") or {}
                layout = record.get("layout") or {}
                known = identifiability(client)
                facts = (f"cell {appearance.get('cell')}px | {layout.get('canvas')} | "
                         f"ink names {len(known['known_types'])}/7 types")
                tiles.append({
                    "path": frame_path,
                    "caption": f"{client.name} | view {view} | group {group}",
                    "detail": (f"{record.get('archetype')} | skin {appearance.get('skin')} | "
                               f"bg {appearance.get('background')} | "
                               f"{'mono' if appearance.get('monochrome') else 'colour'}"),
                    "facts": f"{facts} | occupied {_occupied(record)} | queue {record.get('queue_length')}",
                })
                rows.append({
                    "split": split, "sample_id": sample_id, "client": client.name,
                    "group_index": group, "view": view, "archetype": record.get("archetype"),
                    "cell_px": appearance.get("cell"), "canvas": layout.get("canvas"),
                    "skin": appearance.get("skin"), "background": appearance.get("background"),
                    "monochrome": appearance.get("monochrome"),
                    "queue_length": record.get("queue_length"), "occupied_cells": _occupied(record),
                    "known_types": len(known["known_types"]),
                    "frame": str(frame_path.relative_to(args.output)).replace("\\", "/"),
                    "board": (str(crop_path.relative_to(args.output)).replace("\\", "/")
                              if crop_path is not None else None),
                })
            page = args.output / f"{split}-{client.name}.png"
            _page(f"{split}: {client.name}", f"{len(tiles)} views, native frames; board crops in boards/",
                  tiles, page)
            pages.append(page.name)
            overview_tiles.append(tiles[0])
        overview = args.output / f"{split}-overview.png"
        _page(f"corpus v3 {split} split: one view per client",
              f"{len(overview_tiles)} clients | generated by the committed sampler, seed {P1_SEED}",
              overview_tiles, overview)
        pages.append(overview.name)

    index = {"format": "corpus-preview/1", "status": "review-only",
             "seed": P1_SEED, "capture_side": CAPTURE_SIDE, "splits": splits,
             "cases": len(rows), "pages": pages,
             "scope": ("Human plausibility review of generated captures. No accuracy metric, no "
                       "labels, no training admission, no inference path."),
             "elapsed_seconds": round(time.monotonic() - started, 3),
             "rows": rows}
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    lines = ["# Corpus v3 preview (review only)", "",
             f"Seed `{P1_SEED}`, capture side `{CAPTURE_SIDE}`, {len(rows)} cases, "
             f"{len(pages)} pages.", ""]
    for split in splits:
        lines += [f"## {split}", "", "| page | client | cases |", "|---|---|---|"]
        for name in pages:
            if name.startswith(f"{split}-"):
                lines.append(f"| `{name}` | {name[len(split) + 1:-4]} | |")
        lines.append("")
    lines += ["## cases", "", "| sample_id | client | cell | canvas | skin | bg | occupied | queue | known |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| `{row['sample_id']}` | {row['client']} | {row['cell_px']} | {row['canvas']} | "
                     f"{row['skin']} | {row['background']} | {row['occupied_cells']} | "
                     f"{row['queue_length']} | {row['known_types']}/7 |")
    (args.output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(rows), "pages": pages,
                      "elapsed_seconds": index["elapsed_seconds"],
                      "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
