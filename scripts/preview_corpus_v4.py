"""Corpus v4 contact sheets: look at the client screenshots before trusting a number.

Review instrument only. It renders real v4 captures through the committed sampler, writes native
frames and board crops, and tiles them into one page per client plus one page per split. It
computes no accuracy and enters no inference path.

Usage (inside run_bounded.py):
    python scripts/preview_corpus_v4.py --output runs/corpus-preview-v4-r1 --per-client 2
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
from tetris_vision.clients_v4 import split_clients_v4, sample_client_v4  # noqa: E402
from tetris_vision.holdout import local_group, split_groups  # noqa: E402
from tetris_vision.render_compare import board_corners  # noqa: E402
from m2_stream_v4 import EFFECT_VARIANTS, sample_case_v4  # noqa: E402

P1_SEED = 20261119
GROUPS = 192
TILE_WIDTH = 380
TILE_HEIGHT = 320
COLUMNS = 3
HEADER = 58
INK = (235, 238, 242)
DIM = (165, 175, 190)
PAPER = (22, 25, 30)


def candidates(split, per_client):
    found = {}
    for group in split_groups(split):
        for view in (0, 1, 2):
            name = sample_client_v4(local_group(split, group), view, split).name
            entries = found.setdefault(name, [])
            if len(entries) < per_client:
                entries.append((group, view))
    return found


def _occupied(record):
    world = record.get("world") or {}
    return sum(1 for line in world.get("locked") or [] for value in line if value)


def _board_box(lattice, size):
    corners = board_corners(lattice)
    xs = [float(point[0]) for point in corners]
    ys = [float(point[1]) for point in corners]
    pad = 10
    return (max(0, math.floor(min(xs)) - pad), max(0, math.floor(min(ys)) - pad),
            min(size[0], math.ceil(max(xs)) + pad), min(size[1], math.ceil(max(ys)) + pad))


def _page(title, subtitle, tiles, path):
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
                                    (TILE_WIDTH - 14, TILE_HEIGHT - 66),
                                    Image.Resampling.LANCZOS)
        sheet.paste(view, (left + (TILE_WIDTH - view.width) // 2, top + 4))
        draw.text((left + 8, top + TILE_HEIGHT - 58), tile["caption"], fill=INK)
        draw.text((left + 8, top + TILE_HEIGHT - 42), tile["detail"], fill=DIM)
        draw.text((left + 8, top + TILE_HEIGHT - 26), tile["facts"], fill=DIM)
    sheet.save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-client", type=int, default=2)
    parser.add_argument("--split", action="append", default=None,
                        choices=("training", "development", "audit"))
    args = parser.parse_args()
    require_bounded_job()
    if args.per_client < 1:
        raise SystemExit("--per-client must be >= 1")
    splits = args.split or ["training", "development", "audit"]
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    image_root = args.output / "images"
    crop_root = args.output / "boards"
    image_root.mkdir()
    crop_root.mkdir()

    pages, rows = [], []
    for split in splits:
        pool = split_clients_v4(split)
        draws = candidates(split, args.per_client)
        overview_tiles = []
        for client in pool:
            chosen = draws.get(client.name, [])
            if not chosen:
                continue
            tiles = []
            for group, view in chosen:
                case = sample_case_v4(group, view, split, P1_SEED)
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
                decision = record.get("decision")
                tiles.append({
                    "path": frame_path,
                    "caption": f"{client.name} | {appearance.get('ui')} | group {group} v{view}",
                    "detail": (f"{record.get('archetype')} | piece {appearance.get('piece')} | "
                               f"ghost {appearance.get('ghost')} | {appearance.get('font')}"),
                    "facts": (f"cell {appearance.get('effective_cell', 0):.1f}px | "
                              f"canvas {appearance.get('canvas')} | {decision} | "
                              f"occ? {appearance.get('occupancy_unknown')} | "
                              f"type? {appearance.get('type_unknown_alias', 0) + appearance.get('type_unknown_cover', 0)} | "
                              f"occupied {_occupied(record)}"),
                })
                rows.append({
                    "split": split, "sample_id": sample_id, "client": client.name,
                    "ui": appearance.get("ui"), "piece": appearance.get("piece"),
                    "ghost": appearance.get("ghost"), "group_index": group, "view": view,
                    "archetype": record.get("archetype"),
                    "cell_px": round(appearance.get("effective_cell", 0), 3),
                    "capture": appearance.get("capture"),
                    "canvas": appearance.get("canvas"), "decision": decision,
                    "type_unknown_alias": appearance.get("type_unknown_alias"),
                    "type_unknown_cover": appearance.get("type_unknown_cover"),
                    "occupancy_unknown": appearance.get("occupancy_unknown"),
                    "cells_occluded": appearance.get("cells_occluded"),
                    "queue_length": record.get("queue_length"),
                    "occupied_cells": _occupied(record),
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
        _page(f"corpus v4 {split} split: one view per client",
              f"{len(overview_tiles)} clients | structural client screenshots, seed {P1_SEED}",
              overview_tiles, overview)
        pages.append(overview.name)

    # One review page for the sparse effect variants.  These are existing cases with a
    # declared parameter override, not additional corpus cases; the page makes the missing
    # filter/crop evidence visible to a reviewer without digging through the client sheets.
    variant_tiles = []
    variant_rows = []
    for variant_split, group, view, client_name, overrides in EFFECT_VARIANTS:
        case = sample_case_v4(group, view, variant_split, P1_SEED)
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
        variant_tiles.append({
            "path": frame_path,
            "caption": f"{client_name} | group {group} v{view} | {variant_split}",
            "detail": (f"override {overrides} | effects {appearance.get('effects')} | "
                       f"crop {appearance.get('crop')} | resample {appearance.get('resample')}"),
            "facts": (f"canvas {appearance.get('canvas')} | {record.get('decision')} | "
                      f"cell {appearance.get('effective_cell', 0):.1f}px | "
                      f"occupied {_occupied(record)}"),
        })
        variant_rows.append({
            "split": variant_split, "group_index": group, "view": view,
            "client": client_name, "overrides": overrides,
            "sample_id": sample_id, "effects": appearance.get("effects"),
            "crop": appearance.get("crop"), "resample": appearance.get("resample"),
        })
    variant_page = args.output / "effect-variants.png"
    _page("corpus v4: declared effect variants",
          f"{len(variant_tiles)} existing cases with a sparse parameter override",
          variant_tiles, variant_page)
    pages.append(variant_page.name)

    index = {"format": "corpus-preview-v4/1", "status": "review-only",
             "seed": P1_SEED, "splits": splits, "cases": len(rows), "pages": pages,
             "variant_rows": variant_rows,
             "scope": ("Human plausibility review of generated v4 captures. No accuracy metric, "
                       "no training admission, no inference path."),
             "elapsed_seconds": round(time.monotonic() - started, 3),
             "rows": rows}
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    lines = ["# Corpus v4 preview (review only)", "",
             f"Seed `{P1_SEED}`, {len(rows)} cases, {len(pages)} pages.", ""]
    for split in splits:
        lines += [f"## {split}", "", "| page | client | cases |", "|---|---|---|"]
        for name in pages:
            if name.startswith(f"{split}-"):
                lines.append(f"| `{name}` | {name[len(split) + 1:-4]} | |")
        lines.append("")
    lines += ["## cases", "",
              "| sample_id | client | ui | piece | ghost | cell | decision | occ? | type? | occupied |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| `{row['sample_id']}` | {row['client']} | {row['ui']} | {row['piece']} | "
                     f"{row['ghost']} | {row['cell_px']} | {row['decision']} | "
                     f"{row['occupancy_unknown']} | {row['type_unknown_alias'] + row['type_unknown_cover']} | "
                     f"{row['occupied_cells']} |")
    lines += ["", "## effect variants", "",
              "| sample_id | client | overrides | effects | crop | resample |",
              "|---|---|---|---|---|---|"]
    for row in variant_rows:
        lines.append(f"| `{row['sample_id']}` | {row['client']} | {row['overrides']} | "
                     f"{row['effects']} | {row['crop']} | {row['resample']} |")
    (args.output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(rows), "pages": pages,
                      "elapsed_seconds": index["elapsed_seconds"],
                      "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
