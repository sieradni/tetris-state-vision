"""EXP-169 pilot: does a slot icon's own *shape* carry its piece where the palette's grey levels do not?

EXP-165 read the queue slots from pooled grey levels: `fourtris` `1.000000`, `blueprint` `0.609375`, `fourwide`
`0.000000`. EXP-164 and EXP-136 measured the cause twice - on `fourwide` the palette separates the pieces by `0.64`
grey levels - so a descriptor of absolute levels carries almost nothing there.

The record names the object behind that: a **silhouette-declared icon truth**. The renderer draws each preview with
`_mini_icon`, which takes `rotated_shape(piece, 0)` at rotation `0` and paints each cell into an `icon`-pixel mino
inside a slot whose crop is `4*icon` by `2*icon`. So the icon is upright at a known cell size and its silhouette is a
`4`-by-`2` occupancy grid - seven patterns, no orientation unknown. That is an instrument, and this pilot asks only
whether the frame actually shows it.

For every declared slot the pilot crops the renderer's own box, removes the crop's own background by dividing by its
dark-to-bright band, and reads the piece as the nearest of the seven declared `4`-by-`2` patterns. Three boards a
client, fresh seeds, no card. It is not a result and it quotes no block figure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from tetris_vision.shapes import rotated_shape  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp165_queue_panel import slot_boxes  # noqa: E402

BOARDS = 3
SEED = 980000
STRIDE = 1000
CLASSES = tuple(sorted(PIECES))
GRID = (4, 2)              # the crop is `4*icon` by `2*icon`, so the icon's cells are a 4-by-2 grid
INK_SHARE = 0.35           # a cell is ink when this share of its pixels is away from the crop's own mid band


def patterns():
    """The seven declared silhouettes, translation-normalised to their own bounding box."""
    shapes = {}
    for piece in CLASSES:
        cells = [(column, row) for column, row in rotated_shape(piece, 0)]
        left = min(column for column, _ in cells)
        bottom = min(row for _, row in cells)
        top = max(row for _, row in cells)
        # The state's rows are bottom-first while the raster's are top-first, and `_mini_icon` draws
        # `max_r - row`, so the declared cells are flipped here and the pattern reads top-first.
        shapes[piece] = frozenset((column-left, top-row) for column, row in cells)
    return shapes


def mask_of(crop):
    """How far each pixel is from this crop's own background, as a share of the crop's own contrast."""
    array = np.asarray(crop, dtype=np.float64)/255.0
    border = np.concatenate([array[:2].ravel(), array[-2:].ravel(), array[:, :2].ravel(), array[:, -2:].ravel()])
    background = float(np.median(border))
    deviation = np.abs(array-background)
    return deviation/max(float(deviation.max()), 1e-6)


def silhouette(image, box):
    """The icon's own occupancy grid: the ink's box, cut into cells of the crop's declared mino size."""
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    weight = mask_of(crop)
    rows, columns = weight.shape
    ink = weight > INK_SHARE
    if not ink.any():
        return frozenset(), 0.0
    ys, xs = np.nonzero(ink)
    top, bottom, left, right = ys.min(), ys.max()+1, xs.min(), xs.max()+1
    cell_x, cell_y = columns/GRID[0], rows/GRID[1]        # the crop is `4*icon` by `2*icon`
    cells_w = max(1, int(round((right-left)/cell_x)))
    cells_h = max(1, int(round((bottom-top)/cell_y)))
    cells = []
    for row in range(cells_h):
        for column in range(cells_w):
            y0 = int(top+row*(bottom-top)/cells_h)
            y1 = int(top+(row+1)*(bottom-top)/cells_h)
            x0 = int(left+column*(right-left)/cells_w)
            x1 = int(left+(column+1)*(right-left)/cells_w)
            block = ink[y0:y1, x0:x1]
            if block.size and float(block.mean()) >= 0.5:
                cells.append((column, row))
    if not cells:
        return frozenset(), float(weight.max())
    left_min = min(column for column, _ in cells)
    top_min = min(row for _, row in cells)
    return frozenset((column-left_min, row-top_min) for column, row in cells), float(weight.max())


SAMPLE_OFFSETS = tuple(range(-12, 13, 2))


def cell_mean(weight, x0, y0, size):
    rows, columns = weight.shape
    x1, y1 = int(round(x0+size)), int(round(y0+size))
    x0, y0 = int(round(x0)), int(round(y0))
    block = weight[max(0, y0):min(rows, y1), max(0, x0):min(columns, x1)]
    return float(block.mean()) if block.size else 0.0


def read(image, box, shapes, offsets=SAMPLE_OFFSETS):
    """Template match over the crop's own `4`-by-`2` cell grid.

    The crop is `4*icon` by `2*icon` and `_mini_icon` centres a `width*icon` by `height*icon` icon in its slot, so a
    piece's cells are the grid's cells at the centred offset. Every piece is scored the same way - the ink its own
    cells carry minus the ink the remaining cells of the same grid carry - and the small pixel offset is searched
    because the box reaches the crop through the renderer's own integer rounding.
    """
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    weight = mask_of(crop)
    columns, rows = crop.size
    size = columns/GRID[0]
    best, best_score = None, None
    for dx in offsets:
        for dy in offsets:
            grid = {(column, row): cell_mean(weight, column*size+dx, row*size+dy, size)
                    for row in range(GRID[1]) for column in range(GRID[0])}
            for piece in CLASSES:
                cells = shapes[piece]
                width = max(column for column, _ in cells)+1
                height = max(row for _, row in cells)+1
                left, top = (GRID[0]-width)//2, (GRID[1]-height)//2
                inside = [value for (column, row), value in grid.items()
                          if (column-left, row-top) in cells and 0 <= column-left < width and 0 <= row-top < height]
                outside = [value for (column, row), value in grid.items() if grid and (column, row) not in
                           {(column2+left, row2+top) for column2, row2 in cells}]
                if not inside or not outside:
                    continue
                score = float(np.mean(inside))-float(np.mean(outside))
                if best_score is None or score > best_score+1e-12:
                    best, best_score = piece, score
    return best, (best_score if best_score is not None else 0.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp169-shape-pilot.json")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    shapes = patterns()
    rows = {}
    for client in REAL_MATCH_CLIENTS_V4:
        index = REAL_MATCH_CLIENTS_V4.index(client)
        hits, total, cells_ok, misses = 0, 0, 0, []
        for board in range(arguments.boards):
            seed = arguments.seed+index*STRIDE+board
            world = simulate(seed, ARCHETYPE_ORDER[(index+board) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            boxes = slot_boxes(drawn, client)
            if boxes is None:
                raise SystemExit(f"{client.name}: the declared panel box could not be read")
            for box, piece in zip(boxes, world.queue[:client.queue_count]):
                guess, score = read(drawn.image, box, shapes)
                total += 1
                hits += int(guess == piece)
                cells_ok += int(guess == piece)
                if guess != piece:
                    misses.append({"want": piece, "got": guess, "score": round(score, 3)})
        row = {"held_out": client.held_out, "queue_count": client.queue_count, "slots": total,
               "silhouette_accuracy": (hits/total if total else None),
               "exact_silhouettes": (cells_ok/total if total else None),
               "misses": misses[:6]}
        rows[client.name] = row
        print(client.name, json.dumps({key: (round(value, 4) if isinstance(value, float) else value)
                                       for key, value in row.items() if key != "misses"}), flush=True)

    held = {name: row for name, row in rows.items() if row["held_out"]}
    summary = {"experiment": "EXP-169-pilot", "seed": arguments.seed, "boards": arguments.boards,
               "grid": list(GRID), "ink_share": INK_SHARE, "clients": rows,
               "accuracy": float(np.mean([row["silhouette_accuracy"] for row in rows.values()])),
               "held_out_accuracy": float(np.mean([row["silhouette_accuracy"] for row in held.values()])),
               "weakest_client": min(rows, key=lambda name: rows[name]["silhouette_accuracy"]),
               "seconds": round(time.perf_counter()-started, 3)}
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(summary, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: summary[key] for key in ("accuracy", "held_out_accuracy", "weakest_client", "seconds")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
