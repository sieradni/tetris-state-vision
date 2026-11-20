"""Render native-resolution v4 frames for the human screenshot review.

This deliberately does not make a contact sheet: every frame is a full capture at the client's
declared size.  Five deterministic states are used for each client: a floating active piece in
mid-stack, an occupied hold, a full next queue, an active piece at its hard-drop ghost, and a
late-game dense stack.  The review worlds are review-only; the corpus sampler and its receipts
are untouched.

Usage:
    python scripts/review_v4_native.py --output runs/v4-native-review-r2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import ALL_CLIENTS_V4  # noqa: E402
from tetris_vision.play import Placement, simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.shapes import rotated_shape  # noqa: E402
from tetris_vision.visual_v4 import check_rendered_v4  # noqa: E402

STATES = ("active_mid", "hold_occupied", "queue_full", "ghost_hard_drop", "late_dense")
ARCHETYPES = ("flat", "dense", "tower", "well", "four_wide", "messy", "garbage", "cheese")


def _occupancy(world) -> int:
    return sum(1 for row in world.locked for piece in row if piece is not None)


def _mid_stack_world(world):
    """Build a deterministic review world with a floating piece above a retained lower stack.

    Searching every legal landing on a late-game board is both slow and biased toward the top:
    a tall stack has no low landing left.  Review frames are not corpus samples, so retain the
    lower stack, clear a legal shaft, and place the piece at row 10 with its ghost at the floor.
    """
    cells = rotated_shape(world.active.piece, 0)
    min_c = min(column for column, _ in cells)
    max_c = max(column for column, _ in cells)
    column = max(0, min(10 - (max_c - min_c + 1), 4 - (min_c + max_c + 1) // 2))
    active = Placement(world.active.piece, column, 10, 0)
    ghost = Placement(world.active.piece, column, 0, 0)
    locked = [list(row) for row in world.locked]
    for row in range(10, 20):
        locked[row] = [None] * 10
    for c, r in ghost.cells:
        if 0 <= r < 20 and 0 <= c < 10:
            locked[r][c] = None
    for c, r in active.cells:
        if 0 <= r < 20 and 0 <= c < 10:
            locked[r][c] = None
    return dataclasses.replace(world, locked=tuple(tuple(row) for row in locked),
                               active=active, ghost=ghost)


def _candidates(client, base_seed):
    for offset in range(2):
        for archetype in ARCHETYPES:
            yield simulate(base_seed + offset, archetype, queue_length=client.queue_count)


def select_worlds(client, client_index):
    base = 20261119 + client_index * 1009
    candidates = list(_candidates(client, base))
    worlds = {}
    occupied = [world for world in candidates if _occupancy(world) >= 8]
    worlds["active_mid"] = _mid_stack_world(max(occupied or candidates, key=_occupancy))
    held = [world for world in candidates if world.hold is not None]
    hold_world = max(held or candidates, key=_occupancy)
    if hold_world.hold is None:
        hold_world = dataclasses.replace(hold_world, hold=hold_world.queue[0])
    worlds["hold_occupied"] = _mid_stack_world(hold_world)
    worlds["queue_full"] = _mid_stack_world(max(candidates, key=_occupancy))
    # Same board and placement as active_mid; only the deterministic capture seed differs.
    worlds["ghost_hard_drop"] = worlds["active_mid"]
    dense = [world for world in candidates
             if world.archetype in ("dense", "messy", "garbage", "tower")]
    worlds["late_dense"] = max(dense or candidates, key=_occupancy)
    return worlds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    index = {"format": "corpus-v4-native-review/1", "cases": [], "clients": []}
    for client_index, client in enumerate(ALL_CLIENTS_V4):
        worlds = select_worlds(client, client_index)
        client_dir = args.output / client.name
        client_dir.mkdir()
        index["clients"].append(client.name)
        for state in STATES:
            world = worlds[state]
            seed = 90000 + client_index * 100 + STATES.index(state)
            rendered = render_case_v4(world, client, seed)
            path = client_dir / f"{state}.png"
            rendered.image.save(path)
            check = check_rendered_v4(rendered, client, world,
                                      sample_id=f"{client.name}:{state}")
            row = {
                "client": client.name, "state": state, "image": path.relative_to(args.output).as_posix(),
                "image_size": list(rendered.image.size), "seed": seed,
                "archetype": world.archetype, "occupied": _occupancy(world),
                "active": [world.active.column, world.active.row],
                "active_rows": sorted({row for _, row in world.active.cells}),
                "ghost": [world.ghost.column, world.ghost.row],
                "hold": world.hold, "queue": list(world.queue),
                "decision": rendered.state.decision,
                "checks": check,
            }
            index["cases"].append(row)
            print(json.dumps({"client": client.name, "state": state,
                              "image": row["image"], "passed": check["passed"],
                              "defects": check["defects"]}))
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
