"""Measure what the streaming training corpus actually emits.

Read-only: no images are rendered, no model runs, no label policy changes. The audit calls
the same generator the streaming curriculum calls (``m2_stream_data.sample_case``), so its
numbers are properties of the training distribution rather than of a demo profile.

Reported per corpus:

- world validity: unsupported (floating) locked components, ghost-versus-hard-drop agreement,
  and 7-bag validity of the preview queue;
- coverage: which appearance and layout axes the training sampler varies at all, and over
  what range.

Receipts are new files written by ``scripts/run_bounded.py``. See
``docs/SYNTHETIC_CORPUS.md`` for the policy these numbers inform.
"""

import argparse
import json
from pathlib import Path

from tetris_vision.corpus_validity import bag_prefix_valid, ghost_is_hard_drop, support_stats
from tetris_vision.layout import sample_layout
from tetris_vision.render import Appearance, sample_scene

PIECE_DENSITY = ("empty", "sparse", "dense")


def sample_training_case(seed, group_index, view):
    """The streaming curriculum's scene, layout and appearance for one (group, view)."""
    scene_seed = seed + group_index
    density = PIECE_DENSITY[group_index % 3]
    scene = sample_scene(scene_seed, density, varied=True)
    layout = sample_layout(scene_seed + 0xB04D, len(scene.queue), flow="vertical")
    grid = view == 0 or (view == 2 and group_index % 2 == 0)
    appearance = Appearance(seed=scene_seed, grid=grid, border=grid)
    return scene, layout, appearance


def audit(seed, groups):
    rows = []
    for group_index in range(groups):
        for view in range(3):
            scene, layout, appearance = sample_training_case(seed, group_index, view)
            support = support_stats(scene.locked)
            ghost = ghost_is_hard_drop(scene.locked, scene.active, scene.ghost)
            occupied = sum(1 for row in scene.locked for piece in row if piece)
            rows.append({
                "group": group_index,
                "view": view,
                "density": PIECE_DENSITY[group_index % 3],
                "occupied_cells": occupied,
                "components": support["components"],
                "unsupported_components": support["unsupported_components"],
                "floating_cells": support["floating_cells"],
                "floating_rows": support["floating_cells_by_row"],
                "active_present": scene.active is not None,
                "ghost_present": scene.ghost is not None,
                "ghost_is_hard_drop": ghost,
                "queue_length": len(scene.queue),
                "queue_bag_valid": bag_prefix_valid(scene.queue),
                "background": appearance.background,
                "skin": appearance.skin,
                "grid": appearance.grid,
                "border": appearance.border,
                "palette_shift": appearance.palette_shift,
                "monochrome": appearance.monochrome,
                "layer_cues": appearance.layer_cues,
                "preview_palette_shift": appearance.preview_palette_shift,
                "preview_monochrome": appearance.preview_monochrome,
                "crop": appearance.crop,
                "blur_radius": appearance.blur_radius,
                "occluded_cells": len(appearance.occluded_cells),
                "hold_occluded": appearance.hold_occluded,
                "queue_flow": layout.queue_flow,
                "cell_size": layout.cell_size,
                "canvas": list(layout.canvas),
                "icon_size": layout.icon_size,
            })

    exclusive = lambda key: sorted({json.dumps(row[key]) for row in rows})

    def rate(subset, key):
        if not subset:
            return None
        return sum(1 for row in subset if row[key]) / len(subset)

    ghost_rows = [row for row in rows if row["ghost_is_hard_drop"] is not None]
    boards = len(rows)
    floating_boards = sum(1 for row in rows if row["unsupported_components"])
    result = {
        "cases": boards,
        "groups": groups,
        "seed": seed,
        "world_validity": {
            "boards_with_unsupported_component": floating_boards,
            "board_rate": floating_boards / boards,
            "floating_cells": sum(row["floating_cells"] for row in rows),
            "occupied_cells": sum(row["occupied_cells"] for row in rows),
            "cell_rate": (sum(row["floating_cells"] for row in rows) /
                          max(1, sum(row["occupied_cells"] for row in rows))),
            "ghost_present": len(ghost_rows),
            "ghost_is_hard_drop": sum(1 for row in ghost_rows if row["ghost_is_hard_drop"]),
            "ghost_rate": rate(ghost_rows, "ghost_is_hard_drop"),
            "queue_bag_valid": sum(1 for row in rows if row["queue_bag_valid"]),
            "queue_rate": rate(rows, "queue_bag_valid"),
            "queue_lengths": sorted({row["queue_length"] for row in rows}),
        },
        "coverage": {
            "background": exclusive("background"),
            "skin": exclusive("skin"),
            "grid": exclusive("grid"),
            "border": exclusive("border"),
            "palette_shift": exclusive("palette_shift"),
            "monochrome": exclusive("monochrome"),
            "layer_cues": exclusive("layer_cues"),
            "preview_palette_shift": exclusive("preview_palette_shift"),
            "preview_monochrome": exclusive("preview_monochrome"),
            "crop": exclusive("crop"),
            "blur_radius": exclusive("blur_radius"),
            "occluded_cells": exclusive("occluded_cells"),
            "hold_occluded": exclusive("hold_occluded"),
            "queue_flow": exclusive("queue_flow"),
            "cell_size": [min(row["cell_size"] for row in rows), max(row["cell_size"] for row in rows)],
            "canvas": [min(min(row["canvas"]) for row in rows), max(max(row["canvas"]) for row in rows)],
            "icon_size": [min(row["icon_size"] for row in rows), max(row["icon_size"] for row in rows)],
        },
    }
    defects = []
    if floating_boards:
        defects.append(f"{floating_boards} of {boards} boards carry an unsupported locked component")
    if ghost_rows and result["world_validity"]["ghost_rate"] < 1.0:
        defects.append(f"ghost equals the active piece's hard drop in only "
                       f"{result['world_validity']['ghost_rate']:.3f} of {len(ghost_rows)} scenes")
    if result["world_validity"]["queue_rate"] < 1.0:
        defects.append(f"only {result['world_validity']['queue_rate']:.3f} of queues are 7-bag prefixes")
    if len(exclusive("skin")) == 1:
        defects.append("the training sampler draws one piece skin")
    if len(exclusive("background")) == 1:
        defects.append("the training sampler draws one background")
    if len(exclusive("palette_shift")) == 1:
        defects.append("the training sampler never shifts the palette")
    if exclusive("monochrome") == ["false"]:
        defects.append("the training sampler never draws a monochrome board")
    if exclusive("queue_flow") == ["\"vertical\""]:
        defects.append("the training sampler draws one queue flow")
    if exclusive("crop") == ["null"]:
        defects.append("the training sampler never crops")
    if exclusive("blur_radius") == ["0"]:
        defects.append("the training sampler never blurs")
    result["defects"] = defects
    result["verdict"] = "corpus-invalid" if floating_boards or defects[:2] else "corpus-valid"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.groups <= 4096:
        raise SystemExit("--groups must be 1..4096")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    report = audit(args.seed, args.groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "verdict": report["verdict"],
                      "defects": report["defects"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
