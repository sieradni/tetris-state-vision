"""Audit the corpus the streaming trainer actually consumes.

The default corpus is v3: the play simulator plus the client zoo, sampled through the same
``sample_case_v3`` the trainer calls via ``m2_curriculum.sample_for``. The audit checks the
*world* (support, ghost = hard drop, 7-bag), the *labels* (per-cell identifiability), and the
*coverage* (which generator axes are emitted, and how many values each has).

``--corpus v2`` keeps the historical authored sampler available for comparison; it reports
``corpus-invalid`` by construction and is not the training path.
"""

import argparse
import json
from pathlib import Path

from tetris_vision.clients import ALL_CLIENTS, ink_aliases
from tetris_vision.corpus_validity import (bag_prefix_valid, ghost_is_hard_drop,
                                           support_stats)
from tetris_vision.layout import sample_layout
from tetris_vision.render import Appearance, sample_scene
from tetris_vision.shapes import rotated_shape

PIECE_DENSITY = ("empty", "sparse", "dense")
CELL_BANDS = ((6, 10), (10, 16), (16, 28), (28, 64))
AXIS_MINIMUMS = {
    "clients": 8, "palette_family": 8, "piece_skin": 6, "board_decoration": 4,
    "cell_band": 4, "capture_scale": 4, "aspect": 3, "perspective": 3, "rotation": 3,
    "effects": 8, "distractors": 9, "occlusion": 5, "queue_layout": 12,
    "queue_visibility": 4, "stack_archetype": 10, "capture_artifact": 4,
}
CLIENTS_BY_NAME = {client.name: client for client in ALL_CLIENTS}


class _Pose:
    def __init__(self, piece, column, row, rotation, cells):
        self.piece, self.column, self.row, self.rotation, self.cells = (
            piece, column, row, rotation, cells)


def _band(value):
    for low, high in CELL_BANDS:
        if low <= value < high:
            return f"{low}-{high}"
    return "64+"


def _sample_training_case(seed, group_index, view):
    """Historical v2 sampler, retained only for the comparison report."""
    scene_seed = seed + group_index
    density = PIECE_DENSITY[group_index % 3]
    scene = sample_scene(scene_seed, density, varied=True)
    layout = sample_layout(scene_seed + 0xB04D, len(scene.queue), flow="vertical")
    grid = view == 0 or (view == 2 and group_index % 2 == 0)
    appearance = Appearance(seed=scene_seed, grid=grid, border=grid)
    return scene, layout, appearance


def audit_v2(seed, groups):
    rows = []
    for group_index in range(groups):
        for view in range(3):
            scene, layout, appearance = _sample_training_case(seed, group_index, view)
            support = support_stats(scene.locked)
            ghost = ghost_is_hard_drop(scene.locked, scene.active, scene.ghost)
            rows.append({
                "floating_cells": support["floating_cells"],
                "unsupported_components": support["unsupported_components"],
                "occupied_cells": sum(1 for row in scene.locked for piece in row if piece),
                "ghost_is_hard_drop": ghost,
                "queue_bag_valid": bag_prefix_valid(scene.queue),
                "skin": appearance.skin, "background": appearance.background,
                "palette_shift": appearance.palette_shift,
                "monochrome": appearance.monochrome, "crop": appearance.crop,
                "blur_radius": appearance.blur_radius, "occluded_cells": list(appearance.occluded_cells),
                "queue_flow": layout.queue_flow, "cell_size": layout.cell_size,
                "canvas": list(layout.canvas),
            })
    boards = len(rows)
    ghost_rows = [row for row in rows if row["ghost_is_hard_drop"] is not None]
    report = {
        "corpus": "v2", "cases": boards, "groups": groups, "seed": seed,
        "world_validity": {
            "boards_with_unsupported_component": sum(1 for row in rows if row["unsupported_components"]),
            "floating_cells": sum(row["floating_cells"] for row in rows),
            "occupied_cells": sum(row["occupied_cells"] for row in rows),
            "ghost_present": len(ghost_rows),
            "ghost_is_hard_drop": sum(1 for row in ghost_rows if row["ghost_is_hard_drop"]),
            "ghost_rate": (sum(1 for row in ghost_rows if row["ghost_is_hard_drop"]) /
                           max(1, len(ghost_rows))),
            "queue_bag_valid": sum(1 for row in rows if row["queue_bag_valid"]),
            "queue_rate": sum(1 for row in rows if row["queue_bag_valid"]) / boards,
        },
        "coverage": {
            "skin": sorted({row["skin"] for row in rows}),
            "background": sorted({row["background"] for row in rows}),
            "palette_shift": sorted({row["palette_shift"] for row in rows}),
            "monochrome": sorted({row["monochrome"] for row in rows}),
            "queue_flow": sorted({row["queue_flow"] for row in rows}),
            "crop": sorted({str(row["crop"]) for row in rows}),
        },
    }
    report["verdict"] = ("corpus-valid"
                         if report["world_validity"]["boards_with_unsupported_component"] == 0
                         and report["world_validity"]["ghost_rate"] == 1
                         and report["world_validity"]["queue_rate"] == 1
                         and len(report["coverage"]["skin"]) > 1
                         and len(report["coverage"]["palette_shift"]) > 1
                         and report["coverage"]["monochrome"] != [False]
                         and len(report["coverage"]["queue_flow"]) > 1
                         else "corpus-invalid")
    report["defects"] = [] if report["verdict"] == "corpus-valid" else ["v2 sampler is the retired authored one"]
    return report


def audit_v3(seed, groups, splits=("training", "development", "audit")):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from m2_stream_v3 import sample_case_v3

    cases = []
    for split in splits:
        for group_index in range(groups):
            for view in range(3):
                # The trainer's capture side is a declared profile. 512 is the published
                # default; 960 is supported and exercises the high effective-cell band that
                # a 20-row board mathematically cannot reach at 512 (512/21 ~ 24 px).
                capture_side = 960 if (group_index % 6 == 5) else 512
                case = sample_case_v3(group_index, view, split, seed,
                                      max_side=capture_side)
                cases.append((split, group_index, view, case))

    world_rows, label_rows = [], []
    axes = {key: set() for key in AXIS_MINIMUMS}
    archetypes, held_out, queue_shapes = set(), 0, set()
    capture_scales = {}
    type_known = alias_unknown = cover_unknown = geometry_unknown = 0
    violations = []
    admitted_bad = 0
    named = {key: 0 for key in ("monochrome_cases", "crop_cases", "blur_cases",
                                "cell_occlusion_cases", "cells_occluded",
                                "non_vertical_queue_cases", "perspective_cases",
                                "rotation_cases", "compression_cases", "noise_cases",
                                "effect_cases")}
    effect_cases = {}
    for split, group_index, view, case in cases:
        record, state, appearance = case.record, case.frame.state, case.record["appearance"]
        world = record["world"]
        client = CLIENTS_BY_NAME[record["client"]]
        aliases = ink_aliases(client)
        def cells_of(placement):
            piece, column, row, rotation = placement
            return tuple((c + column, r + row) for c, r in rotated_shape(piece, rotation))
        active = _Pose(*world["active"], cells_of(world["active"]))
        ghost = _Pose(*world["ghost"], cells_of(world["ghost"]))
        support = support_stats(tuple(tuple(row) for row in world["locked"]))
        ghost_ok = (ghost_is_hard_drop(world["locked"], active, ghost)
                    if state.ghost.status == "observed" else None)
        queue_ok = bag_prefix_valid(tuple(world["queue"]))
        world_rows.append({
            "split": split, "group": group_index, "view": view,
            "floating_cells": support["floating_cells"],
            "unsupported_components": support["unsupported_components"],
            "occupied_cells": sum(1 for row in world["locked"] for piece in row if piece),
            "ghost": ghost_ok, "bag": queue_ok,
        })

        known = unknown_geometry = 0
        if state.board is not None:
            for row in state.board.rows:
                for cell in row:
                    if cell.occupied is None:
                        unknown_geometry += 1
                    elif cell.semantic is not None:
                        known += int(cell.semantic != "G")
                        if cell.semantic != "G" and len(aliases[cell.semantic]) > 1:
                            violations.append((record["sample_id"], cell.semantic,
                                               list(aliases[cell.semantic])))
        else:
            unknown_geometry += 200
        alias_unknown += appearance["type_unknown_alias"]
        cover_unknown += appearance["type_unknown_cover"]
        type_known += known
        label_rows.append({
            "sample_id": record["sample_id"], "client": record["client"], "split": split,
            "known_types": known, "alias_unknown": appearance["type_unknown_alias"],
            "cover_unknown": appearance["type_unknown_cover"],
            "unknown_geometry": unknown_geometry, "decision": state.decision,
        })
        admitted = appearance["admitted"]
        if admitted and (unknown_geometry or appearance["effective_cell"] < 10):
            admitted_bad += 1
        layout = appearance["layout"]
        named["monochrome_cases"] += int(appearance["palette"] in ("mono4", "one_bit"))
        named["crop_cases"] += int(bool(appearance["crop"]))
        named["blur_cases"] += int(appearance["blur"] > 0)
        named["cell_occlusion_cases"] += int(appearance["cells_occluded"] > 0)
        named["cells_occluded"] += appearance["cells_occluded"]
        named["non_vertical_queue_cases"] += int(layout["queue_flow"] != "vertical")
        named["perspective_cases"] += int(bool(appearance["perspective"]))
        named["rotation_cases"] += int(bool(appearance["rotation"]))
        named["compression_cases"] += int(bool(appearance["jpeg"]))
        named["noise_cases"] += int(appearance["noise"] > 0)
        if appearance["effects"]:
            named["effect_cases"] += 1
            for effect in appearance["effects"]:
                effect_cases[effect] = effect_cases.get(effect, 0) + 1

        axes["clients"].add(record["client"])
        axes["palette_family"].add(appearance["palette"])
        axes["piece_skin"].add(appearance["skin"])
        axes["board_decoration"].add((appearance["grid"], appearance["border"],
                                      appearance["rounded"], appearance["shadow"],
                                      appearance["glass"]))
        axes["cell_band"].add(_band(appearance["cell"]))
        axes["capture_scale"].add(_band(appearance["effective_cell"]))
        capture_scales.setdefault(appearance["capture_side"], set()).add(
            _band(appearance["effective_cell"]))
        axes["aspect"].add(appearance["aspect"])
        axes["perspective"].add(appearance["perspective"])
        axes["rotation"].add(appearance["rotation"])
        for effect in appearance["effects"]:
            axes["effects"].add(effect)
        for distractor in appearance["distractors"]:
            axes["distractors"].add(distractor)
        for occluder in appearance["occluders"]:
            axes["occlusion"].add(occluder)
        axes["queue_layout"].add((appearance["layout"]["queue_flow"],
                                  appearance["layout"]["queue_side"]))
        axes["queue_visibility"].add(record["queue_length"])
        if appearance["queue_visibility"] != "visible":
            axes["queue_visibility"].add(appearance["queue_visibility"])
        axes["stack_archetype"].add(record["archetype"])
        if appearance["jpeg"]:
            axes["capture_artifact"].add(("jpeg", appearance["jpeg"]))
        if appearance["blur"]:
            axes["capture_artifact"].add(("blur", round(appearance["blur"], 1)))
        if appearance["noise"]:
            axes["capture_artifact"].add(("noise", round(appearance["noise"], 2)))
        if appearance["crop"]:
            axes["capture_artifact"].add(("crop", True))
        archetypes.add(record["archetype"])
        held_out += int(appearance["held_out"])
        queue_shapes.add((appearance["layout"]["queue_flow"], record["queue_length"]))

    boards = len(world_rows)
    ghost_rows = [row for row in world_rows if row["ghost"] is not None]
    coverage = {key: sorted(values, key=str) for key, values in axes.items()}
    coverage["queue_layout"] = [list(value) for value in coverage["queue_layout"]]
    coverage["held_out_cases"] = held_out
    coverage["capture_scale_by_side"] = {side: sorted(values)
                                         for side, values in sorted(capture_scales.items())}
    coverage["queue_shapes"] = [list(value) for value in sorted(queue_shapes)]
    world_validity = {
        "cases": boards,
        "floating_cells": sum(row["floating_cells"] for row in world_rows),
        "unsupported_components": sum(row["unsupported_components"] for row in world_rows),
        "boards_with_unsupported_component": sum(
            1 for row in world_rows if row["unsupported_components"]),
        "occupied_cells": sum(row["occupied_cells"] for row in world_rows),
        "ghost_checked": len(ghost_rows),
        "ghost_is_hard_drop": sum(1 for row in ghost_rows if row["ghost"]),
        "ghost_rate": (sum(1 for row in ghost_rows if row["ghost"]) / max(1, len(ghost_rows))),
        "queue_checked": boards,
        "queue_bag_valid": sum(1 for row in world_rows if row["bag"]),
        "queue_rate": sum(1 for row in world_rows if row["bag"]) / boards,
    }
    identifiability = {
        "cells_with_known_type": type_known,
        "cells_type_unknown_by_alias": alias_unknown,
        "cells_type_unknown_by_occlusion": cover_unknown,
        # V-198: occupancy-unknown is the labels' own count. A cell whose fill is covered keeps
        # its occupancy observable and is reported separately as type-unknown by occlusion.
        "cells_with_unknown_occupancy": sum(row["unknown_geometry"] for row in label_rows),
        "alias_label_violations": len(violations),
        "held_out_cases": held_out,
    }
    axis_table = {key: {"minimum": minimum, "achieved": len(coverage[key])}
                  for key, minimum in AXIS_MINIMUMS.items()}
    defects = []
    if world_validity["unsupported_components"]:
        defects.append(f"{world_validity['floating_cells']} floating occupied cells")
    if world_validity["ghost_rate"] != 1.0:
        defects.append(f"ghost equals hard drop in {world_validity['ghost_rate']:.3f} of cases")
    if world_validity["queue_rate"] != 1.0:
        defects.append(f"{world_validity['queue_rate']:.3f} of queues are 7-bag prefixes")
    for key, row in axis_table.items():
        if row["achieved"] < row["minimum"]:
            defects.append(f"{key} reaches {row['achieved']} of {row['minimum']} values")
    for key, value in named.items():
        if value < 1:
            defects.append(f"named axis {key} never observed")
    checks = {
        "monochrome_observed": named["monochrome_cases"] > 0,
        "crop_observed": named["crop_cases"] > 0,
        "blur_observed": named["blur_cases"] > 0,
        "cell_occlusion_observed": named["cells_occluded"] > 0,
        "non_vertical_queue_observed": named["non_vertical_queue_cases"] > 0,
        "perspective_observed": named["perspective_cases"] > 0,
        "rotation_observed": named["rotation_cases"] > 0,
        "compression_observed": named["compression_cases"] > 0,
        "noise_observed": named["noise_cases"] > 0,
        "effects_observed": named["effect_cases"] > 0,
        "held_out_configs": held_out > 0,
        "identifiability_labels": (alias_unknown + cover_unknown) > 0,
        "admitted_cases_readable": admitted_bad == 0,
        "alias_label_integrity": not violations,
    }
    for name, ok in checks.items():
        if not ok:
            defects.append(f"required observable missing: {name}")
    report = {
        "corpus": "v3", "cases": boards, "groups": groups, "seed": seed,
        "splits": list(splits), "world_validity": world_validity,
        "coverage": coverage, "axes": axis_table, "identifiability": identifiability,
        "named_axes": {**named, "effect_names": sorted(effect_cases),
                       "effect_cases_by_name": dict(sorted(effect_cases.items()))},
        "checks": checks, "defects": defects,
        "verdict": "corpus-valid" if not defects else "corpus-invalid",
        "labels": label_rows,
        "samples": world_rows,
    }
    return report


def summarize(report, source_report, source_receipt=None):
    """The trimmed projection that is committed; the full report stays in runs/."""
    import hashlib
    return {
        "format": "corpus-audit-summary/1",
        "corpus": report["corpus"], "verdict": report["verdict"],
        "defects": report["defects"], "cases": report["cases"],
        "groups": report["groups"], "seed": report["seed"],
        "splits": report["splits"], "world_validity": report["world_validity"],
        "axes": report["axes"], "coverage": report["coverage"],
        "identifiability": report["identifiability"],
        "named_axes": report["named_axes"], "checks": report["checks"],
        "source_report": Path(source_report).as_posix(),
        "source_report_sha256": hashlib.sha256(Path(source_report).read_bytes()).hexdigest(),
        "source_receipt": Path(source_receipt).as_posix() if source_receipt else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--corpus", choices=("v3", "v2"), default="v3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path,
                        help="write the trimmed, committed projection of the report")
    parser.add_argument("--receipt", type=Path, help="bounded-run receipt to name in the summary")
    args = parser.parse_args()
    if not 1 <= args.groups <= 4096:
        raise SystemExit("--groups must be 1..4096")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    report = audit_v3(args.seed, args.groups) if args.corpus == "v3" else audit_v2(args.seed, args.groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(
            json.dumps(summarize(report, args.output, args.receipt), indent=2) + "\n",
            encoding="utf-8")
        print(json.dumps({"summary": str(args.summary)}))
    print(json.dumps({"status": "passed", "verdict": report["verdict"],
                      "defects": report["defects"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
