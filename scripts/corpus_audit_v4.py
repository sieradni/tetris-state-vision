"""Audit the v4 screenshot corpus before it is used.

The v4 audit checks the same world and label contracts as v3, then adds the axes that actually
define this corpus: structural UI family, piece style, ghost style, board chrome, panel/font
style, touch/console/stream chrome, capture resolution and the declared structural holdout.

Usage (inside run_bounded.py):
    python scripts/corpus_audit_v4.py --groups 192 --output runs/corpus-v4-audit-r1.json \
        --summary docs/corpus-v4-audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import (  # noqa: E402
    ALL_CLIENTS_V4, HELD_OUT_LAYOUTS, ink_aliases_v4, split_clients_v4,
)
from tetris_vision.corpus_validity import (  # noqa: E402
    bag_prefix_valid, ghost_is_hard_drop, support_stats,
)
from tetris_vision.holdout import leakage, split_groups  # noqa: E402
from tetris_vision.shapes import rotated_shape  # noqa: E402

CELL_BANDS = ((0, 10), (10, 16), (16, 28), (28, 64))
AXIS_MINIMUMS = {
    "clients": 20, "ui": 10, "piece": 6, "ghost": 4, "grid": 3, "frame": 4,
    "panel": 4, "font": 3, "background": 5, "effects": 3, "stats": 4,
    "queue_count": 3, "hold": 2, "touch": 1, "webcam": 1, "chat": 1,
    "ad": 1, "garbage": 1, "players": 2, "capture_side": 4, "cell_band": 3,
    "aspect": 2, "archetype": 10, "decision": 2, "perspective": 1,
    "rotation": 1, "blur": 1, "jpeg": 1, "noise": 1, "occlusion": 1,
}


class _Pose:
    def __init__(self, piece, column, row, rotation, cells):
        self.piece, self.column, self.row, self.rotation, self.cells = (
            piece, column, row, rotation, cells)


def _band(value: float) -> str:
    for low, high in CELL_BANDS:
        if low <= value < high:
            return f"{low}-{high}"
    return "64+"


def _cells(placement):
    piece, column, row, rotation = placement
    return tuple((c + column, r + row) for c, r in rotated_shape(piece, rotation))


def _iter_cases(seed: int, groups: int, splits):
    from m2_stream_v4 import sample_case_v4

    for split in splits:
        block = list(split_groups(split))[:groups]
        for group_index in block:
            for view in (0, 1, 2):
                yield split, group_index, view, sample_case_v4(group_index, view, split, seed)


def audit_v4(seed: int, groups: int, splits=("training", "development", "audit")):
    axes = {key: set() for key in AXIS_MINIMUMS}
    world_rows, label_rows = [], []
    violations = []
    world_support = {"floating_cells": 0, "unsupported_components": 0, "occupied_cells": 0}
    ghost_checked = ghost_ok = queue_ok = 0
    type_known = alias_unknown = cover_unknown = occupancy_unknown = 0
    ghost_none_cases = ghost_none_unknown = 0
    occlusion_cases = occlusion_unknown = 0
    perspective_cases = perspective_geometry = 0
    accepted = 0
    held_out = 0
    split_counts = {split: 0 for split in splits}
    cases_count = 0

    # Cases are streamed, not retained: a 1,728-case audit that keeps every rendered image
    # exceeds a 1 GiB job cap for no reason. The full report keeps only the small rows.
    for split, group_index, view, case in _iter_cases(seed, groups, splits):
        cases_count += 1
        record, state, appearance = case.record, case.frame.state, case.record["appearance"]
        world = record["world"]
        client = next(item for item in ALL_CLIENTS_V4 if item.name == record["client"])
        aliases = set(ink_aliases_v4(client))
        locked = tuple(tuple(row) for row in world["locked"])
        support = support_stats(locked)
        for key in world_support:
            world_support[key] += support.get(key, 0) if key != "occupied_cells" else 0
        world_support["occupied_cells"] += sum(1 for row in world["locked"] for piece in row if piece)
        active = _Pose(*world["active"], _cells(world["active"]))
        ghost = _Pose(*world["ghost"], _cells(world["ghost"]))
        ghost_result = (ghost_is_hard_drop(locked, active, ghost)
                        if state.ghost.status == "observed" else None)
        if ghost_result is not None:
            ghost_checked += 1
            ghost_ok += int(ghost_result)
        queue_ok += int(bag_prefix_valid(tuple(world["queue"])))

        known = unknown_geometry = 0
        if state.board is not None:
            for row in state.board.rows:
                for cell in row:
                    if cell.occupied is None:
                        occupancy_unknown += 1
                    elif cell.semantic is not None:
                        known += int(cell.semantic != "G")
                        if cell.semantic != "G" and cell.semantic in aliases:
                            violations.append((record["sample_id"], cell.semantic,
                                               sorted(aliases)))
        else:
            unknown_geometry += 200
            occupancy_unknown += 200
        type_known += known
        alias_unknown += appearance["type_unknown_alias"]
        cover_unknown += appearance["type_unknown_cover"]
        if client.ghost == "none":
            ghost_none_cases += 1
            ghost_none_unknown += int(state.ghost.status == "unknown")
        if appearance["cells_occluded"] > 0:
            occlusion_cases += 1
            occlusion_unknown += int(appearance["occupancy_unknown"] > 0)
        if client.perspective:
            perspective_cases += 1
            perspective_geometry += int(state.board is None)
        accepted += int(state.decision == "accepted")
        held_out += int(appearance["held_out"])
        split_counts[split] += 1

        axes["clients"].add(record["client"])
        axes["ui"].add(appearance["ui"])
        axes["piece"].add(appearance["piece"])
        axes["ghost"].add(appearance["ghost"])
        axes["grid"].add(appearance["grid"])
        axes["frame"].add(appearance["frame"])
        axes["panel"].add(appearance["panel"])
        axes["font"].add(appearance["font"])
        axes["background"].add(appearance["background"])
        axes["effects"].update(appearance["effects"])
        axes["stats"].add(tuple(appearance["stats"]))
        axes["queue_count"].add(record["queue_length"])
        axes["hold"].add(bool(appearance["hold"]))
        axes["touch"].add(bool(appearance["touch"]))
        axes["webcam"].add(bool(appearance["webcam"]))
        axes["chat"].add(bool(appearance["chat"]))
        axes["ad"].add(bool(appearance["ad"]))
        axes["garbage"].add(bool(appearance["garbage"]))
        axes["players"].add(appearance["players"])
        axes["capture_side"].add(appearance["capture"])
        axes["cell_band"].add(_band(appearance["effective_cell"]))
        axes["aspect"].add(round(appearance["aspect"], 2))
        axes["archetype"].add(record["archetype"])
        axes["decision"].add(state.decision)
        axes["perspective"].add(bool(appearance["perspective"]))
        axes["rotation"].add(bool(appearance["rotation"]))
        axes["blur"].add(bool(appearance["blur"]))
        axes["jpeg"].add(bool(appearance["jpeg"]))
        axes["noise"].add(bool(appearance["noise"]))
        axes["occlusion"].add(appearance["cells_occluded"] > 0)

        world_rows.append({
            "split": split, "group": group_index, "view": view,
            "client": record["client"], "archetype": record["archetype"],
            "floating_cells": support["floating_cells"],
            "unsupported_components": support["unsupported_components"],
            "occupied_cells": sum(1 for row in world["locked"] for piece in row if piece),
            "ghost": ghost_result, "bag": bag_prefix_valid(tuple(world["queue"])),
        })
        label_rows.append({
            "sample_id": record["sample_id"], "client": record["client"], "split": split,
            "decision": state.decision, "known_types": known,
            "alias_unknown": appearance["type_unknown_alias"],
            "cover_unknown": appearance["type_unknown_cover"],
            "unknown_geometry": unknown_geometry,
            "effective_cell": round(appearance["effective_cell"], 3),
        })

    coverage = {key: sorted(values, key=str) for key, values in axes.items()}
    coverage["touch"] = sorted(bool(value) for value in axes["touch"])
    coverage["webcam"] = sorted(bool(value) for value in axes["webcam"])
    coverage["chat"] = sorted(bool(value) for value in axes["chat"])
    coverage["ad"] = sorted(bool(value) for value in axes["ad"])
    coverage["garbage"] = sorted(bool(value) for value in axes["garbage"])
    coverage["hold"] = sorted(bool(value) for value in axes["hold"])
    coverage["perspective"] = sorted(bool(value) for value in axes["perspective"])
    coverage["rotation"] = sorted(bool(value) for value in axes["rotation"])
    coverage["blur"] = sorted(bool(value) for value in axes["blur"])
    coverage["jpeg"] = sorted(bool(value) for value in axes["jpeg"])
    coverage["noise"] = sorted(bool(value) for value in axes["noise"])
    coverage["occlusion"] = sorted(bool(value) for value in axes["occlusion"])
    coverage["stats"] = [list(value) for value in coverage["stats"]]
    coverage["split_clients"] = {
        split: sorted({row["client"] for row in world_rows if row["split"] == split})
        for split in splits
    }
    world_validity = {
        "cases": cases_count,
        "floating_cells": world_support["floating_cells"],
        "unsupported_components": world_support["unsupported_components"],
        "boards_with_unsupported_component": sum(
            1 for row in world_rows if row["unsupported_components"]),
        "occupied_cells": world_support["occupied_cells"],
        "ghost_checked": ghost_checked,
        "ghost_is_hard_drop": ghost_ok,
        "ghost_rate": ghost_ok / max(1, ghost_checked),
        "queue_checked": cases_count,
        "queue_bag_valid": queue_ok,
        "queue_rate": queue_ok / cases_count,
    }
    identifiability = {
        "cells_with_known_type": type_known,
        "cells_type_unknown_by_alias": alias_unknown,
        "cells_type_unknown_by_occlusion": cover_unknown,
        "cells_with_unknown_occupancy": occupancy_unknown,
        "alias_label_violations": len(violations),
    }
    holdout = {
        "held_out_cases": held_out,
        "split_cases": split_counts,
        "training_ui": sorted({client.ui for client in split_clients_v4("training")}),
        "development_ui": sorted({client.ui for client in split_clients_v4("development")}),
        "audit_ui": sorted({client.ui for client in split_clients_v4("audit")}),
        "held_out_layouts": sorted(HELD_OUT_LAYOUTS),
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
    if violations:
        defects.append(f"{len(violations)} aliased types were labelled known")
    training_ui = set(holdout["training_ui"])
    leaked = training_ui & set(HELD_OUT_LAYOUTS)
    if leaked:
        defects.append(f"training uses held-out UI layouts: {sorted(leaked)}")
    for split in ("development", "audit"):
        wrong = set(holdout[f"{split}_ui"]) - set(HELD_OUT_LAYOUTS)
        if wrong:
            defects.append(f"{split} uses non-held-out UI layouts: {sorted(wrong)}")
    if ghost_none_cases != ghost_none_unknown:
        defects.append(f"{ghost_none_cases - ghost_none_unknown} no-ghost cases claim a ghost")
    if occlusion_cases != occlusion_unknown:
        defects.append(f"{occlusion_cases - occlusion_unknown} occluded cases claim full occupancy")
    if perspective_cases != perspective_geometry:
        defects.append(f"{perspective_cases - perspective_geometry} perspective cases keep a board")
    leaked_rows = leakage([(row["split"], row["group"], row["archetype"], row["client"])
                           for row in world_rows])
    defects.extend(leaked_rows)
    checks = {
        "world_support": world_validity["unsupported_components"] == 0,
        "ghost_is_hard_drop": world_validity["ghost_rate"] == 1.0,
        "queue_is_bag_prefix": world_validity["queue_rate"] == 1.0,
        "structural_holdout": not leaked and not leaked_rows,
        "alias_label_integrity": not violations,
        "no_ghost_is_unknown": ghost_none_cases == ghost_none_unknown,
        "occlusion_is_unknown": occlusion_cases == occlusion_unknown,
        "perspective_has_no_board": perspective_cases == perspective_geometry,
        "acceptance_present": accepted > 0,
    }
    for name, ok in checks.items():
        if not ok:
            defects.append(f"required check failed: {name}")

    return {
        "format": "corpus-audit-v4/1",
        "corpus": "v4",
        "cases": cases_count,
        "groups": groups,
        "seed": seed,
        "splits": list(splits),
        "world_validity": world_validity,
        "coverage": coverage,
        "axes": axis_table,
        "identifiability": identifiability,
        "holdout": holdout,
        "checks": checks,
        "defects": defects,
        "verdict": "corpus-valid" if not defects else "corpus-invalid",
        "accepted_cases": accepted,
        "labels": label_rows,
        "samples": world_rows,
        "policy": ("v4: structural client UI families, piece/ghost/board rendering, "
                   "per-cell identifiability; effects are a secondary capture layer."),
    }


def summarize(report, source_report=None, source_receipt=None):
    keys = ("format", "corpus", "cases", "groups", "seed", "splits", "world_validity",
            "coverage", "axes", "identifiability", "holdout", "checks", "defects",
            "verdict", "accepted_cases", "policy")
    summary = {key: report[key] for key in keys}
    summary["source_report"] = Path(source_report).as_posix() if source_report else None
    summary["source_receipt"] = Path(source_receipt).as_posix() if source_receipt else None
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--splits", nargs="+", choices=("training", "development", "audit"),
                        default=("training", "development", "audit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if not 1 <= args.groups <= 4096:
        raise SystemExit("--groups must be 1..4096")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    report = audit_v4(args.seed, args.groups, tuple(args.splits))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(
            summarize(report, args.output, args.receipt), indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"summary": str(args.summary)}))
    print(json.dumps({"status": "passed", "verdict": report["verdict"],
                      "defects": report["defects"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
