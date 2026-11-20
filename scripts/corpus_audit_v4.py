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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision import holdout_v4  # noqa: E402
from tetris_vision.client_matrix_v4 import (  # noqa: E402
    COMPONENTS, expected_component_map,
)
from tetris_vision.clients_v4 import (  # noqa: E402
    ALL_CLIENTS_V4, ALL_CLIENTS_V4B, HELD_OUT_LAYOUTS, ink_aliases_v4, split_clients_v4,
)
from tetris_vision.render_effects_v4 import EffectCoverage  # noqa: E402
from tetris_vision.corpus_validity import (  # noqa: E402
    bag_prefix_valid, ghost_is_hard_drop, support_stats,
)
from tetris_vision.holdout import leakage, split_groups  # noqa: E402
from tetris_vision.shapes import rotated_shape  # noqa: E402

CELL_BANDS = ((0, 10), (10, 16), (16, 28), (28, 64))
AXIS_MINIMUMS = {
    "clients": 20, "ui": 10, "piece": 6, "ghost": 4, "grid": 3, "frame": 4,
    "panel": 4, "font": 3, "background": 5, "effects": 5, "stats": 4,
    "queue_count": 3, "hold": 2, "touch": 1, "webcam": 1, "chat": 1,
    "ad": 1, "garbage": 1, "players": 2, "capture_side": 4, "cell_band": 3,
    "aspect": 2, "archetype": 10, "decision": 2, "perspective": 1,
    "rotation": 1, "blur": 1, "jpeg": 1, "noise": 1, "crop": 1,
    "resample": 3, "occlusion": 1,
}
# The admitted population's own contract: every declared continuous axis must emit at least eight
# distinct values in the gate sample.  These keys are added only for `space="v4b"`, so the
# committed baseline audit and its summary keep their exact shape.
CONTINUOUS_AXIS_MINIMUMS = {
    "gamma": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    "contrast": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    "crop_fraction": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    "blur_value": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    "noise_value": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    "palette_jitter": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
}
SPACES = ("v4", "v4b")


def _space_clients(space):
    if space not in SPACES:
        raise ValueError("explicit corpus space required")
    return ALL_CLIENTS_V4 if space == "v4" else ALL_CLIENTS_V4B


def _axis_minimums(space):
    if space == "v4":
        return AXIS_MINIMUMS
    return {**AXIS_MINIMUMS, **CONTINUOUS_AXIS_MINIMUMS}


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


def _component_flags(record, appearance):
    """Return the visible UI components for one emitted case.

    The layout is the renderer's own rectangle record.  ``garbage_meter`` and ``players``
    therefore use the rectangles that were drawn, not the convenience booleans on the client
    (arcade draws a garbage meter even though its client flag is false).
    """
    world = record["world"]
    layout = appearance["layout"]
    active_cells = _cells(world["active"])
    ghost_cells = _cells(world["ghost"])
    locked_rows = [row for row, line in enumerate(world["locked"]) if any(line)]
    active_rows = [row for _, row in active_cells]
    floating = bool(active_cells) and (not locked_rows or min(active_rows) > max(locked_rows))
    ghost = appearance["ghost"] != "none" and bool(ghost_cells)
    touch = bool(layout.get("touch"))
    cropped = set(appearance.get("cropped_components") or ())
    flags = {
        "board": layout.get("board") is not None,
        "active_piece": bool(active_cells),
        "active_shadow": bool(active_cells),
        "floating_piece": floating,
        "ghost": ghost,
        "ghost_shadow": ghost and appearance["ghost"] == "shadow",
        "hold": bool(appearance.get("hold") and layout.get("hold") is not None),
        "next": layout.get("next") is not None,
        "stats": layout.get("stats") is not None,
        "logo": layout.get("logo") is not None,
        "garbage_meter": layout.get("garbage") is not None,
        "players": bool(layout.get("players")),
        "touch_controls": touch,
        "buttons": touch,
        "webcam": layout.get("webcam") is not None,
        "chat": layout.get("chat") is not None,
        "ad_banner": layout.get("ad") is not None,
        "labels": bool(appearance.get("text_runs")),
        "frame": appearance.get("frame") != "none",
        "grid": appearance.get("grid") != "none",
        "occlusion": bool(layout.get("overlays")) or appearance.get("cells_occluded", 0) > 0,
    }
    # A panel the capture crop removed is not evidence that the component appeared.
    for name in cropped:
        if name in flags:
            flags[name] = False
    return flags


def _iter_cases(seed: int, groups: int, splits, space: str = "v4"):
    from m2_stream_v4 import sample_case_v4

    blocks = split_groups if space == "v4" else holdout_v4.split_groups
    for split in splits:
        block = list(blocks(split))[:groups]
        for group_index in block:
            for view in (0, 1, 2):
                yield split, group_index, view, sample_case_v4(
                    group_index, view, split, seed, space=space)


def audit_v4(seed: int, groups: int, splits=("training", "development", "audit"),
             space: str = "v4"):
    axis_minimums = _axis_minimums(space)
    axes = {key: set() for key in axis_minimums}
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
    client_coverage = {}
    component_coverage = {component: 0 for component in COMPONENTS}
    pool_clients = _space_clients(space)
    pool_by_name = {client.name: client for client in pool_clients}
    expected_by_client = expected_component_map(pool_clients)
    disagreements = []
    effect_coverage = EffectCoverage(space)

    # Cases are streamed, not retained: a 1,728-case audit that keeps every rendered image
    # exceeds a 1 GiB job cap for no reason. The full report keeps only the small rows.
    for split, group_index, view, case in _iter_cases(seed, groups, splits, space):
        cases_count += 1
        record, state, appearance = case.record, case.frame.state, case.record["appearance"]
        world = record["world"]
        effect_coverage.add(appearance)
        client = pool_by_name[record["client"]]
        # The label's own identifiability block is the authority: it is computed from the inks that
        # were actually drawn, so a jittered alias is unknown even when the named palette is not.
        draw = record.get("appearance_draw")
        resolved = client if draw is None else replace(
            client, palette_pieces=tuple(draw["palette_pieces"]),
            palette_garbage=draw["palette_garbage"])
        aliases = set(appearance["identifiability"]["ambiguous"])
        if aliases != set(ink_aliases_v4(resolved)):
            disagreements.append((record["sample_id"], sorted(aliases),
                                  sorted(ink_aliases_v4(resolved))))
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
        if appearance["perspective"]:
            perspective_cases += 1
            perspective_geometry += int(state.board is None)
        accepted += int(state.decision == "accepted")
        held_out += int(appearance["held_out"])
        split_counts[split] += 1
        flags = _component_flags(record, appearance)
        entry = client_coverage.setdefault(record["client"], {
            "family": record["client_family"], "ui": appearance["ui"],
            "held_out": appearance["held_out"], "cases": 0, "splits": {},
            "captures": {}, "components": {component: 0 for component in COMPONENTS},
            "expected_components": expected_by_client[record["client"]],
            "missing_components": [],
        })
        entry["cases"] += 1
        entry["splits"][split] = entry["splits"].get(split, 0) + 1
        capture = str(appearance["capture"])
        entry["captures"][capture] = entry["captures"].get(capture, 0) + 1
        for component, present in flags.items():
            entry["components"][component] += int(present)
            component_coverage[component] += int(present)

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
        axes["players"].add(len(appearance["layout"]["players"]))
        axes["capture_side"].add(appearance["capture"])
        axes["cell_band"].add(_band(appearance["effective_cell"]))
        axes["aspect"].add(round(appearance["aspect"], 2))
        axes["archetype"].add(record["archetype"])
        axes["decision"].add(state.decision)
        if space == "v4b":
            axes["gamma"].add(appearance["gamma"])
            axes["contrast"].add(appearance["contrast"])
            axes["crop_fraction"].add(appearance["crop_fraction"])
            axes["blur_value"].add(appearance["blur"])
            axes["noise_value"].add(appearance["noise"])
            axes["palette_jitter"].add(tuple(record["appearance_draw"]["palette_pieces"]))
        axes["perspective"].add(bool(appearance["perspective"]))
        axes["rotation"].add(bool(appearance["rotation"]))
        axes["blur"].add(bool(appearance["blur"]))
        axes["jpeg"].add(bool(appearance["jpeg"]))
        axes["noise"].add(bool(appearance["noise"]))
        axes["crop"].add(bool(appearance["crop"]))
        axes["resample"].add(appearance["resample"])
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
    coverage["garbage"] = sorted(bool(value) for value in axes["garbage"])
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
    coverage["crop"] = sorted(bool(value) for value in axes["crop"])
    coverage["resample"] = sorted(axes["resample"])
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
    declaration = None
    if space == "v4b":
        declaration = holdout_v4.declaration(split_clients_v4("training", "v4b"),
                                             split_clients_v4("development", "v4b"))
    holdout = {
        "held_out_cases": held_out,
        "split_cases": split_counts,
        "training_ui": sorted({client.ui for client in split_clients_v4("training", space)}),
        "development_ui": sorted({client.ui for client in split_clients_v4("development", space)}),
        "audit_ui": sorted({client.ui for client in split_clients_v4("audit", space)}),
        "held_out_layouts": sorted(HELD_OUT_LAYOUTS),
    }
    effect_report = effect_coverage.report()
    axis_table = {key: {"minimum": minimum, "achieved": len(coverage[key])}
                  for key, minimum in axis_minimums.items()}
    uncovered_clients = sorted(set(expected_by_client) - set(client_coverage))
    for name, entry in client_coverage.items():
        entry["missing_components"] = [
            component for component, declared in entry["expected_components"].items()
            if declared and entry["components"].get(component, 0) == 0
        ]
    missed = {name: row["missing_components"] for name, row in client_coverage.items()
              if row["missing_components"]}
    defects = []
    if uncovered_clients:
        defects.append(f"clients with no rendered case: {uncovered_clients}")
    for name, missing in missed.items():
        defects.append(f"client {name} has no rendered component: {missing}")
    if world_validity["unsupported_components"]:
        defects.append(f"{world_validity['floating_cells']} floating occupied cells")
    if world_validity["ghost_rate"] != 1.0:
        defects.append(f"ghost equals hard drop in {world_validity['ghost_rate']:.3f} of cases")
    if world_validity["queue_rate"] != 1.0:
        defects.append(f"{world_validity['queue_rate']:.3f} of queues are 7-bag prefixes")
    for key, row in axis_table.items():
        if row["achieved"] < row["minimum"]:
            defects.append(f"{key} reaches {row['achieved']} of {row['minimum']} values")
    defects.extend(effect_report["defects"])
    if violations:
        defects.append(f"{len(violations)} aliased types were labelled known")
    if disagreements:
        defects.append(
            f"{len(disagreements)} cases where the label record disagrees with the resolved inks")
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
        "client_component_coverage": not uncovered_clients and not missed,
        "render_effect_coverage": effect_report["checks"]["declared_dimensions_covered"],
    }
    for name, ok in checks.items():
        if not ok:
            defects.append(f"required check failed: {name}")
    if declaration is not None:
        checks["population_admitted"] = declaration["admitted"]
        if not declaration["admitted"]:
            failed = sorted(key for key, ok in declaration["conditions"].items() if not ok)
            defects.append(f"population conditions failed: {failed}")

    return {
        "format": "corpus-audit-v4/1",
        "corpus": "v4b" if space == "v4b" else "v4",
        "space": space,
        "cases": cases_count,
        "groups": groups,
        "seed": seed,
        "splits": list(splits),
        "world_validity": world_validity,
        "coverage": coverage,
        "render_effects": effect_report,
        "client_coverage": {
            name: {**entry,
                   "splits": dict(sorted(entry["splits"].items())),
                   "captures": dict(sorted(entry["captures"].items()))}
            for name, entry in sorted(client_coverage.items())
        },
        "client_coverage_checks": {
            "expected_clients": sorted(expected_by_client),
            "uncovered_clients": uncovered_clients,
            "missing_components": missed,
        },
        "component_coverage": component_coverage,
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
                   "per-cell identifiability, and renderer-declared capture-effect coverage; "
                   "effects remain a secondary capture layer."),
        **({} if declaration is None else {"population": declaration}),
    }


def summarize(report, source_report=None, source_receipt=None):
    keys = ("format", "corpus", "cases", "groups", "seed", "splits", "world_validity",
            "coverage", "client_coverage", "client_coverage_checks", "component_coverage",
            "axes", "render_effects", "identifiability", "holdout", "checks", "defects",
            "verdict", "accepted_cases", "policy")
    # A report without an admitted population keeps the committed summary's exact shape.
    if "population" in report:
        keys = keys + ("population",)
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
    parser.add_argument("--space", choices=SPACES, default="v4")
    args = parser.parse_args()
    if not 1 <= args.groups <= 4096:
        raise SystemExit("--groups must be 1..4096")
    if args.space == "v4b" and args.groups > len(holdout_v4.split_groups("audit")):
        raise SystemExit("--groups exceeds the smallest block of the v4b space")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    report = audit_v4(args.seed, args.groups, tuple(args.splits), args.space)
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
