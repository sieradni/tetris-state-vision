"""Audit the corpus the streaming trainer actually consumes.

The default corpus is v3: the play simulator plus the client zoo, sampled through the same
``sample_case_v3`` the trainer calls via ``m2_curriculum.sample_for``. The audit checks the
*world* (support, ghost = hard drop, 7-bag), the *labels* (per-cell identifiability), and the
*coverage* (which generator axes are emitted, and how many values each has).

``--corpus v2`` keeps the historical authored sampler available for comparison; it reports
``corpus-invalid`` by construction and is not the training path.
"""

import argparse
import ast
import hashlib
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


# The routine drift pin. A full gate run is the milestone receipt; this is what makes a stale
# committed audit fail a normal checkout instead of waiting for someone to remember to re-run it.
PROBE = {"groups": 8, "views": 3, "capture_side": 512,
         "splits": ("training", "development", "audit")}
FACT_KEYS = ("format", "corpus", "verdict", "defects", "cases", "groups", "seed", "splits",
             "world_validity", "axes", "coverage", "identifiability", "named_axes", "checks")
REMEDY = (".venv/Scripts/python.exe scripts/corpus_audit.py --groups 96 --output "
          "runs/corpus-gate-rN.json --summary runs/corpus-gate-rN-summary.json "
          "--audit-artifact docs/corpus-v3-audit.json --pin docs/corpus-drift-pin.json")


def content_digest(path):
    """Digest the committed content: CRLF is normalized to LF, the repository's own rule.

    ``* text=auto eol=lf`` stores LF while a Windows working copy has CRLF, so a raw-byte
    digest would make a correct pin fail on a fresh checkout and make a line-ending flip look
    like corpus drift. ``tools/check_frozen_evidence.py`` digests the same way.
    """
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _imported_names(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." * node.level + (node.module or ""))
    return names


def _resolve_import(root, source, name):
    """The first-party file an import names, or None for stdlib and third-party modules."""
    source = Path(source)
    if name.startswith("."):
        base, module = source.parent, name.lstrip(".")
        while module.startswith("."):
            base, module = base.parent, module[1:]
        candidate = base / (module.replace(".", "/") + ".py")
    elif name.split(".")[0] == "tetris_vision":
        candidate = root / "src" / (name.replace(".", "/") + ".py")
    else:
        candidate = root / "scripts" / (name.replace(".", "/") + ".py")
    if candidate.is_file() and candidate.resolve().is_relative_to(root):
        return candidate.resolve()
    return None


def generation_sources(root):
    """Every first-party module the v3 generator and this audit import.

    Computed from the import graph rather than written down, so a new import cannot be left out
    of a hand-kept list: the pin covers the measuring code as well as the thing measured.
    """
    root = Path(root).resolve()
    seen, pending = set(), ["scripts/m2_stream_v3.py", "scripts/corpus_audit.py"]
    while pending:
        relative = pending.pop()
        if relative in seen:
            continue
        path = root / relative
        if not path.is_file():
            raise ValueError(f"declared corpus source is missing: {relative}")
        seen.add(relative)
        for name in _imported_names(path):
            candidate = _resolve_import(root, path, name)
            if candidate is not None:
                pending.append(candidate.relative_to(root).as_posix())
    return sorted(seen)


def source_digests(root, sources=None):
    root = Path(root).resolve()
    return {relative: content_digest(root / relative)
            for relative in (sources or generation_sources(root))}


def probe_cases(seed, spec=None):
    """The declared drift probe: a small, fixed slice of the population the audit measures."""
    spec = dict(PROBE if spec is None else spec)
    from m2_stream_v3 import sample_case_v3

    rows = []
    for split in spec["splits"]:
        for group_index in range(spec["groups"]):
            for view in range(spec["views"]):
                record = sample_case_v3(group_index, view, split, seed,
                                        max_side=spec["capture_side"]).record
                rows.append({"sample_id": record["sample_id"],
                             "image_pixels_sha256": record["image_pixels_sha256"],
                             "state_sha256": record["state_sha256"],
                             "archetype": record["archetype"],
                             "client": record["client"],
                             "queue_length": record["queue_length"]})
    return rows


def probe_digest(rows):
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def pin_record(report, artifact, root, seed):
    """The pin for this run, or a refusal when the committed audit describes a different corpus.

    The pin is written by the gate, never by hand: it records the committed artifact's bytes and
    facts, the generation/audit source digests and a probe of real pixels and labels. Refusing to
    pin a mismatched artifact is what stops the mechanism from blessing a stale one.
    """
    root = Path(root).resolve()
    artifact = Path(artifact)
    committed = json.loads((root / artifact).read_text(encoding="utf-8"))
    # Compare serialized forms: `summarize` keeps tuple-valued axes as tuples and the artifact
    # stores them as JSON lists, so comparing the in-memory dict would report a drift that the
    # bytes do not have.
    fresh = json.loads(json.dumps(summarize(report)))
    differing = [key for key in FACT_KEYS if fresh.get(key) != committed.get(key)]
    if differing:
        raise ValueError(f"the committed audit does not describe this corpus: {artifact} differs "
                         f"in {differing}; re-issue it before pinning")
    rows = probe_cases(seed)
    return {
        "format": "corpus-drift-pin/1",
        "policy": ("a routine check recomputes this pin on every checkout: any change to the "
                   "generation or audit source it names, to the committed artifact's bytes, or "
                   "to the declared probe's pixels and labels fails tests/test_corpus_drift.py "
                   "until the gate is re-run"),
        "audit": {"artifact": artifact.as_posix(), "sha256": content_digest(root / artifact),
                  "verdict": committed["verdict"], "cases": committed["cases"],
                  "groups": committed["groups"], "seed": committed["seed"],
                  "splits": committed["splits"],
                  "source_report": committed.get("source_report"),
                  "source_report_sha256": committed.get("source_report_sha256")},
        "probe": {**{key: PROBE[key] for key in ("groups", "views", "splits", "capture_side")},
                  "cases": len(rows), "sha256": probe_digest(rows)},
        "sources": source_digests(root),
    }


def verify_pin(pin, root, rows=None):
    """Raise naming what drifted; return the probe digest when the pin still describes the tree."""
    root = Path(root).resolve()
    expected, current = pin["sources"], source_digests(root)
    moved = sorted(set(expected) ^ set(current))
    moved += [name for name in sorted(set(expected) & set(current))
              if expected[name] != current[name]]
    if moved:
        raise ValueError(f"the corpus gate is stale: {sorted(set(moved))} changed since "
                         f"{pin['audit']['artifact']} was pinned; re-run {REMEDY}")
    artifact = root / pin["audit"]["artifact"]
    if not artifact.is_file():
        raise ValueError(f"the pinned audit artifact is missing: {pin['audit']['artifact']}")
    if content_digest(artifact) != pin["audit"]["sha256"]:
        raise ValueError(f"the committed audit bytes changed since they were pinned: "
                         f"{pin['audit']['artifact']}; re-run {REMEDY}")
    if rows is None:
        rows = probe_cases(pin["audit"]["seed"], pin["probe"])
    digest = probe_digest(rows)
    if digest != pin["probe"]["sha256"] or len(rows) != pin["probe"]["cases"]:
        raise ValueError("the corpus probe no longer reproduces the pinned pixels and labels: "
                         f"the generator or its dependencies changed; re-run {REMEDY}")
    return digest


def summarize(report, source_report=None, source_receipt=None):
    """The trimmed projection that is committed; the full report stays in runs/.

    ``source_report`` is optional so the pin can compare the same projection before a report
    file exists on disk: the pin's comparison is over facts, and provenance is added by a run.
    """
    return {
        "format": "corpus-audit-summary/1",
        "corpus": report["corpus"], "verdict": report["verdict"],
        "defects": report["defects"], "cases": report["cases"],
        "groups": report["groups"], "seed": report["seed"],
        "splits": report["splits"], "world_validity": report["world_validity"],
        "axes": report["axes"], "coverage": report["coverage"],
        "identifiability": report["identifiability"],
        "named_axes": report["named_axes"], "checks": report["checks"],
        "source_report": Path(source_report).as_posix() if source_report else None,
        "source_report_sha256": (hashlib.sha256(Path(source_report).read_bytes()).hexdigest()
                                 if source_report else None),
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
    parser.add_argument("--pin", type=Path,
                        help="write the routine drift pin this run measures")
    parser.add_argument("--audit-artifact", type=Path,
                        default=Path("docs/corpus-v3-audit.json"),
                        help="the committed audit the pin must agree with")
    args = parser.parse_args()
    if not 1 <= args.groups <= 4096:
        raise SystemExit("--groups must be 1..4096")
    if args.pin and (not args.summary or args.corpus != "v3"):
        raise SystemExit("--pin requires --summary and --corpus v3")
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
    if args.pin:
        pin = pin_record(report, args.audit_artifact,
                         Path(__file__).resolve().parents[1], args.seed)
        args.pin.parent.mkdir(parents=True, exist_ok=True)
        args.pin.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"pin": str(args.pin), "probe_sha256": pin["probe"]["sha256"]}))
    print(json.dumps({"status": "passed", "verdict": report["verdict"],
                      "defects": report["defects"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
