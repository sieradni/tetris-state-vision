"""Renderer-derived effect coverage for corpus v4.

The client matrix answers "which UI components does this client declare?".  This module answers
the other half: "which post-render transforms and appearance variants does the renderer actually
apply, and did the corpus exercise them?".  The effect filters and transform fields are read from
``render_v4`` rather than copied from a second list, so adding a gate to the renderer creates a
coverage requirement automatically.

Dimensions that the released renderer cannot produce are kept as explicit out-of-scope rows.  A
missing feature is therefore recorded with its reason, not hidden by an empty list.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections import Counter, defaultdict
from functools import lru_cache

from .clients_v4 import EFFECT_STYLES, GHOST_STYLES, PIECE_STYLES
from .render_v4 import _effects, render_case_v4

RESAMPLE_CLASSES = ("downsample", "upsample", "identity")


def _function_node(function):
    return ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]


@lru_cache(maxsize=1)
def renderer_effect_filters() -> tuple[str, ...]:
    """Return the effect names guarded by ``"name" in client.effects`` in ``_effects``.

    This is the renderer's own draw-gate contract.  It intentionally does not read
    ``EFFECT_STYLES``: the audit compares the two so a client-contract change and a renderer
    change cannot silently drift apart.
    """
    found = []
    for node in ast.walk(_function_node(_effects)):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        if not isinstance(node.ops[0], ast.In):
            continue
        left = node.left
        right = node.comparators[0]
        if not isinstance(left, ast.Constant) or not isinstance(left.value, str):
            continue
        if not (isinstance(right, ast.Attribute) and right.attr == "effects"):
            continue
        found.append(left.value)
    return tuple(found)


def _post_effect_fields() -> tuple[str, ...]:
    """Client fields read between the effect pass and the final capture resize.

    That span is the renderer's declared capture-transform pipeline: crop, perspective, rotation,
    blur, noise, JPEG and the final capture scale.  Reading the field names from the function body
    means a new ``client.<transform>`` gate is picked up here instead of being forgotten.
    """
    node = _function_node(render_case_v4)
    effects_call = None
    scale_assignment = None
    for child in ast.walk(node):
        if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                and child.func.id == "_effects"):
            effects_call = child
        if (isinstance(child, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "scale"
                        for target in child.targets)):
            scale_assignment = child
    if effects_call is None or scale_assignment is None:
        raise RuntimeError("render_case_v4 no longer exposes the capture-transform pipeline")
    found = []
    for child in ast.walk(node):
        if not (isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name)
                and child.value.id == "client"):
            continue
        if effects_call.lineno <= child.lineno <= scale_assignment.lineno:
            found.append(child.attr)
    return tuple(dict.fromkeys(found))


_CAPTURE_FIELDS = _post_effect_fields()
# ``cell`` is used only to size the crop; ``capture`` is the final resample, measured separately.
TRANSFORM_FIELDS = tuple(field for field in _CAPTURE_FIELDS if field not in ("cell", "capture"))

# User-facing descriptions keep the report readable without changing the derived field list.
_FIELD_LABELS = {
    "crop": "crop-to-board",
    "crop_fraction": "continuous-margin-crop",
    "gamma": "gamma-curve",
    "contrast": "contrast-curve",
    "perspective": "perspective-warp",
    "rotate": "rotation",
    "blur": "gaussian-blur",
    "noise": "per-pixel-noise",
    "jpeg": "jpeg-compression",
}
_FIELD_ACTIVE = {
    "crop": lambda value: bool(value),
    "crop_fraction": lambda value: bool(value),
    # A neutral gain is exactly 1.0; `bool(1.0)` would call it active and hide the real axis.
    "gamma": lambda value: value != 1.0,
    "contrast": lambda value: value != 1.0,
    "jpeg": lambda value: value is not None,
    "perspective": lambda value: bool(value),
    "rotate": lambda value: bool(value),
    "blur": lambda value: bool(value),
    "noise": lambda value: bool(value),
}

# These are the mission's named secondary dimensions that have no renderer parameter.  They stay
# visible in the report with a reason; they are never counted as an unexercised gate.
OUT_OF_SCOPE = (
    {
        "id": "fixed.piece_jitter",
        "kind": "fixed-renderer",
        "reason": ("No ClientV4 jitter/wobble field and no jitter/wobble draw gate exists in "
                   "render_v4. Pieces are drawn at the exact lattice cell boxes; there is no "
                   "released parameter to vary."),
    },
    {
        "id": "fixed.active_shadow_offset_blur",
        "kind": "fixed-renderer",
        "reason": ("The active shadow is a fixed draw pass: offset max(2, cell // 8) px on each "
                   "axis plus fixed halo/ring widths, with no blur parameter. The active_shadow "
                   "component is still exercised in every rendered case."),
    },
    {
        "id": "fixed.floating_piece_offset",
        "kind": "fixed-renderer",
        "reason": ("Floating/active cells use their world column and row directly; the renderer "
                   "declares no per-case offset. Floating-piece separation is measured by the "
                   "visual gate and the floating_piece component, not by an offset axis."),
    },
    {
        "id": "fixed.occlusion",
        "kind": "absent-by-design",
        "reason": ("No released client declares layout.overlays; stream camera/chat/ad chrome is "
                   "placed outside the playable well. Occlusion is absent by design rather than "
                   "an unexercised renderer dimension."),
    },
)


def _filter_dimension(style: str) -> dict:
    return {
        "id": f"effect.{style}",
        "kind": "capture-filter",
        "required": True,
        "source": "render_v4._effects gate / clients_v4.EFFECT_STYLES",
        "description": f"the {style} post-render filter",
        "required_values": [style],
    }


def _transform_dimension(field: str) -> dict:
    return {
        "id": f"transform.{field}",
        "kind": "capture-transform",
        "required": True,
        "source": "render_case_v4 post-effect field / ClientV4 field",
        "description": _FIELD_LABELS.get(field, field.replace("_", " ")),
        "required_values": [],
    }


def _style_dimension(kind: str, style: str) -> dict:
    return {
        "id": f"{kind}.{style}",
        "kind": f"{kind}-style",
        "required": True,
        "source": "clients_v4 declared style constants / render_v4 draw gate",
        "description": f"the {style} {kind} style",
        "required_values": [style],
    }


# Dimensions that only the admitted population (space="v4b") exercises.  The committed baseline
# pool sets them to their neutral value on every client, so a baseline gate that demanded an
# exercising baseline case would be demanding a population it does not have.  They are reported as
# population-scoped with a reason instead of silently leaving the declared list.
POPULATION_SCOPED_TRANSFORMS = {"crop_fraction": "v4b", "gamma": "v4b", "contrast": "v4b"}


def declared_dimensions() -> tuple[dict, ...]:
    """Return every renderer-declared effect dimension, in stable order."""
    rows = [_filter_dimension(style) for style in renderer_effect_filters()]
    rows += [_transform_dimension(field) for field in TRANSFORM_FIELDS]
    rows.append({
        "id": "transform.resample",
        "kind": "capture-transform",
        "required": True,
        "source": "render_case_v4 final capture resize / ClientV4.capture",
        "description": "downsample, upsample or identity final capture resize",
        "required_values": list(RESAMPLE_CLASSES),
    })
    rows += [_style_dimension("piece", style) for style in PIECE_STYLES]
    rows += [_style_dimension("ghost", style) for style in GHOST_STYLES]
    return tuple(rows)


def _resample_class(appearance: dict) -> str:
    value = appearance.get("resample")
    if value in RESAMPLE_CLASSES:
        return value
    # Backwards-compatible measurement for an older record: text_scale is the exact final scale.
    scale = float(appearance.get("text_scale", 1.0))
    if scale < 1.0 - 1e-9:
        return "downsample"
    if scale > 1.0 + 1e-9:
        return "upsample"
    return "identity"


class EffectCoverage:
    """Streaming accumulator: one ``add`` per rendered case, no retained images."""

    def __init__(self, space: str = "v4") -> None:
        if space not in {"v4", "v4b"}:
            raise ValueError("explicit corpus space required")
        self.space = space
        self._population_scoped = tuple(
            field for field, owner in POPULATION_SCOPED_TRANSFORMS.items() if owner != space)
        self.cases = 0
        self._cases = defaultdict(int)
        self._inactive = defaultdict(int)
        self._values = defaultdict(Counter)
        self._clients = defaultdict(set)

    def add(self, appearance: dict) -> None:
        self.cases += 1
        for style in renderer_effect_filters():
            if style in appearance.get("effects", ()):
                self._cases[f"effect.{style}"] += 1
                self._values[f"effect.{style}"][style] += 1
                self._clients[f"effect.{style}"].add(appearance.get("client"))
        for field in TRANSFORM_FIELDS:
            value = appearance.get(field)
            active = _FIELD_ACTIVE.get(field, bool)(value)
            key = f"transform.{field}"
            if active:
                self._cases[key] += 1
                shown = "true" if field == "crop" else str(value)
                self._values[key][shown] += 1
                self._clients[key].add(appearance.get("client"))
            else:
                self._inactive[key] += 1
        resample = _resample_class(appearance)
        self._cases["transform.resample"] += 1
        self._values["transform.resample"][resample] += 1
        self._clients["transform.resample"].add(appearance.get("client"))
        for kind, value in (("piece", appearance.get("piece")),
                            ("ghost", appearance.get("ghost"))):
            key = f"{kind}.{value}"
            self._cases[key] += 1
            self._values[key][str(value)] += 1
            self._clients[key].add(appearance.get("client"))

    def report(self) -> dict:
        dimensions = []
        defects = []
        for declared in declared_dimensions():
            key = declared["id"]
            row = dict(declared)
            row["cases"] = int(self._cases.get(key, 0))
            row["inactive_cases"] = int(self._inactive.get(key, 0))
            row["values"] = sorted(self._values.get(key, {}))
            row["value_counts"] = dict(sorted(self._values.get(key, {}).items()))
            row["clients"] = sorted(client for client in self._clients.get(key, set()) if client)
            scoped = declared["id"].replace("transform.", "") in self._population_scoped
            if row["cases"] > 0:
                row["status"] = "covered"
            elif scoped:
                row["status"] = "population-scoped"
                row["reason"] = (
                    "Declared continuous axis of the admitted v4b population; every client of "
                    "this space sets it to its neutral value, so no case here exercises it. "
                    "`scripts/v4_declaration.py` and the v4b audit measure its distinct values.")
            else:
                row["status"] = "missing"
            if row["status"] == "missing":
                defects.append(f"{key} has no exercising case")
            missing_values = [value for value in declared["required_values"]
                              if not self._values.get(key, {}).get(value)]
            if missing_values:
                defects.append(f"{key} is missing values: {missing_values}")
            dimensions.append(row)
        filters = set(renderer_effect_filters())
        if filters != set(EFFECT_STYLES):
            defects.append(
                "renderer effect gates do not match EFFECT_STYLES: "
                f"renderer={sorted(filters)} clients={sorted(EFFECT_STYLES)}")
        return {
            "format": "render-effect-coverage-v4/1",
            "corpus": "v4",
            "cases": self.cases,
            "declared_filters": list(renderer_effect_filters()),
            "transform_fields": list(TRANSFORM_FIELDS),
            "resample_classes": list(RESAMPLE_CLASSES),
            "dimensions": dimensions,
            "out_of_scope": [dict(row) for row in OUT_OF_SCOPE] + [
                {"id": f"transform.{field}", "kind": "population-scoped",
                 "reason": ("Declared continuous axis of the admitted v4b population; the "
                            "committed clients of this space set it to its neutral value.")}
                for field in self._population_scoped],
            "checks": {
                "declared_dimensions_covered": not defects,
                "filter_contract_matches": filters == set(EFFECT_STYLES),
            },
            "defects": defects,
        }


def measure(rows) -> dict:
    """Measure an iterable of record/appearance mappings; convenient for small tests."""
    coverage = EffectCoverage()
    for row in rows:
        coverage.add(row)
    return coverage.report()
