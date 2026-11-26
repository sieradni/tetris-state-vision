"""The stage basis's sub-row floor correction, measured on the r8 error boards.

The committed M55 `column_consensus.anchor_lattice` places the y origin at
`box.bottom + rows*pitch`: `row_correction` estimates the consensus-floor offset in whole rows and
discards the remainder. On `training-20261031-v0` the detected box bottom is `396`, the consensus
floor's ink bottom is `397` and the board's true lattice origin is `398`, so the sub-row gap is
discarded and every sampled patch sits two pixels high; the fixed read loses `25` locked cells and
the declared primary head loses the same `25`.

The continuous rule here is one-sided, like M55's: it only moves the origin *down* to the floor, and
only when the floor is genuinely below the detected box. The audit (`runs/stage-basis-audit-r2.json`,
receipt `runs/stage-basis-audit-r2-job.json`) also measured the boundary: the three
`training-20261034` boards have their consensus floor exactly flush with the box bottom
(`445 == 445`), which is the frame's own bottom line; adding the one-pixel mino inset there
overshoots their true origin by two pixels and costs one cell each. The strict rule therefore excludes
the flush case and applies only to a floor strictly below the box.

This module is the fix; `scripts/column_consensus.py` stays frozen. It changes no pixel, label,
threshold or head - it only supplies the origin the frozen read samples.
"""
import copy

FLOOR_INSET = 1.0


def floor_snap(stage, strict=False):
    """Snap the y origin to the consensus floor's ink bottom plus one pixel.

    `stage` is an `anchor_lattice` result with a `fit.y` block carrying the box origin, the
    rows-corrected whole-row shift, the pitch and the kept consensus floor. The returned lattice is a
    copy; the input is not modified. `strict` excludes a floor flush with the box bottom (the frame
    line); the non-strict variant is EXP-057's candidate and is retained for its receipt.
    """
    fit = stage.get("fit", {})
    y = fit.get("y", {})
    floor = y.get("floor", {})
    report = {"applied": False, "reason": None, "floor_kept": bool(floor.get("kept")),
              "strict": strict, "box_bottom": None, "floor_bottom": floor.get("bottom"),
              "floor_gap_px": None, "target_y": None, "shift_px": None}
    if not y.get("kept") or not floor.get("kept"):
        report["reason"] = "no kept consensus floor"
        return stage, report
    pitch = float(y["pitch"])
    rows = int(y.get("rows_corrected", 0))
    box_bottom = float(y["origin"])-rows*pitch
    target = float(floor["bottom"])+FLOOR_INSET
    gap = float(floor["bottom"])-box_bottom
    report.update({"box_bottom": round(box_bottom, 6), "target_y": round(target, 6),
                   "shift_px": round(target-float(y["origin"]), 6),
                   "floor_gap_px": round(gap, 6)})
    if strict and gap <= 1e-9:
        report["reason"] = ("floor is flush with the box bottom: the frame line, not a mino inset"
                            if abs(gap) <= 1e-9 else
                            "floor is above the box bottom: a pinned row, not a floor")
        return stage, report
    if target < box_bottom-1e-9:
        report["reason"] = "pinned row is above the box bottom: the bottom row is empty"
        return stage, report
    corrected = copy.deepcopy(stage)
    corrected["origin"][1] = target
    corrected["frame"]["bottom"] = target
    corrected["frame"]["top"] = target-20*pitch
    report["applied"] = True
    return corrected, report


def floor_snap_strict(stage):
    """The committed fix: the strict sub-row floor snap."""
    return floor_snap(stage, strict=True)
