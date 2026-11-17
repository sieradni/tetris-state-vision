"""Render-and-compare geometry refinement (EXP-005): can the residual find the board?

EXP-003 showed that the exact renderer's residual ranks and recovers a discrete state on clients
it was never tuned for, with the geometry given.  This module asks the complementary question,
the one that retired Candidate B: with the state given, can the same residual find *where* the
board is?  It is an instrument, not a reader: no model, no threshold, no anchor rule.

The estimate is a projective correction of the starting quad, parameterised in cell units of that
quad: ``frame = base @ homography(canonical, cells)``, so ``cells == canonical`` is exactly the
starting frame and any projective map is reachable.  The search is a coordinate descent over the
four corners' eight parameters on a declared ladder of step sizes, accepting a move only when it
strictly lowers the residual over the board interior of the candidate frame.  The objective is
``render_compare``'s declared residual; the template is the supplied canonical raster.

Nothing here reads the truth: the corner errors are computed after the search, from the frame it
returned.
"""

from __future__ import annotations

import torch

from .refine import (apply_homography, canonical_corners, homography_from_quad,
                     warp_to_canonical)
from .render_compare import image_pixels, residual

CORNERS = 4
# Declared search schedule, in cells of the base frame: ~2 px/step at the corpus' cell sizes, down
# to a quarter pixel.  It is the instrument's resolution ladder, not a tuned constant.
LADDER = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
# Stage one is a declared uniform-translation grid in cells (a quad whose four corners move
# together). It removes the bulk of a translation-like start error before the per-corner ladder
# spends its rungs on shape; the grid is symmetric about zero and costs 25 warps.
TRANSLATION_GRID = (-2.0, -1.0, 0.0, 1.0, 2.0)
# The declared start: the true quad's four corners displaced in cell units, centroid preserved, so
# the start's mean corner error is 2.5 cells - the order of the retired canonicalizer's 2.33.
START_OFFSETS = ((2.0, 1.5), (-1.5, 2.0), (1.5, -2.0), (-2.0, -1.5))
IMPROVEMENT_EPS = 1e-6
# Each rung accepts its best improving move and re-sweeps, at most this many times, so one coarse
# acceptance cannot strand the quad when a second move at the same rung would fix it.
MAX_SWEEPS = 3


def frame_from_cells(cells, base):
    """The frame whose board corners sit at ``cells``, in the base frame's cell units."""
    canonical = canonical_corners(cells.device, cells.dtype)
    return base @ homography_from_quad(canonical, cells)


def start_cells(offsets=START_OFFSETS, dtype=torch.float32):
    """The declared starting corner estimate in cell units."""
    return canonical_corners(dtype=dtype) + torch.tensor(offsets, dtype=dtype)


def warp(image, frame):
    """The capture sampled onto ``frame``'s canonical cell raster."""
    pixels, valid = image_pixels(image)
    return warp_to_canonical(pixels, valid, frame)[0]


def corner_errors_cells(frame, base, effective_cell, image_size):
    """The four corner errors of ``frame`` against ``base``, in effective cells.

    Frames map cell coordinates to *normalized* image coordinates (the convention
    ``warp_to_canonical`` samples with), so the difference is scaled to pixels by the capture's
    own size before it is divided by the effective cell.  Comparing normalized coordinates
    directly would understate every error by the image size.
    """
    if not effective_cell > 0:
        raise ValueError("positive effective cell size required")
    width, height = image_size
    if not (width > 0 and height > 0):
        raise ValueError("positive image size required")
    canonical = canonical_corners(frame.device, frame.dtype)
    scale = torch.tensor([float(width), float(height)], dtype=base.dtype, device=base.device)
    truth = apply_homography(base, canonical) * scale
    estimate = apply_homography(frame, canonical) * scale
    return [float(value) for value in
            (torch.linalg.vector_norm(estimate - truth, dim=-1) / effective_cell).tolist()]


def refine(capture, base, template, *, ladder=LADDER, offsets=START_OFFSETS,
           grid=TRANSLATION_GRID, eps=IMPROVEMENT_EPS):
    """Two declared stages on the residual against ``template``: translation, then corners."""
    if tuple(template.shape) != tuple(warp(capture, base).shape):
        raise ValueError("template and capture rasters must match")
    cells = start_cells(offsets, dtype=template.dtype)
    best = residual(warp(capture, frame_from_cells(cells, base)), template)
    start_residual = best
    warps = 1
    trace = []
    origin = start_cells(offsets, dtype=template.dtype)
    translation = None
    for shift_v in grid:
        for shift_u in grid:
            trial = origin + torch.tensor([shift_u, shift_v], dtype=template.dtype)
            measured = residual(warp(capture, frame_from_cells(trial, base)), template)
            warps += 1
            if measured < best - eps:
                cells, best = trial, measured
                translation = [shift_u, shift_v]
    if translation is not None:
        trace.append({"rung": "translation", "corner": None, "axis": "uv",
                      "delta": translation, "residual": best})
    for step in ladder:
        for _ in range(MAX_SWEEPS):
            move = None
            for corner in range(CORNERS):
                for axis in range(2):
                    for sign in (1.0, -1.0):
                        trial = cells.clone()
                        trial[corner, axis] += sign * step
                        measured = residual(warp(capture, frame_from_cells(trial, base)), template)
                        warps += 1
                        if measured < best - eps and (move is None or measured < move[0]):
                            move = (measured, trial, corner, axis, sign)
            if move is None:
                break
            best, cells, corner, axis, sign = move
            trace.append({"rung": step, "corner": corner, "axis": "uv"[axis],
                          "delta": sign * step, "residual": best})
    return {"cells": cells, "frame": frame_from_cells(cells, base), "residual": best,
            "start_residual": start_residual, "translation": translation, "trace": trace,
            "warps": warps}
